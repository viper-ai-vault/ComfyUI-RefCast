"""LTX-2.5 RefCast adapter enforcing strict temporal LTXVAddGuide + single-speaker LTXVReferenceAudio boundaries."""

from __future__ import annotations

import hashlib
from typing import Any

import torch

from ..core.capabilities import inspect_ltx_compatibility
from ..core.fingerprints import encoder_cache_key, resolve_model_identity, vae_cache_key
from ..core.media_preprocess import PreprocessPolicy, prepare_anchor_frame, resample_audio_linear
from ..core.native_contracts import (
    LTX_AUDIO_SAMPLE_RATE,
    LTX_VIDEO_LATENT_CHANNELS,
    align_canvas,
    align_ltx_frames,
    ltx_video_latent_t,
)
from ..core.reference_plan import ReferencePlan
from ..core.smart_cache import SmartCache
from ..core.telemetry import BenchmarkStats, StageTimer, read_vram_peaks_mb
from .base_adapter import AdapterExecutionResult, BaseRefCastAdapter


def _conditioning_set_values(cond: list, values: dict[str, Any], append_key: str | None = None) -> list:
    if append_key:
        out = []
        for tensor, opts in cond:
            merged = dict(opts)
            prev = list(merged.get(append_key, []))
            prev.extend(values[append_key])
            merged[append_key] = prev
            out.append([tensor, merged])
        return out
    try:
        import node_helpers  # type: ignore

        return node_helpers.conditioning_set_values(cond, values)
    except Exception:
        out = []
        for tensor, opts in cond:
            merged = dict(opts)
            merged.update(values)
            out.append([tensor, merged])
        return out


class LTX25Adapter(BaseRefCastAdapter):
    """LTX-2.5 temporal-guide + audio-identity adapter (never fakes semantic clothing/identity Mix-and-Match)."""

    adapter_id = "ltx25"
    adapter_version = "1.0.0"

    def execute_bridge(
        self,
        *,
        plan: ReferencePlan,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        frame_count: int,
        generation_mode: str,
        batch_size: int,
        model: Any,
        clip: Any,
        vae: Any,
        audio_vae: Any,
        cache: SmartCache | None,
        policy: PreprocessPolicy,
        auto_bind_wardrobe: bool = True,
        allow_structured_passthrough: bool = False,
        voice_lock: bool = True,
        use_cache: bool = True,
        ref_spoken_transcripts: tuple[str, ...] = (),
        guide_strength: float = 1.0,
        checkpoint_label: str = "",
        filter_unused_refs: bool = False,
    ) -> AdapterExecutionResult:
        del generation_mode, auto_bind_wardrobe, allow_structured_passthrough, voice_lock, ref_spoken_transcripts, checkpoint_label, filter_unused_refs
        total_timer = StageTimer()
        w, h = align_canvas(width, height)
        fc = align_ltx_frames(frame_count)
        caps = inspect_ltx_compatibility(plan)

        # Build LTX video latent (8k+1 temporal compressed by 8, spatial by 32)
        vt = ltx_video_latent_t(fc)
        video_latent = torch.zeros([max(1, batch_size), LTX_VIDEO_LATENT_CHANNELS, vt, h // 32, w // 32])
        audio_latent = None
        if audio_vae is not None:
            # LTX audio latent temporal grid ~25 Hz (frames / 24 * 25)
            at = max(1, round((fc / 24.0) * 25.0))
            audio_latent = torch.zeros([max(1, batch_size), 8, at, 16])

        reg_path = (cache.root / "verified_model_fingerprints.json") if cache is not None else None
        te_fp, te_ok, _ = resolve_model_identity(clip, "ltx_te", registry_path=reg_path)
        tok_fp, tok_ok, _ = resolve_model_identity(getattr(clip, "tokenizer", None), "ltx_tok", registry_path=reg_path)
        vae_fp, vae_ok, _ = resolve_model_identity(vae, "ltx_vae", registry_path=reg_path)
        vae_allowed = bool(cache and use_cache and vae_ok)
        enc_allowed = bool(cache and use_cache and te_ok and tok_ok)

        # Temporal keyframe guides ONLY (strictly rejecting semantic Mix-and-Match images)
        cache_timer = StageTimer()
        guide_latents: list[torch.Tensor] = []
        keyframe_idxs: list[int] = []
        vae_calls = 0
        vae_cache_bytes = 0
        vae_states: list[str] = []

        for item in plan.temporal_frames:
            img = item.entry["image"]
            role = "first" if item.role == "first_frame" else "last"
            fidx = 0 if role == "first" else max(0, fc - 1)
            anchor = prepare_anchor_frame(img[:1], w, h, role, policy)
            if vae is not None:
                arr_raw = anchor.detach().cpu().contiguous()
                dh = hashlib.sha256()
                dh.update(f"{list(arr_raw.shape)}:{arr_raw.dtype}:".encode("utf-8"))
                dh.update(arr_raw.view(torch.uint8).numpy().tobytes())
                digest = dh.hexdigest()
                vkey = vae_cache_key(
                    adapter_id=self.adapter_id,
                    adapter_version=self.adapter_version,
                    asset_digest=digest,
                    vae_fingerprint=vae_fp,
                    vae_config={"type": "ltx_guide", "w": w, "h": h, "fidx": fidx},
                    encode_dtype=str(anchor.dtype),
                    preprocessing=policy.to_dict(),
                    resolved_dims=(w, h, fidx),
                )
                cached, st = (
                    cache.get_vae_tensors(vkey) if vae_allowed else
                    (None, "BYPASSED_UNVERIFIABLE_MODEL" if (cache and use_cache) else "BYPASS")
                )
                vae_states.append(st)
                if cached and "latent" in cached:
                    gz = cached["latent"]
                else:
                    gz = vae.encode(anchor)
                    vae_calls += 1
                    if vae_allowed and cache:
                        vae_cache_bytes += cache.put_vae_tensors(vkey, {"latent": gz}, {"role": item.role})
                guide_latents.append(gz)
                keyframe_idxs.append(fidx)

        ref_audio_block = None
        if plan.ref_audios and audio_vae is not None:
            first_aud = plan.ref_audios[0].entry["audio"]
            wf = first_aud["waveform"].detach().to(torch.float32)
            if wf.ndim == 2:
                wf = wf.unsqueeze(0)
            sr = int(first_aud["sample_rate"])
            target_sr = int(getattr(audio_vae, "sample_rate", LTX_AUDIO_SAMPLE_RATE))
            if sr != target_sr:
                wf = resample_audio_linear(wf, sr, target_sr)
            ref_audio_block = audio_vae.encode({"waveform": wf, "sample_rate": target_sr})
            vae_calls += 1

        cache_read_ms = cache_timer.elapsed_ms()

        pos_key = encoder_cache_key(
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            te_fingerprint=te_fp,
            tokenizer_fingerprint=tok_fp,
            te_patches_sig="[]",
            encoder_dtype="float16",
            compiled_prompt=prompt or "",
            ordered_vision_inputs=[{"fidx": i} for i in keyframe_idxs],
            presentation_plan=[{"guide_idxs": keyframe_idxs, "has_ref_audio": bool(ref_audio_block is not None)}],
            encoder_options={"adapter": "ltx25"},
            branch="positive",
        )
        neg_key = encoder_cache_key(
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            te_fingerprint=te_fp,
            tokenizer_fingerprint=tok_fp,
            te_patches_sig="[]",
            encoder_dtype="float16",
            compiled_prompt=negative_prompt or "",
            ordered_vision_inputs=[],
            presentation_plan=[],
            encoder_options={"adapter": "ltx25"},
            branch="negative",
        )

        text_timer = StageTimer()
        qwen_calls = 0
        cond_cache_bytes = 0

        pos_cond, _, pos_state = (
            cache.get_conditioning(pos_key) if (cache and enc_allowed) else
            (None, {}, "BYPASSED_UNVERIFIABLE_MODEL" if (cache and use_cache) else "BYPASS")
        )
        if pos_cond is None:
            pos_cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt or ""))
            qwen_calls += 1
            if cache and enc_allowed:
                sz, st = cache.put_conditioning(pos_key, pos_cond, {"branch": "positive", "adapter": "ltx25"})
                cond_cache_bytes += sz
                if st == "BYPASSED_UNSUPPORTED":
                    pos_state = st

        neg_cond, _, neg_state = (
            cache.get_conditioning(neg_key) if (cache and enc_allowed) else
            (None, {}, "BYPASSED_UNVERIFIABLE_MODEL" if (cache and use_cache) else "BYPASS")
        )
        if neg_cond is None:
            neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt or ""))
            qwen_calls += 1
            if cache and enc_allowed:
                sz, st = cache.put_conditioning(neg_key, neg_cond, {"branch": "negative", "adapter": "ltx25"})
                cond_cache_bytes += sz
                if st == "BYPASSED_UNSUPPORTED":
                    neg_state = st

        text_ms = text_timer.elapsed_ms()

        # Attach keyframe guide conditioning + optional LTXVReferenceAudio block
        if guide_latents:
            kfs = [
                {"frame_idx": idx, "strength": float(guide_strength), "latent": gz}
                for idx, gz in zip(keyframe_idxs, guide_latents)
            ]
            pos_cond = _conditioning_set_values(pos_cond, {"keyframe_idxs": kfs}, append_key="keyframe_idxs")
        if ref_audio_block is not None:
            pos_cond = _conditioning_set_values(pos_cond, {"reference_audio": ref_audio_block})

        combined_warnings = tuple(dict.fromkeys(list(plan.warnings) + list(caps.warnings)))
        updated_plan = ReferencePlan(
            items=plan.items,
            speakers=plan.speakers[:1],
            compiled_prompt=prompt or "",
            raw_prompt_used=True,
            vision_items=plan.vision_items,
            warnings=combined_warnings,
            diagnostics={**plan.diagnostics, "guide_keyframe_count": len(guide_latents)},
        )

        # Combine into ComfyUI-compatible NestedTensor AV latent if audio_latent exists.
        # Guide keyframes are attached to conditioning via keyframe_idxs (not appended onto video_latent).
        latent_payload: dict[str, Any] = {"samples": video_latent, "guide_keyframe_count": 0}
        if audio_latent is not None:
            try:
                import comfy.nested_tensor as nt  # type: ignore

                latent_payload["samples"] = nt.NestedTensor((video_latent, audio_latent))
            except Exception:
                latent_payload["audio_samples"] = audio_latent

        alloc_mb, res_mb = read_vram_peaks_mb()
        stats = BenchmarkStats(
            adapter=self.adapter_id,
            vae_cache_bytes=vae_cache_bytes,
            conditioning_cache_bytes=cond_cache_bytes,
            vae_cache_state="WARM_HIT" if vae_states and all(s == "WARM_HIT" for s in vae_states) else ("MISS" if vae_states else "NO_VAE"),
            positive_cache_state=pos_state,
            negative_cache_state=neg_state,
            qwen_forward_calls=qwen_calls,
            vae_encode_calls=vae_calls,
            text_encode_ms=text_ms,
            cache_read_ms=cache_read_ms,
            total_wall_ms=total_timer.elapsed_ms(),
            vram_peak_allocated_mb=alloc_mb,
            vram_peak_reserved_mb=res_mb,
            frame_grid_valid=(fc % 8 == 1),
            voice_conditioning_active=bool(ref_audio_block is not None),
            extra={"warnings": list(combined_warnings), "guide_keyframe_count": len(guide_latents)},
        )
        return AdapterExecutionResult(
            positive=pos_cond,
            negative=neg_cond,
            latent=latent_payload,
            plan=updated_plan,
            stats=stats,
            model=model,
        )
