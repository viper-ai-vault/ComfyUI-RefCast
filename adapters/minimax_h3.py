"""MiniMax H3 RefCast adapter with Dual-Circuit Smart Cache and exact native contracts."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import torch

from ..core.capabilities import inspect_h3_checkpoint_capabilities
from ..core.fingerprints import (
    _hash_patches,
    canonical_sha256,
    encoder_cache_key,
    resolve_model_identity,
    vae_cache_key,
)
from ..core.media_preprocess import (
    PreprocessPolicy,
    adapt_ref_video_frames,
    compute_ref_dimensions,
    prepare_anchor_frame,
    resample_audio_linear,
    resize_bhwc,
    trim_audio_edges,
)
from ..core.native_contracts import (
    CONTRACT_VERSION,
    H3_AUDIO_LATENT_CHANNELS,
    H3_AUDIO_SAMPLE_RATE,
    H3_VIDEO_LATENT_CHANNELS,
    align_canvas,
    align_h3_frames,
    assert_h3_av_shapes,
    h3_audio_latent_t,
    h3_video_latent_t,
)
from ..core.prompt_compiler import compile_h3_prompt
from ..core.reference_plan import ReferencePlan
from ..core.smart_cache import SmartCache
from ..core.telemetry import BenchmarkStats, StageTimer, read_vram_peaks_mb
from .base_adapter import AdapterExecutionResult, BaseRefCastAdapter


class _FallbackNestedTensor:
    """Minimal CPU stand-in when running outside full ComfyUI runtime tests."""

    def __init__(self, tensors: tuple[torch.Tensor, ...]):
        self.tensors = tuple(tensors)
        self.is_nested = True

    def unbind(self):
        return list(self.tensors)


def _make_empty_h3_av_latent(width: int, height: int, length: int, batch_size: int = 1) -> tuple[dict[str, Any], int]:
    w, h = align_canvas(width, height)
    fc = align_h3_frames(length)
    vt = h3_video_latent_t(fc)
    at = h3_audio_latent_t(fc)
    try:
        import comfy.model_management as mm  # type: ignore
        import comfy.nested_tensor as nt  # type: ignore

        dev = mm.intermediate_device()
        vid = torch.zeros([batch_size, H3_VIDEO_LATENT_CHANNELS, vt, h // 16, w // 16], device=dev)
        aud = torch.zeros([batch_size, H3_AUDIO_LATENT_CHANNELS, 2, at], device=dev)
        assert_h3_av_shapes(vid.shape, aud.shape, w, h, fc)
        return {"samples": nt.NestedTensor((vid, aud))}, fc
    except Exception:
        vid = torch.zeros([batch_size, H3_VIDEO_LATENT_CHANNELS, vt, h // 16, w // 16])
        aud = torch.zeros([batch_size, H3_AUDIO_LATENT_CHANNELS, 2, at])
        assert_h3_av_shapes(vid.shape, aud.shape, w, h, fc)
        return {"samples": _FallbackNestedTensor((vid, aud))}, fc


def _conditioning_set_values(cond: list, values: dict[str, Any]) -> list:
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


def _image_digest(img: torch.Tensor) -> str:
    arr = img.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(f"{list(arr.shape)}:{arr.dtype}:".encode("utf-8"))
    h.update(arr.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _audio_digest(waveform: torch.Tensor, sr: int) -> str:
    arr = waveform.detach().cpu().to(torch.float32).contiguous()
    h = hashlib.sha256(arr.numpy().tobytes()).hexdigest()
    return hashlib.sha256(f"{sr}:{h}".encode("utf-8")).hexdigest()


def _encode_ref_audio_native(audio_vae: Any, audio_dict: dict[str, Any], policy: PreprocessPolicy) -> tuple[torch.Tensor, int]:
    wf = audio_dict["waveform"].detach().to(torch.float32)
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    sr = int(audio_dict["sample_rate"])
    if policy.trim_audio_silence:
        wf = trim_audio_edges(wf, sr, threshold=policy.silence_threshold)
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", H3_AUDIO_SAMPLE_RATE))
    if sr != vae_sr:
        try:
            import comfy.audio  # type: ignore

            wf = comfy.audio.resample(wf, sr, vae_sr)
        except Exception:
            wf = resample_audio_linear(wf, sr, vae_sr)
    z = audio_vae.encode(wf[:1].movedim(1, -1))
    return z, int(z.shape[-1])


class MiniMaxH3Adapter(BaseRefCastAdapter):
    """Canonical clean-room MiniMax H3 adapter implementing native contracts & Dual-Circuit cache."""

    adapter_id = "minimax_h3"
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
        del guide_strength
        total_timer = StageTimer()
        w, h = align_canvas(width, height)

        requested_mode = generation_mode
        mode = generation_mode
        caps_pre = inspect_h3_checkpoint_capabilities(model, plan, "video" if mode == "auto" else mode, checkpoint_label=checkpoint_label)
        if mode == "auto":
            mode = "image" if not caps_pre.supports_video else "video"

        if mode == "image":
            try:
                import comfy.model_management as mm  # type: ignore

                dev = mm.intermediate_device()
            except Exception:
                dev = torch.device("cpu")
            img_bs = max(1, min(4, batch_size))
            vid_lat = torch.zeros([img_bs, H3_VIDEO_LATENT_CHANNELS, 1, h // 16, w // 16], device=dev)
            if caps_pre.supports_video:
                aud_lat = torch.zeros([img_bs, H3_AUDIO_LATENT_CHANNELS, 2, 1], device=dev)
                try:
                    import comfy.nested_tensor as nt  # type: ignore

                    latent = {"samples": nt.NestedTensor((vid_lat, aud_lat))}
                except Exception:
                    latent = {"samples": _FallbackNestedTensor((vid_lat, aud_lat))}
            else:
                latent = {"samples": vid_lat}
            aligned_fc = 1
        else:
            latent, aligned_fc = _make_empty_h3_av_latent(w, h, frame_count, batch_size=batch_size)

        compiled_plan = compile_h3_prompt(
            prompt=prompt,
            plan=plan,
            generation_mode=mode,
            auto_bind_wardrobe=auto_bind_wardrobe,
            allow_structured_passthrough=allow_structured_passthrough,
            voice_lock=voice_lock,
            ref_spoken_transcripts=ref_spoken_transcripts,
            filter_unused_refs=filter_unused_refs,
        )
        caps = inspect_h3_checkpoint_capabilities(model, compiled_plan, mode, checkpoint_label=checkpoint_label)
        if mode == "video" and not caps.supports_video:
            raise ValueError("Selected checkpoint is image-only while generation_mode='video'.")

        reg_path = (cache.root / "verified_model_fingerprints.json") if cache is not None else None
        model_fp, _, _ = resolve_model_identity(model, checkpoint_label or "diffusion_model", registry_path=reg_path, verify_large_file=False)
        vae_fp, vae_ok, vae_id_info = resolve_model_identity(vae, "video_vae", registry_path=reg_path, verify_large_file=True)
        aud_vae_fp, aud_vae_ok, aud_id_info = resolve_model_identity(audio_vae, "audio_vae", registry_path=reg_path, verify_large_file=True)
        te_fp, te_ok, te_id_info = resolve_model_identity(clip, "text_encoder", registry_path=reg_path, verify_large_file=True)
        tok_fp, tok_ok, _ = resolve_model_identity(getattr(clip, "tokenizer", None), "tokenizer", registry_path=reg_path, verify_large_file=True)
        raw_patches = getattr(clip, "patches", None)
        te_patches_list, patches_ok = _hash_patches(raw_patches) if raw_patches else ([], True)
        te_patches = canonical_sha256(te_patches_list) if te_patches_list else "[]"

        vae_cache_enabled = bool(cache and use_cache and vae_ok)
        aud_cache_enabled = bool(cache and use_cache and aud_vae_ok)
        enc_cache_enabled = bool(cache and use_cache and te_ok and tok_ok and patches_ok)

        ref_items: list[dict[str, Any]] = []
        ref_blocks: list[dict[str, Any]] = []
        keyframes: list[dict[str, Any]] = []
        keyframe_qwen_imgs: list[torch.Tensor] = []

        vae_calls = 0
        vae_cache_bytes = 0
        vae_states: list[str] = []
        per_asset_decisions: list[dict[str, Any]] = []
        vision_signature: list[dict[str, Any]] = []
        presentation_plan: list[dict[str, Any]] = []

        cache_read_timer = StageTimer()

        def _fetch_or_encode(asset_id: str, role: str, key: str, tensor_name: str, encode_fn, is_audio: bool = False) -> torch.Tensor:
            nonlocal vae_calls, vae_cache_bytes
            allowed = aud_cache_enabled if is_audio else vae_cache_enabled
            if cache and use_cache and not allowed:
                cached, state = None, "BYPASSED_UNVERIFIABLE_MODEL"
            else:
                cached, state = cache.get_vae_tensors(key) if (cache and allowed) else (None, "BYPASS")
            vae_states.append(state)
            reason = (
                "cache hit" if state == "WARM_HIT" else
                ("model identity unverifiable; bypassed safely" if state == "BYPASSED_UNVERIFIABLE_MODEL" else
                 ("cache bypassed" if state == "BYPASS" else "key not cached / rebuilt"))
            )
            per_asset_decisions.append({
                "asset_id": asset_id,
                "role": role,
                "cache_key": key[:16],
                "state": state,
                "reason": reason,
            })
            if cached is not None and tensor_name in cached:
                return cached[tensor_name]
            t_out = encode_fn()
            vae_calls += 1
            if cache and allowed:
                vae_cache_bytes += cache.put_vae_tensors(key, {tensor_name: t_out}, {"role": role})
            return t_out

        # 1. Semantic Reference Images -> <Picture i>
        for item in compiled_plan.semantic_images:
            img = item.entry["image"]
            tw, th = compute_ref_dimensions(int(img.shape[2]), int(img.shape[1]), w, h, policy)
            resized = resize_bhwc(img[:1], tw, th, crop="disabled")
            digest = item.entry.get("sha256") or _image_digest(img[:1])
            ref_items.append({"type": "image", "data": resized})
            vision_signature.append({"role": item.role, "kind": "image", "digest": digest, "w": tw, "h": th})
            presentation_plan.append({"kind": "image", "ordinal": item.ordinal_in_modality, "role": item.role})

            if vae is not None:
                vkey = vae_cache_key(
                    adapter_id=self.adapter_id,
                    adapter_version=self.adapter_version,
                    asset_digest=digest,
                    vae_fingerprint=vae_fp,
                    vae_config={"type": "video_vae_image", "h": th, "w": tw},
                    encode_dtype=str(resized.dtype),
                    preprocessing=policy.to_dict(),
                    resolved_dims=(tw, th),
                )
                z = _fetch_or_encode(item.asset_id, item.role, vkey, "latent", lambda r=resized: vae.encode(r))
                ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})

        # 2. Temporal Keyframes (isolated from <Picture i> ordinals!)
        for item in compiled_plan.temporal_frames:
            img = item.entry["image"]
            role_key = "first" if item.role == "first_frame" else "last"
            frame_idx = 0 if role_key == "first" else max(0, aligned_fc - 1)
            anchor = prepare_anchor_frame(img[:1], w, h, role_key, policy)
            digest = item.entry.get("sha256") or _image_digest(img[:1])
            keyframe_qwen_imgs.append(anchor)
            vision_signature.append({"role": item.role, "kind": "keyframe", "digest": digest, "frame_idx": frame_idx, "w": w, "h": h})
            presentation_plan.append({"kind": "keyframe", "frame_idx": frame_idx})
            if vae is not None:
                vkey = vae_cache_key(
                    adapter_id=self.adapter_id,
                    adapter_version=self.adapter_version,
                    asset_digest=digest,
                    vae_fingerprint=vae_fp,
                    vae_config={"type": "keyframe", "w": w, "h": h, "frame_idx": frame_idx},
                    encode_dtype=str(anchor.dtype),
                    preprocessing=policy.to_dict(),
                    resolved_dims=(w, h, frame_idx),
                )
                z = _fetch_or_encode(item.asset_id, item.role, vkey, "latent", lambda a=anchor: vae.encode(a))
                keyframes.append({"resolved_frame_index": frame_idx, "latent": z})

        # 3. Reference Videos (<Video k>) + paired soundtracks
        for item in compiled_plan.ref_videos:
            frames = item.entry["frames"]
            sel_frames, qwen_frames, timestamps = adapt_ref_video_frames(frames, max(5, aligned_fc), policy)
            cw, ch = int(sel_frames.shape[2]), int(sel_frames.shape[1])
            soundtrack = item.entry.get("audio")
            snd_digest = ""
            if soundtrack is not None and soundtrack.get("waveform") is not None:
                snd_digest = _audio_digest(soundtrack["waveform"], int(soundtrack["sample_rate"]))
                ref_items.append({"type": "audio"})
                presentation_plan.append({"kind": "video_audio", "digest": snd_digest})
            ref_items.append({"type": "video", "data": qwen_frames, "timestamps": timestamps})
            presentation_plan.append({"kind": "video", "ordinal": item.ordinal_in_modality})
            vdigest = item.entry.get("sha256") or _image_digest(sel_frames[:1])
            vision_signature.append({"role": item.role, "kind": "video", "digest": vdigest, "audio_digest": snd_digest, "frames": int(sel_frames.shape[0]), "w": cw, "h": ch})

            if vae is not None:
                vkey = vae_cache_key(
                    adapter_id=self.adapter_id,
                    adapter_version=self.adapter_version,
                    asset_digest=vdigest,
                    vae_fingerprint=vae_fp,
                    vae_config={"type": "video_ref"},
                    encode_dtype=str(sel_frames.dtype),
                    preprocessing=policy.to_dict(),
                    resolved_dims=(int(sel_frames.shape[0]), cw, ch),
                )
                cached, state = (
                    cache.get_vae_tensors(vkey) if (cache and vae_cache_enabled) else
                    (None, "BYPASSED_UNVERIFIABLE_MODEL" if (cache and use_cache) else "BYPASS")
                )
                vae_states.append(state)
                if cached is not None and "latent" in cached:
                    z = cached["latent"]
                else:
                    z = vae.encode(sel_frames)
                    vae_calls += 1
                    if cache and vae_cache_enabled:
                        vae_cache_bytes += cache.put_vae_tensors(vkey, {"latent": z}, {"role": item.role})
                audio_latent, ref_audio_t = None, 0
                if soundtrack is not None and soundtrack.get("waveform") is not None and audio_vae is not None:
                    sakey = vae_cache_key(
                        adapter_id=self.adapter_id,
                        adapter_version=self.adapter_version,
                        asset_digest=snd_digest,
                        vae_fingerprint=aud_vae_fp,
                        vae_config={"type": "video_soundtrack_audio", "sr": int(getattr(audio_vae, "audio_sample_rate", H3_AUDIO_SAMPLE_RATE))},
                        encode_dtype="float32",
                        preprocessing=policy.to_dict(),
                        resolved_dims=(int(soundtrack["waveform"].shape[-1]),),
                    )
                    audio_latent = _fetch_or_encode(
                        f"{item.asset_id}_soundtrack",
                        f"{item.role}_audio",
                        sakey,
                        "audio_latent",
                        lambda s=soundtrack: _encode_ref_audio_native(audio_vae, s, policy)[0],
                        is_audio=True,
                    )
                    ref_audio_t = int(audio_latent.shape[-1])
                ref_blocks.append({
                    "kind": "video_audio" if ref_audio_t else "video",
                    "latent_t": int(z.shape[2]),
                    "latent_h": ch // 16,
                    "latent_w": cw // 16,
                    "ref_audio_t": ref_audio_t,
                    "latent": z,
                    "audio_latent": audio_latent,
                })

        # 4. Standalone Reference Audios (<Audio j>)
        for item in compiled_plan.ref_audios:
            audio_dict = item.entry["audio"]
            adigest = item.entry.get("sha256") or _audio_digest(audio_dict["waveform"], int(audio_dict["sample_rate"]))
            ref_items.append({"type": "audio"})
            presentation_plan.append({"kind": "audio", "ordinal": item.ordinal_in_modality, "role": item.role})
            vision_signature.append({"role": item.role, "kind": "audio", "digest": adigest})
            if audio_vae is not None:
                akey = vae_cache_key(
                    adapter_id=self.adapter_id,
                    adapter_version=self.adapter_version,
                    asset_digest=adigest,
                    vae_fingerprint=aud_vae_fp,
                    vae_config={"type": "audio_ref", "sr": int(getattr(audio_vae, "audio_sample_rate", H3_AUDIO_SAMPLE_RATE))},
                    encode_dtype="float32",
                    preprocessing=policy.to_dict(),
                    resolved_dims=(int(audio_dict["waveform"].shape[-1]),),
                )
                az_cached = _fetch_or_encode(
                    item.asset_id,
                    item.role,
                    akey,
                    "audio_latent",
                    lambda a=audio_dict: _encode_ref_audio_native(audio_vae, a, policy)[0],
                    is_audio=True,
                )
                az = az_cached
                at_len = int(az.shape[-1])
                ref_blocks.append({"kind": "audio", "ref_audio_t": at_len, "audio_latent": az})

        cache_read_ms = cache_read_timer.elapsed_ms()

        # Circuit 2: Zero-ReEncode Conditioning Cache (Positive & Negative independently)
        enc_opts = {"mode": mode, "contract": CONTRACT_VERSION}
        pos_key = encoder_cache_key(
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            te_fingerprint=te_fp,
            tokenizer_fingerprint=tok_fp,
            te_patches_sig=te_patches,
            encoder_dtype="float16",
            compiled_prompt=compiled_plan.compiled_prompt,
            ordered_vision_inputs=vision_signature,
            presentation_plan=presentation_plan,
            encoder_options=enc_opts,
            branch="positive",
        )
        neg_key = encoder_cache_key(
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            te_fingerprint=te_fp,
            tokenizer_fingerprint=tok_fp,
            te_patches_sig=te_patches,
            encoder_dtype="float16",
            compiled_prompt=negative_prompt or "",
            ordered_vision_inputs=[],
            presentation_plan=[],
            encoder_options=enc_opts,
            branch="negative",
        )

        text_timer = StageTimer()
        qwen_calls = 0
        cond_cache_bytes = 0
        roundtrip_diff: float | None = None
        roundtrip_audit: dict[str, Any] | None = None

        pos_cond, _, pos_state = (
            cache.get_conditioning(pos_key) if (cache and enc_cache_enabled) else
            (None, {}, "BYPASSED_UNVERIFIABLE_MODEL" if (cache and use_cache) else "BYPASS")
        )
        if pos_cond is None:
            tokenize_kwargs: dict[str, Any] = {}
            if ref_items:
                tokenize_kwargs["minimax_ref_items"] = ref_items
            if keyframe_qwen_imgs:
                tokenize_kwargs["images"] = keyframe_qwen_imgs
            tokens = clip.tokenize(compiled_plan.compiled_prompt, **tokenize_kwargs)
            pos_cond = clip.encode_from_tokens_scheduled(tokens)
            qwen_calls += 1
            if cache and enc_cache_enabled:
                sz, st = cache.put_conditioning(pos_key, pos_cond, {"branch": "positive"})
                cond_cache_bytes += sz
                if st == "BYPASSED_UNSUPPORTED":
                    pos_state = st
                elif st == "STORED":
                    reloaded, _, _ = cache.get_conditioning(pos_key)
                    if reloaded and pos_cond and isinstance(pos_cond[0][0], torch.Tensor) and isinstance(reloaded[0][0], torch.Tensor):
                        t_orig = pos_cond[0][0].detach().cpu()
                        t_re = reloaded[0][0].detach().cpu()
                        roundtrip_diff = float((t_orig - t_re).abs().max().item())
                        orig_sha = hashlib.sha256(t_orig.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                        re_sha = hashlib.sha256(t_re.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                        orig_meta = pos_cond[0][1] if len(pos_cond[0]) > 1 and isinstance(pos_cond[0][1], dict) else {}
                        re_meta = reloaded[0][1] if len(reloaded[0]) > 1 and isinstance(reloaded[0][1], dict) else {}
                        tags_orig = orig_meta.get("minimax_token_tags")
                        tags_re = re_meta.get("minimax_token_tags")
                        tags_equal = bool(
                            torch.equal(tags_orig.detach().cpu(), tags_re.detach().cpu())
                            if isinstance(tags_orig, torch.Tensor) and isinstance(tags_re, torch.Tensor)
                            else (tags_orig == tags_re)
                        )
                        roundtrip_audit = {
                            "entry_count_orig": len(pos_cond),
                            "entry_count_reloaded": len(reloaded),
                            "tensor_shape": list(t_orig.shape),
                            "tensor_dtype": str(t_orig.dtype),
                            "orig_bytes_sha256": orig_sha,
                            "reloaded_bytes_sha256": re_sha,
                            "tensor_bytes_bitwise_equal": bool(orig_sha == re_sha and t_orig.dtype == t_re.dtype and t_orig.shape == t_re.shape),
                            "meta_keys_orig": sorted(str(k) for k in orig_meta.keys()),
                            "meta_keys_reloaded": sorted(str(k) for k in re_meta.keys()),
                            "minimax_token_tags_present": tags_orig is not None,
                            "minimax_token_tags_bitwise_equal": tags_equal,
                            "max_abs_diff": roundtrip_diff,
                        }

        neg_cond, _, neg_state = (
            cache.get_conditioning(neg_key) if (cache and enc_cache_enabled) else
            (None, {}, "BYPASSED_UNVERIFIABLE_MODEL" if (cache and use_cache) else "BYPASS")
        )
        neg_audit: dict[str, Any] | None = None
        if neg_cond is None:
            neg_tokens = clip.tokenize(negative_prompt or "")
            neg_cond = clip.encode_from_tokens_scheduled(neg_tokens)
            qwen_calls += 1
            if cache and enc_cache_enabled:
                sz, st = cache.put_conditioning(neg_key, neg_cond, {"branch": "negative"})
                cond_cache_bytes += sz
                if st == "BYPASSED_UNSUPPORTED":
                    neg_state = st
                elif st == "STORED":
                    nrel, _, _ = cache.get_conditioning(neg_key)
                    if nrel and neg_cond and isinstance(neg_cond[0][0], torch.Tensor) and isinstance(nrel[0][0], torch.Tensor):
                        no = neg_cond[0][0].detach().cpu()
                        nr = nrel[0][0].detach().cpu()
                        no_sha = hashlib.sha256(no.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                        nr_sha = hashlib.sha256(nr.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                        neg_audit = {
                            "tensor_shape": list(no.shape),
                            "tensor_dtype": str(no.dtype),
                            "orig_bytes_sha256": no_sha,
                            "reloaded_bytes_sha256": nr_sha,
                            "tensor_bytes_bitwise_equal": bool(no_sha == nr_sha and no.dtype == nr.dtype and no.shape == nr.shape),
                            "meta_keys": sorted(str(k) for k in (neg_cond[0][1].keys() if len(neg_cond[0]) > 1 else [])),
                        }

        text_ms = text_timer.elapsed_ms()

        cond_values: dict[str, Any] = {}
        if ref_blocks:
            cond_values["minimax_refs"] = ref_blocks
        if keyframes:
            cond_values["minimax_keyframes"] = keyframes
        if cond_values:
            pos_cond = _conditioning_set_values(pos_cond, cond_values)

        alloc_mb, res_mb = read_vram_peaks_mb()
        agg_vae_state = (
            "CORRUPT_RECOVERED"
            if "CORRUPT_RECOVERED" in vae_states
            else ("WARM_HIT" if vae_states and all(s == "WARM_HIT" for s in vae_states) else ("MISS" if vae_states else "NO_VAE"))
        )

        stats = BenchmarkStats(
            adapter=self.adapter_id,
            vae_cache_bytes=vae_cache_bytes,
            conditioning_cache_bytes=cond_cache_bytes,
            vae_cache_state=agg_vae_state,
            positive_cache_state=pos_state,
            negative_cache_state=neg_state,
            qwen_forward_calls=qwen_calls,
            vae_encode_calls=vae_calls,
            text_encode_ms=text_ms,
            cache_read_ms=cache_read_ms,
            total_wall_ms=total_timer.elapsed_ms(),
            vram_peak_allocated_mb=alloc_mb,
            vram_peak_reserved_mb=res_mb,
            frame_grid_valid=(mode == "image" or aligned_fc % 17 == 5),
            voice_conditioning_active=bool(compiled_plan.speakers),
            checkpoint_label=checkpoint_label or caps.variant,
            model_weights_fingerprint=model_fp[:16],
            requested_mode=requested_mode,
            resolved_mode=mode,
            active_ref_counts={
                "semantic_images": len(compiled_plan.semantic_images),
                "videos": len(compiled_plan.ref_videos),
                "audios": len(compiled_plan.ref_audios),
                "keyframes": len(keyframes),
            },
            active_keyframe_indices=[int(kf["resolved_frame_index"]) for kf in keyframes],
            per_asset_cache_decisions=per_asset_decisions,
            conditioning_roundtrip_max_abs_diff=0.0 if pos_state == "WARM_HIT" and roundtrip_diff is None else roundtrip_diff,
            extra={
                "checkpoint_variant": caps.variant,
                "warnings": list(caps.warnings),
                "model_identity": {"vae": vae_id_info, "audio_vae": aud_id_info, "clip": te_id_info},
                **({"conditioning_roundtrip_audit": roundtrip_audit} if roundtrip_audit else {}),
                **({"negative_roundtrip_audit": neg_audit} if neg_audit else {}),
            },
        )

        return AdapterExecutionResult(
            positive=pos_cond,
            negative=neg_cond,
            latent=latent,
            plan=compiled_plan,
            stats=stats,
            model=model,
        )
