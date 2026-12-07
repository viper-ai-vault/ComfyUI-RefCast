"""RefCastSceneDirector & RefCastDurationHelper nodes."""

from __future__ import annotations

import json
from typing import Any

import torch

from ..core.continuity_stitcher import select_ping_pong_anchors
from ..core.media_preprocess import PreprocessPolicy
from ..core.native_contracts import (
    align_h3_frames,
    align_ltx_frames,
    h3_audio_latent_t,
    h3_video_latent_t,
    ltx_video_latent_t,
    seconds_to_frames,
)
from ..core.prompt_compiler import compile_h3_prompt
from ..core.reference_plan import build_reference_plan


class RefCastSceneDirector:
    """Assemble ReferencePlan, compile prompt, configure keyframes/ping-pong anchors and PreprocessPolicy."""

    CATEGORY = "RefCast/Scene"
    FUNCTION = "execute"
    RETURN_TYPES = ("REFCAST_SCENE", "STRING", "STRING")
    RETURN_NAMES = ("refcast_scene", "compiled_prompt_preview", "plan_diagnostics")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "<Character 1> walks through <Location 1>.", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "auto_bind_wardrobe": ("BOOLEAN", {"default": True}),
                "allow_structured_passthrough": ("BOOLEAN", {"default": False}),
                "voice_lock": ("BOOLEAN", {"default": True}),
                "ref_image_size": (["max", "match", "custom_mp"], {"default": "max"}),
                "anchor_crop_mode": (["native", "cover_crop", "stretch"], {"default": "native"}),
                "motion_mode": (["leading_window", "compress_motion"], {"default": "leading_window"}),
                "max_ref_megapixels": ("FLOAT", {"default": 2.0, "min": 0.25, "max": 8.0, "step": 0.25}),
                "trim_audio_silence": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "ref_bundle": ("REF_BUNDLE",),
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "anchor_a": ("IMAGE",),
                "anchor_b": ("IMAGE",),
                "anchor_c": ("IMAGE",),
                "ping_pong_enabled": ("BOOLEAN", {"default": False}),
                "slot_index": ("INT", {"default": 0, "min": 0, "max": 9999}),
                "extra_item_image": ("IMAGE",),
                "extra_location_image": ("IMAGE",),
                "extra_style_image": ("IMAGE",),
                "extra_voice_audio": ("AUDIO",),
                "ref_spoken_transcript": ("STRING", {"default": "", "multiline": False}),
                "filter_unused_refs": ("BOOLEAN", {"default": True}),
            },
        }

    def execute(
        self,
        prompt: str,
        negative_prompt: str = "",
        auto_bind_wardrobe: bool = True,
        allow_structured_passthrough: bool = False,
        voice_lock: bool = True,
        ref_image_size: str = "max",
        anchor_crop_mode: str = "native",
        motion_mode: str = "leading_window",
        max_ref_megapixels: float = 2.0,
        trim_audio_silence: bool = True,
        ref_bundle: dict[str, Any] | None = None,
        first_frame: torch.Tensor | None = None,
        last_frame: torch.Tensor | None = None,
        anchor_a: torch.Tensor | None = None,
        anchor_b: torch.Tensor | None = None,
        anchor_c: torch.Tensor | None = None,
        ping_pong_enabled: bool = False,
        slot_index: int = 0,
        extra_item_image: torch.Tensor | None = None,
        extra_location_image: torch.Tensor | None = None,
        extra_style_image: torch.Tensor | None = None,
        extra_voice_audio: dict[str, Any] | None = None,
        ref_spoken_transcript: str = "",
        filter_unused_refs: bool = False,
    ):
        entries = list((ref_bundle or {}).get("entries", []))
        ping_pong_transition = "none"

        if extra_location_image is not None:
            entries.append({"asset_id": "scene_extra_loc", "role": "location", "kind": "image", "image": extra_location_image[:1]})
        if extra_style_image is not None:
            entries.append({"asset_id": "scene_extra_style", "role": "style", "kind": "image", "image": extra_style_image[:1]})
        if extra_item_image is not None:
            entries.append({"asset_id": "scene_extra_item", "role": "item", "kind": "image", "image": extra_item_image[:1]})
        if extra_voice_audio is not None and extra_voice_audio.get("waveform") is not None:
            entries.append({"asset_id": "scene_extra_voice", "role": "voice", "kind": "audio", "audio": extra_voice_audio})

        eff_first = first_frame
        eff_last = last_frame
        if ping_pong_enabled and anchor_a is not None and anchor_b is not None:
            eff_first, eff_last, ping_pong_transition = select_ping_pong_anchors(slot_index, anchor_a, anchor_b, anchor_c)

        if eff_first is not None:
            entries.append({"asset_id": "scene_first_frame", "role": "first_frame", "kind": "image", "image": eff_first[:1]})
        if eff_last is not None:
            entries.append({"asset_id": "scene_last_frame", "role": "last_frame", "kind": "image", "image": eff_last[:1]})

        combined_bundle = {
            "schema": "refcast_bundle_v1",
            "entries": entries,
            "warnings": list((ref_bundle or {}).get("warnings", [])),
        }
        policy = PreprocessPolicy(
            ref_image_size=ref_image_size,
            anchor_crop_mode=anchor_crop_mode,
            motion_mode=motion_mode,
            max_ref_megapixels=float(max_ref_megapixels),
            trim_audio_silence=bool(trim_audio_silence),
        )
        plan = build_reference_plan(combined_bundle, policy)
        transcripts = (ref_spoken_transcript.strip(),) if ref_spoken_transcript.strip() else ()
        preview_plan = compile_h3_prompt(
            prompt=prompt,
            plan=plan,
            auto_bind_wardrobe=auto_bind_wardrobe,
            allow_structured_passthrough=allow_structured_passthrough,
            voice_lock=voice_lock,
            ref_spoken_transcripts=transcripts,
            filter_unused_refs=bool(filter_unused_refs),
        )

        scene = {
            "schema": "refcast_scene_v1",
            "plan": plan,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "auto_bind_wardrobe": auto_bind_wardrobe,
            "allow_structured_passthrough": allow_structured_passthrough,
            "voice_lock": voice_lock,
            "ref_spoken_transcripts": transcripts,
            "policy": policy,
            "ping_pong_transition": ping_pong_transition,
            "filter_unused_refs": bool(filter_unused_refs),
        }
        diag = json.dumps(
            {
                "ping_pong_transition": ping_pong_transition,
                "policy": policy.to_dict(),
                "plan": preview_plan.to_summary_dict(),
            },
            indent=2,
        )
        return (scene, preview_plan.compiled_prompt, diag)


class RefCastDurationHelper:
    """Convert target seconds into exact MiniMax H3 (17k+5) or LTX-2.5 (8k+1) frame counts and latent shapes."""

    CATEGORY = "RefCast/Scene"
    FUNCTION = "execute"
    RETURN_TYPES = ("INT", "FLOAT", "INT", "INT", "STRING")
    RETURN_NAMES = ("frame_count", "actual_seconds", "video_latent_t", "audio_latent_t", "grid_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "target_seconds": ("FLOAT", {"default": 8.0, "min": 0.2, "max": 60.0, "step": 0.1}),
                "adapter": (["minimax_h3", "ltx25"], {"default": "minimax_h3"}),
                "fps": ("INT", {"default": 24, "min": 12, "max": 60}),
            }
        }

    def execute(self, target_seconds: float, adapter: str = "minimax_h3", fps: int = 24):
        frames = seconds_to_frames(target_seconds, adapter, fps=fps)
        actual_sec = round(frames / float(fps), 4)
        if adapter == "ltx25":
            vt = ltx_video_latent_t(align_ltx_frames(frames))
            at = max(1, round(actual_sec * 25.0))
            grid = "8k+1"
        else:
            vt = h3_video_latent_t(align_h3_frames(frames))
            at = h3_audio_latent_t(frames, fps=fps)
            grid = "17k+5"
        report = json.dumps(
            {
                "adapter": adapter,
                "grid": grid,
                "fps": fps,
                "target_seconds": target_seconds,
                "frame_count": frames,
                "actual_seconds": actual_sec,
                "video_latent_t": vt,
                "audio_latent_t": at,
            },
            indent=2,
        )
        return (frames, actual_sec, vt, at, report)


class RefCastInspector:
    """Zero-CLIP/Zero-VAE pre-flight inspector mapping final <Picture i>/<Video k>/<Audio j> ordinals, prompt compilation, and media previews."""

    CATEGORY = "RefCast/Scene"
    FUNCTION = "execute"
    RETURN_TYPES = ("REF_BUNDLE", "STRING", "IMAGE", "AUDIO")
    RETURN_NAMES = ("ref_bundle", "inspector_plan_json", "preview_images", "voice_audio")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ref_bundle": ("REF_BUNDLE",),
            },
            "optional": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "auto_bind_wardrobe": ("BOOLEAN", {"default": True}),
                "voice_lock": ("BOOLEAN", {"default": True}),
                "allow_structured_passthrough": ("BOOLEAN", {"default": False}),
                "filter_unused_refs": ("BOOLEAN", {"default": True}),
            },
        }

    def execute(
        self,
        ref_bundle: dict[str, Any],
        prompt: str = "",
        auto_bind_wardrobe: bool = True,
        voice_lock: bool = True,
        allow_structured_passthrough: bool = False,
        filter_unused_refs: bool = False,
    ):
        plan = build_reference_plan(ref_bundle)
        compiled_plan = compile_h3_prompt(
            prompt=prompt,
            plan=plan,
            auto_bind_wardrobe=auto_bind_wardrobe,
            allow_structured_passthrough=allow_structured_passthrough,
            voice_lock=voice_lock,
            filter_unused_refs=bool(filter_unused_refs),
        )

        # Build clean preview batch matching ActorLoader convention
        imgs: list[torch.Tensor] = []
        target_hw: tuple[int, int] | None = None
        for item in compiled_plan.semantic_images:
            im = item.entry.get("image")
            if isinstance(im, torch.Tensor):
                t = im[:1]
                if target_hw is None:
                    target_hw = (int(t.shape[1]), int(t.shape[2]))
                elif (int(t.shape[1]), int(t.shape[2])) != target_hw:
                    t = torch.nn.functional.interpolate(
                        t.permute(0, 3, 1, 2).float(),
                        size=target_hw,
                        mode="bilinear",
                        align_corners=False,
                    ).permute(0, 2, 3, 1)
                imgs.append(t.clamp(0.0, 1.0))
        preview_images = torch.cat(imgs, dim=0) if imgs else torch.zeros([1, 64, 64, 3], dtype=torch.float32)

        voice_audio = next(
            (a.entry.get("audio") for a in compiled_plan.ref_audios if isinstance(a.entry.get("audio"), dict)),
            None,
        )
        if voice_audio is None:
            voice_audio = {"waveform": torch.zeros([1, 1, 320], dtype=torch.float32), "sample_rate": 32000}

        slots = []
        for item in compiled_plan.items:
            tag = (
                f"<Picture {item.ordinal_in_modality}>"
                if item.kind == "image" and item.ordinal_in_modality is not None
                else (
                    f"<Video {item.ordinal_in_modality}>"
                    if item.kind == "video" and item.ordinal_in_modality is not None
                    else (
                        f"<Audio {item.ordinal_in_modality}>"
                        if item.kind == "audio" and item.ordinal_in_modality is not None
                        else f"keyframe:{item.role}"
                    )
                )
            )
            slots.append(
                {
                    "tag": tag,
                    "asset_id": item.asset_id,
                    "role": item.role,
                    "kind": item.kind,
                    "subject_id": item.subject_id,
                    "preset_name": item.preset_name,
                }
            )

        payload = {
            "slots": slots,
            "speakers": [
                {
                    "speaker_id": s.speaker_id,
                    "subject_id": s.subject_id,
                    "audio_tag": f"<Audio {s.native_audio_ordinal}>",
                    "audio_asset_id": s.audio_asset_id,
                }
                for s in compiled_plan.speakers
            ],
            "warnings": list(compiled_plan.warnings),
            "compiled_prompt": compiled_plan.compiled_prompt,
            "diagnostics": dict(compiled_plan.diagnostics),
        }
        return (ref_bundle, json.dumps(payload, indent=2), preview_images, voice_audio)
