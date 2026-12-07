"""RefCastActorBuilder node: saves lossless compact .refactor.safetensors actor bundles."""

from __future__ import annotations

import json
from typing import Any

import torch

from ..core.actor_container import build_actor_pack, save_actor_pack
from ..core.media_preprocess import trim_audio_edges
from .paths import resolve_safe_actor_path


def _tensor_batch(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None:
        return None
    if t.ndim == 3:
        return t.unsqueeze(0)
    return t


def _concat_optional_batches(a: torch.Tensor | None, b: torch.Tensor | None) -> torch.Tensor | None:
    ta = _tensor_batch(a)
    tb = _tensor_batch(b)
    if ta is None:
        return tb
    if tb is None:
        return ta
    if ta.shape[1:] == tb.shape[1:]:
        return torch.cat([ta, tb], dim=0)
    return ta


def pack_to_bundle(pack, wardrobe_preset: str = "default") -> tuple[dict[str, Any], torch.Tensor | None, dict[str, Any] | None]:
    """Convert an in-memory RefCastActorPack into runtime REF_BUNDLE + preview batch + optional audio."""
    from ..core.actor_container import decode_png_uint8_tensor

    entries_out: list[dict[str, Any]] = []
    preview_imgs: list[torch.Tensor] = []
    voice_audio: dict[str, Any] | None = None

    selected = (wardrobe_preset or "default").strip()
    outfit_entries = [e for e in pack.entries if e.role == "outfit"]
    chosen_preset: str | None = None
    if outfit_entries:
        if selected and selected != "default" and any(e.preset_name == selected for e in outfit_entries):
            chosen_preset = selected
        elif any(e.preset_name == pack.default_wardrobe for e in outfit_entries):
            chosen_preset = pack.default_wardrobe
        else:
            chosen_preset = outfit_entries[0].preset_name

    aud_ord = 0
    for idx, e in enumerate(pack.entries):
        if e.role == "outfit" and chosen_preset is not None and e.preset_name != chosen_preset:
            continue
        subj_suffix = str(getattr(e, "subject_group", "") or "").strip()
        actor_group_val = (f"{pack.actor_name}:{subj_suffix}" if subj_suffix else pack.actor_name) if e.role in ("character", "subject", "outfit") else ""
        actor_alias_val = (subj_suffix or pack.actor_name) if e.role in ("character", "subject") else ""
        if e.kind == "image":
            img = decode_png_uint8_tensor(pack.tensors[e.tensor_keys[0]])
            preview_imgs.append(img)
            entries_out.append({
                "asset_id": f"{pack.actor_name}:{e.entry_id}",
                "actor_group": actor_group_val,
                "actor_alias": actor_alias_val,
                "role": e.role,
                "kind": "image",
                "image": img,
                "sha256": e.sha256,
                "preset_name": e.preset_name,
                "source_label": e.label,
            })
        elif e.kind == "video_frames":
            frames = torch.cat([decode_png_uint8_tensor(pack.tensors[k]) for k in e.tensor_keys], dim=0)
            entries_out.append({
                "asset_id": f"{pack.actor_name}:{e.entry_id}",
                "role": e.role,
                "kind": "video",
                "frames": frames,
                "fps": e.fps,
                "timestamps": getattr(e, "timestamps", None),
                "sha256": e.sha256,
                "preset_name": e.preset_name,
                "source_label": e.label,
            })
        elif e.kind == "audio":
            aud_ord += 1
            wf = pack.tensors[e.tensor_keys[0]]
            aud_dict = {"waveform": wf, "sample_rate": int(e.sample_rate)}
            if voice_audio is None:
                voice_audio = aud_dict
            entries_out.append({
                "asset_id": f"{pack.actor_name}:{e.entry_id}",
                "speaker_id": f"S{aud_ord}",
                "role": "voice",
                "kind": "audio",
                "audio": aud_dict,
                "sha256": e.sha256,
                "preset_name": e.preset_name,
                "source_label": e.label,
            })

    preview_batch = preview_imgs[0] if len(preview_imgs) == 1 else None
    if len(preview_imgs) > 1:
        same_shape = all(im.shape[1:] == preview_imgs[0].shape[1:] for im in preview_imgs)
        preview_batch = torch.cat(preview_imgs, dim=0) if same_shape else preview_imgs[0]

    bundle = {
        "schema": "refcast_bundle_v1",
        "actor_name": pack.actor_name,
        "wardrobe_preset": chosen_preset if chosen_preset is not None else "default",
        "available_wardrobes": pack.wardrobe_names(),
        "entries": entries_out,
        "warnings": [],
    }
    return bundle, preview_batch, voice_audio


class RefCastActorBuilder:
    """Build and atomically save a portable .refactor.safetensors actor container."""

    CATEGORY = "RefCast/Actors"
    FUNCTION = "execute"
    RETURN_TYPES = ("REF_BUNDLE", "STRING", "STRING")
    RETURN_NAMES = ("ref_bundle", "actor_path", "pack_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "actor_name": ("STRING", {"default": "Elena_Vance", "multiline": False}),
                "save_to_disk": ("BOOLEAN", {"default": True}),
                "overwrite": ("BOOLEAN", {"default": False}),
                "trim_audio_silence": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "identity_image": ("IMAGE",),
                "wardrobe_1_name": ("STRING", {"default": "emerald_coat"}),
                "wardrobe_1_image": ("IMAGE",),
                "wardrobe_2_name": ("STRING", {"default": "crimson_blazer"}),
                "wardrobe_2_image": ("IMAGE",),
                "wardrobe_3_name": ("STRING", {"default": ""}),
                "wardrobe_3_image": ("IMAGE",),
                "voice_audio": ("AUDIO",),
                "voice_label": ("STRING", {"default": "S1"}),
                "location_image": ("IMAGE",),
                "style_image": ("IMAGE",),
                "item_image": ("IMAGE",),
                "motion_frames": ("IMAGE",),
                "motion_fps": ("INT", {"default": 24, "min": 1, "max": 60}),
                "storage_root": ("STRING", {"default": ""}),
            },
        }

    def execute(
        self,
        actor_name: str,
        save_to_disk: bool = True,
        overwrite: bool = False,
        trim_audio_silence: bool = True,
        identity_image: torch.Tensor | None = None,
        wardrobe_1_name: str = "emerald_coat",
        wardrobe_1_image: torch.Tensor | None = None,
        wardrobe_2_name: str = "crimson_blazer",
        wardrobe_2_image: torch.Tensor | None = None,
        wardrobe_3_name: str = "",
        wardrobe_3_image: torch.Tensor | None = None,
        voice_audio: dict[str, Any] | None = None,
        voice_label: str = "S1",
        location_image: torch.Tensor | None = None,
        style_image: torch.Tensor | None = None,
        item_image: torch.Tensor | None = None,
        motion_frames: torch.Tensor | None = None,
        motion_fps: int = 24,
        storage_root: str = "",
    ):
        wardrobes: dict[str, torch.Tensor] = {}
        for w_name, w_img in (
            (wardrobe_1_name, wardrobe_1_image),
            (wardrobe_2_name, wardrobe_2_image),
            (wardrobe_3_name, wardrobe_3_image),
        ):
            if w_img is not None:
                clean = (w_name or "").strip() or f"outfit_{len(wardrobes) + 1}"
                wardrobes[clean] = w_img

        cleaned_audio = None
        if voice_audio is not None and voice_audio.get("waveform") is not None:
            wf = voice_audio["waveform"]
            sr = int(voice_audio["sample_rate"])
            if trim_audio_silence:
                wf = trim_audio_edges(wf, sr)
            cleaned_audio = {"waveform": wf, "sample_rate": sr}

        pack = build_actor_pack(
            actor_name=actor_name.strip() or "Actor",
            identity_images=identity_image,
            wardrobes=wardrobes or None,
            voice_audio=cleaned_audio,
            voice_preset_label=voice_label.strip() or "S1",
            location_images=location_image,
            style_images=style_image,
            item_images=item_image,
            motion_frames=motion_frames,
            motion_fps=motion_fps,
        )

        saved_path_str = "(in-memory only)"
        file_bytes = sum(t.numel() * t.element_size() for t in pack.tensors.values())
        if save_to_disk:
            dest = resolve_safe_actor_path(actor_name.strip() or "Actor", override=storage_root or None)
            save_actor_pack(pack, dest, overwrite=overwrite)
            saved_path_str = str(dest)
            file_bytes = dest.stat().st_size

        bundle, _, _ = pack_to_bundle(pack, wardrobe_preset=pack.default_wardrobe)
        report = json.dumps(
            {
                "actor_name": pack.actor_name,
                "saved_path": saved_path_str,
                "portable_bytes": file_bytes,
                "portable_mb": round(file_bytes / (1024 * 1024), 3),
                "wardrobes": pack.wardrobe_names(),
                "entries": [
                    {
                        "entry_id": e.entry_id,
                        "role": e.role,
                        "kind": e.kind,
                        "preset": e.preset_name,
                        "dims": [e.width, e.height],
                    }
                    for e in pack.entries
                ],
            },
            indent=2,
        )
        return (bundle, saved_path_str, report)
