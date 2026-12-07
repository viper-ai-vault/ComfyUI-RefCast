"""RefCastActorLoader (with Wardrobe Selector, Inspector, & Legacy Importer) + RefCastMergeBundles."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ..core.actor_container import load_actor_pack
from ..core.legacy_importer import import_legacy_safetensors
from ..core.reference_plan import merge_reference_groups
from .actor_builder import pack_to_bundle
from .paths import list_actor_files, resolve_safe_actor_path


class RefCastActorLoader:
    """Load .refactor.safetensors (with wardrobe switching & legacy import inspector) into REF_BUNDLE."""

    CATEGORY = "RefCast/Actors"
    FUNCTION = "execute"
    RETURN_TYPES = ("REF_BUNDLE", "IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("ref_bundle", "preview_images", "voice_audio", "inspector_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "actor_file": (list_actor_files(),),
                "wardrobe_preset": ("STRING", {"default": "default"}),
                "verify_checksums": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "legacy_pack_path": ("STRING", {"default": ""}),
                "vae_for_legacy": ("VAE",),
                "audio_vae_for_legacy": ("VAE",),
                "storage_root": ("STRING", {"default": ""}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return True

    @classmethod
    def IS_CHANGED(
        cls,
        actor_file: str = "",
        wardrobe_preset: str = "default",
        verify_checksums: bool = True,
        legacy_pack_path: str = "",
        storage_root: str = "",
        **kwargs,
    ):
        del kwargs
        sig_parts = [str(actor_file), str(wardrobe_preset), str(bool(verify_checksums)), str(legacy_pack_path)]
        try:
            if legacy_pack_path and legacy_pack_path.strip():
                lp = Path(legacy_pack_path.strip())
                if lp.is_file():
                    st = lp.stat()
                    sig_parts.extend([str(st.st_mtime_ns), str(st.st_size)])
            elif actor_file and actor_file != "(none)":
                target = resolve_safe_actor_path(actor_file, override=storage_root or None)
                if target.is_file():
                    st = target.stat()
                    sig_parts.extend([str(st.st_mtime_ns), str(st.st_size)])
        except Exception:
            pass
        return "|".join(sig_parts)

    def execute(
        self,
        actor_file: str,
        wardrobe_preset: str = "default",
        verify_checksums: bool = True,
        legacy_pack_path: str = "",
        vae_for_legacy: Any = None,
        audio_vae_for_legacy: Any = None,
        storage_root: str = "",
    ):
        legacy_status = None
        legacy_report = ""

        if legacy_pack_path and legacy_pack_path.strip():
            imp = import_legacy_safetensors(
                Path(legacy_pack_path.strip()),
                vae=vae_for_legacy,
                audio_vae=audio_vae_for_legacy,
            )
            legacy_status = imp.status
            legacy_report = imp.report
            if imp.pack is None:
                raise ValueError(f"Legacy import failed: {imp.report}")
            pack = imp.pack
            source_bytes = Path(legacy_pack_path.strip()).stat().st_size
            source_path = legacy_pack_path.strip()
        else:
            if not actor_file or actor_file == "(none)":
                raise FileNotFoundError("No .refactor.safetensors actor selected and no legacy_pack_path provided.")
            target = resolve_safe_actor_path(actor_file, override=storage_root or None)
            pack = load_actor_pack(target, verify_checksums=verify_checksums)
            source_bytes = target.stat().st_size
            source_path = str(target)

        bundle, preview_img, voice_aud = pack_to_bundle(pack, wardrobe_preset=wardrobe_preset)
        if preview_img is None:
            preview_img = torch.zeros([1, 64, 64, 3], dtype=torch.float32)
        if voice_aud is None:
            voice_aud = {"waveform": torch.zeros([1, 1, 320], dtype=torch.float32), "sample_rate": 32000}

        report = json.dumps(
            {
                "actor_name": pack.actor_name,
                "source_path": source_path,
                "file_bytes": source_bytes,
                "file_mb": round(source_bytes / (1024 * 1024), 3),
                "selected_wardrobe": bundle.get("wardrobe_preset", "default"),
                "available_wardrobes": pack.wardrobe_names(),
                "provenance": pack.provenance,
                "legacy_import_status": legacy_status,
                "legacy_import_report": legacy_report,
                "entry_count": len(pack.entries),
                "active_bundle_entries": len(bundle["entries"]),
            },
            indent=2,
        )
        return (bundle, preview_img, voice_aud, report)


class RefCastMergeBundles:
    """Deterministically merge up to 4 REF_BUNDLE inputs preserving stable IDs and resolving collisions."""

    CATEGORY = "RefCast/Actors"
    FUNCTION = "execute"
    RETURN_TYPES = ("REF_BUNDLE", "STRING")
    RETURN_NAMES = ("ref_bundle", "merge_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "bundle_1": ("REF_BUNDLE",),
                "bundle_2": ("REF_BUNDLE",),
                "bundle_3": ("REF_BUNDLE",),
                "bundle_4": ("REF_BUNDLE",),
            },
        }

    def execute(self, bundle_1=None, bundle_2=None, bundle_3=None, bundle_4=None):
        merged = merge_reference_groups([bundle_1, bundle_2, bundle_3, bundle_4])
        report = json.dumps(
            {
                "merged_entry_count": len(merged["entries"]),
                "asset_ids": [e.get("asset_id") for e in merged["entries"]],
                "warnings": merged.get("warnings", []),
            },
            indent=2,
        )
        return (merged, report)
