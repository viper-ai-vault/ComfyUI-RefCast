"""RefCastModelBridge, RefCastStageGuard, and RefCastFrameStitcher nodes."""

from __future__ import annotations

import json
from typing import Any

import torch

from ..adapters import LTX25Adapter, MiniMaxH3Adapter
from ..core.continuity_stitcher import crop_ltx_guide_latents, extract_clean_last_frame
from ..core.media_preprocess import PreprocessPolicy
from ..core.reference_plan import build_reference_plan
from ..core.smart_cache import SmartCache
from ..core.vram_stage_guard import VALID_BOUNDARIES, VALID_MODES, guard_stage
from .paths import get_cache_dir

_ADAPTERS = {
    "minimax_h3": MiniMaxH3Adapter(),
    "ltx25": LTX25Adapter(),
}


class RefCastModelBridge:
    """Compile and cache native model conditioning + AV latent (MiniMax H3 validated; LTX-2.5 experimental)."""

    CATEGORY = "RefCast/Bridge"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT", "STRING", "STRING", "MODEL")
    RETURN_NAMES = ("positive", "negative", "latent", "compiled_prompt", "benchmark_stats_json", "model")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "adapter": (["minimax_h3", "ltx25"], {"default": "minimax_h3"}),
                "generation_mode": (["auto", "video", "image"], {"default": "video"}),
                "width": ("INT", {"default": 864, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 480, "min": 32, "max": 4096, "step": 32}),
                "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 1}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 4}),
                "use_cache": ("BOOLEAN", {"default": True}),
                "max_cache_gb": ("FLOAT", {"default": 16.0, "min": 0.5, "max": 256.0, "step": 0.5}),
                "guide_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "refcast_scene": ("REFCAST_SCENE",),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
                "prompt_override": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt_override": ("STRING", {"default": "", "multiline": True}),
                "checkpoint_label": ("STRING", {"default": ""}),
                "storage_root": ("STRING", {"default": ""}),
            },
        }

    def execute(
        self,
        model: Any,
        clip: Any,
        adapter: str = "minimax_h3",
        generation_mode: str = "video",
        width: int = 864,
        height: int = 480,
        length: int = 124,
        batch_size: int = 1,
        use_cache: bool = True,
        max_cache_gb: float = 16.0,
        guide_strength: float = 1.0,
        refcast_scene: dict[str, Any] | None = None,
        vae: Any = None,
        audio_vae: Any = None,
        prompt_override: str = "",
        negative_prompt_override: str = "",
        checkpoint_label: str = "",
        storage_root: str = "",
    ):
        if adapter not in _ADAPTERS:
            raise ValueError(f"Unsupported adapter: {adapter}")

        scene = refcast_scene or {}
        plan = scene.get("plan") or build_reference_plan(None)
        prompt = prompt_override if prompt_override.strip() else scene.get("prompt", "")
        neg_prompt = negative_prompt_override if negative_prompt_override.strip() else scene.get("negative_prompt", "")
        policy = scene.get("policy") or PreprocessPolicy()

        cache = None
        if use_cache:
            max_bytes = int(float(max_cache_gb) * 1024 * 1024 * 1024)
            cache = SmartCache(get_cache_dir(storage_root or None), max_bytes=max_bytes)

        result = _ADAPTERS[adapter].execute_bridge(
            plan=plan,
            prompt=prompt,
            negative_prompt=neg_prompt,
            width=int(width),
            height=int(height),
            frame_count=int(length),
            generation_mode=generation_mode,
            batch_size=int(batch_size),
            model=model,
            clip=clip,
            vae=vae,
            audio_vae=audio_vae,
            cache=cache,
            policy=policy,
            auto_bind_wardrobe=bool(scene.get("auto_bind_wardrobe", True)),
            allow_structured_passthrough=bool(scene.get("allow_structured_passthrough", False)),
            voice_lock=bool(scene.get("voice_lock", True)),
            use_cache=bool(use_cache),
            ref_spoken_transcripts=tuple(scene.get("ref_spoken_transcripts", ())),
            guide_strength=float(guide_strength),
            checkpoint_label=checkpoint_label,
            filter_unused_refs=bool(scene.get("filter_unused_refs", False)),
        )
        result.stats.write(get_cache_dir(storage_root or None) / "last_benchmark_stats.json")
        out_model = result.model if result.model is not None else model
        return (
            result.positive,
            result.negative,
            result.latent,
            result.plan.compiled_prompt,
            result.stats.to_json(),
            out_model,
        )


class RefCastStageGuard:
    """Explicit opt-in low-VRAM / soft-cache boundary node between Encode, Sample, and Decode."""

    CATEGORY = "RefCast/Bridge"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("conditioning", "latent", "guard_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "boundary": (list(VALID_BOUNDARIES), {"default": "post_sample"}),
                "mode": (list(VALID_MODES), {"default": "comfy_auto"}),
            },
            "optional": {
                "conditioning": ("CONDITIONING",),
                "latent": ("LATENT",),
            },
        }

    def execute(
        self,
        boundary: str = "post_sample",
        mode: str = "comfy_auto",
        conditioning: list | None = None,
        latent: dict[str, Any] | None = None,
    ):
        info = guard_stage(boundary=boundary, mode=mode)
        try:
            rep_path = get_cache_dir(None) / f"last_stageguard_{boundary}_{mode}.json"
            rep_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        except Exception:
            pass
        out_cond = conditioning if conditioning is not None else []
        out_lat = latent if latent is not None else {"samples": torch.zeros([1, 24, 2, 4, 4])}
        return (out_cond, out_lat, json.dumps(info, indent=2))


class RefCastFrameStitcher:
    """Extract clean final decoded frame for shot-to-shot continuity or crop trailing LTX guide frames."""

    CATEGORY = "RefCast/Bridge"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "LATENT")
    RETURN_NAMES = ("clean_last_frame", "cropped_latent")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "images": ("IMAGE",),
                "latent": ("LATENT",),
                "crop_ltx_guides": ("BOOLEAN", {"default": False}),
                "num_guide_keyframes": ("INT", {"default": 0, "min": 0, "max": 64}),
            },
        }

    def execute(
        self,
        images: torch.Tensor | None = None,
        latent: dict[str, Any] | None = None,
        crop_ltx_guides: bool = False,
        num_guide_keyframes: int = 0,
    ):
        last = extract_clean_last_frame(images) if images is not None else torch.zeros([1, 64, 64, 3])
        out_lat = dict(latent) if latent is not None else {"samples": torch.zeros([1, 24, 2, 4, 4])}
        if crop_ltx_guides and latent is not None:
            kfs = int(num_guide_keyframes) or int(latent.get("guide_keyframe_count", 0))
            samples = latent["samples"]
            if getattr(samples, "is_nested", False):
                unbound = samples.unbind() if hasattr(samples, "unbind") else samples.tensors
                v_lat, a_lat = unbound[0], unbound[1]
                cv, ca = crop_ltx_guide_latents(v_lat, a_lat, kfs)
                try:
                    import comfy.nested_tensor as nt  # type: ignore

                    out_lat["samples"] = nt.NestedTensor((cv, ca))
                except Exception:
                    out_lat["samples"] = cv
                    out_lat["audio_samples"] = ca
            else:
                cv, _ = crop_ltx_guide_latents(samples, None, kfs)
                out_lat["samples"] = cv
        return (last, out_lat)
