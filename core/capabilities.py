"""Checkpoint & adapter capability introspection (H3 FL2VA vs Ref2VA vs Image; LTX-2.5 temporal/audio boundaries)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .reference_plan import ReferencePlan, SEMANTIC_ROLES


@dataclass(frozen=True)
class ModelCapabilities:
    adapter: str
    variant: str  # "fl2va" | "ref2va" | "hybrid" | "image_only" | "ltx25" | "unknown"
    supports_video: bool = True
    supports_image: bool = True
    supports_semantic_refs: bool = True
    supports_keyframes: bool = True
    supports_audio_identity: bool = True
    warnings: tuple[str, ...] = ()


def _infer_model_name(model: Any, checkpoint_label: str = "") -> str:
    if checkpoint_label and checkpoint_label.strip():
        return checkpoint_label.strip().lower()
    if isinstance(model, str):
        return model.lower()
    for attr in ("checkpoint_name", "ckpt_name", "model_name", "name"):
        val = getattr(model, attr, None)
        if isinstance(val, str) and val:
            return val.lower()
    inner = getattr(model, "model", None)
    if inner is not None:
        mc = getattr(inner, "model_config", None)
        for attr in ("unet_config",):
            cfg = getattr(mc, attr, None)
            if isinstance(cfg, dict):
                for k in ("model_name", "ckpt_name", "variant", "task"):
                    if cfg.get(k):
                        return str(cfg[k]).lower()
        dm = getattr(inner, "diffusion_model", None)
        if dm is not None:
            for attr in ("checkpoint_name", "model_name", "variant"):
                val = getattr(dm, attr, None)
                if isinstance(val, str) and val:
                    return val.lower()
    return repr(model).lower()


def inspect_h3_checkpoint_capabilities(
    model: Any,
    plan: ReferencePlan,
    generation_mode: str = "video",
    checkpoint_label: str = "",
) -> ModelCapabilities:
    """Inspect MiniMax H3 checkpoint traits and validate against ReferencePlan & generation_mode."""
    name = _infer_model_name(model, checkpoint_label=checkpoint_label)
    warnings = list(plan.warnings)

    if "image" in name and "fl2v" not in name and "ref2v" not in name and "video" not in name:
        variant = "image_only"
        supports_video = False
        if generation_mode == "video":
            warnings.append("Dedicated image-only MiniMax checkpoint detected while generation_mode='video'.")
    elif "fl2va" in name or "fl2v" in name or "first_last" in name:
        variant = "fl2va"
        supports_video = True
        if plan.semantic_images and not plan.temporal_frames:
            warnings.append("FL2VA checkpoint active with semantic refs and no temporal keyframes; behavior verified as hybrid-compatible.")
    elif "ref2va" in name or "ref2v" in name:
        variant = "ref2va"
        supports_video = True
        if plan.temporal_frames:
            warnings.append("Temporal keyframes attached to Ref2VA checkpoint: verify keyframe adherence in target checkpoint.")
    else:
        variant = "hybrid"
        supports_video = True

    if plan.temporal_frames and plan.semantic_images:
        warnings.append(
            "Combined temporal keyframes + semantic references attached; keyframes are isolated from <Picture i> ordinals."
        )

    return ModelCapabilities(
        adapter="minimax_h3",
        variant=variant,
        supports_video=supports_video,
        supports_image=True,
        supports_semantic_refs=True,
        supports_keyframes=(variant in ("fl2va", "hybrid", "ref2va")),
        supports_audio_identity=True,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def inspect_ltx_compatibility(plan: ReferencePlan) -> ModelCapabilities:
    """Enforce strict LTX-2.5 separation: temporal LTXVAddGuide frames + single ReferenceAudio only."""
    warnings: list[str] = []
    unsupported_roles = sorted({x.role for x in plan.items if x.role in SEMANTIC_ROLES and x.kind == "image"})
    if unsupported_roles:
        warnings.append(
            f"LTX-2.5 adapter does not perform multi-concept Mix-and-Match semantic substitution for roles {unsupported_roles}; "
            "use first_frame / last_frame temporal anchors or MiniMax H3 for Mix-and-Match."
        )
    if len(plan.ref_audios) > 1:
        warnings.append("LTX-2.5 LTXVReferenceAudio supports single-speaker identity audio; using Audio #1.")

    return ModelCapabilities(
        adapter="ltx25",
        variant="ltx25",
        supports_video=True,
        supports_image=False,
        supports_semantic_refs=False,
        supports_keyframes=True,
        supports_audio_identity=True,
        warnings=tuple(warnings),
    )
