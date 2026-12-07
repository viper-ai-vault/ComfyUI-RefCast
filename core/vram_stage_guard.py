"""Explicit VRAM stage boundary guard (`comfy_auto` default vs opt-in `staged_low_vram`)."""

from __future__ import annotations

import gc
import time

VALID_BOUNDARIES = ("post_encode", "post_sample", "pre_decode", "manual")
VALID_MODES = ("comfy_auto", "staged_low_vram")


def _cuda_mem_mb() -> tuple[float, float]:
    try:
        import torch

        if torch.cuda.is_available():
            return (
                round(torch.cuda.memory_allocated() / (1024 * 1024), 2),
                round(torch.cuda.memory_reserved() / (1024 * 1024), 2),
            )
    except Exception:
        pass
    return 0.0, 0.0


def guard_stage(boundary: str = "manual", mode: str = "comfy_auto") -> dict[str, str | bool | float]:
    """Execute explicit stage cleanup safely outside active sampler loops."""
    if boundary not in VALID_BOUNDARIES:
        raise ValueError(f"Unknown stage boundary '{boundary}'; expected one of {VALID_BOUNDARIES}")
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown VRAM guard mode '{mode}'; expected one of {VALID_MODES}")

    t0 = time.perf_counter()
    alloc_before, res_before = _cuda_mem_mb()
    cleared_comfy = False
    if mode == "staged_low_vram":
        gc.collect()
        try:
            import comfy.model_management as mm  # type: ignore

            mm.soft_empty_cache()
            if boundary in ("post_encode", "post_sample"):
                mm.unload_all_models()
            cleared_comfy = True
        except Exception:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    else:
        try:
            import comfy.model_management as mm  # type: ignore

            mm.soft_empty_cache()
            cleared_comfy = True
        except Exception:
            pass

    alloc_after, res_after = _cuda_mem_mb()
    return {
        "boundary": boundary,
        "mode": mode,
        "unloaded_models": bool(mode == "staged_low_vram" and cleared_comfy),
        "cuda_allocated_before_mb": alloc_before,
        "cuda_allocated_after_mb": alloc_after,
        "cuda_reserved_before_mb": res_before,
        "cuda_reserved_after_mb": res_after,
        "cuda_reserved_freed_mb": round(max(0.0, res_before - res_after), 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
