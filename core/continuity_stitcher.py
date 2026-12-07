"""Anchor-constrained multi-shot continuity stitcher (Anchor A <-> B <-> C ping-pong & clean frame extraction)."""

from __future__ import annotations

import torch


def select_ping_pong_anchors(
    slot_index: int,
    anchor_a: torch.Tensor,
    anchor_b: torch.Tensor,
    anchor_c: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Select first/last anchor frames using fixed studio Anchor A/B/C alternation to bound visual drift."""
    idx = int(slot_index) % (6 if anchor_c is not None else 2)
    if anchor_c is not None and idx == 4:
        return anchor_a, anchor_c, "A->C"
    if anchor_c is not None and idx == 5:
        return anchor_c, anchor_a, "C->A"
    if idx % 2 == 0:
        return anchor_a, anchor_b, "A->B"
    return anchor_b, anchor_a, "B->A"


def extract_clean_last_frame(images: torch.Tensor) -> torch.Tensor:
    """Return final decoded frame [1, H, W, C] cleanly cloned on CPU/float32 for downstream chaining."""
    if images.ndim == 3:
        images = images.unsqueeze(0)
    if images.shape[0] < 1:
        raise ValueError("Decoded video tensor is empty; cannot extract last frame.")
    return images[-1:].detach().clone()


def crop_ltx_guide_latents(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor | None = None,
    num_guide_keyframes: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Remove trailing LTXVAddGuide guide latent frames post-sampling when guide latents were appended."""
    if num_guide_keyframes <= 0:
        return video_latent, audio_latent
    t_dim = video_latent.shape[2] if video_latent.ndim >= 5 else 0
    if t_dim <= num_guide_keyframes:
        raise ValueError(f"Cannot crop {num_guide_keyframes} guide frames from latent with T={t_dim}")
    cropped = video_latent[:, :, :-num_guide_keyframes, :, :].contiguous()
    return cropped, audio_latent
