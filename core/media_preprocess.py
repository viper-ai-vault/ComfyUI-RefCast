"""Explicit configurable image, video, and audio preprocessing for RefCast."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .native_contracts import (
    CANVAS_MULTIPLE,
    H3_FPS,
    H3_MAX_PIXELS,
    H3_REF_SHORT_EDGE,
    align_canvas,
    trim_h3_frames,
)


@dataclass(frozen=True)
class PreprocessPolicy:
    """Explicit image/video/audio preprocessing policy included in cache fingerprints."""

    ref_image_size: str = "max"       # "max" (2048 short edge), "match" (canvas area), or "custom_mp"
    anchor_crop_mode: str = "native"  # "native" (first=stretch, last=cover_crop), "cover_crop", or "stretch"
    motion_mode: str = "leading_window"  # "leading_window" or "compress_motion"
    max_ref_megapixels: float = 2.0
    trim_audio_silence: bool = True
    silence_threshold: float = 1e-3

    def to_dict(self) -> dict:
        return {
            "ref_image_size": self.ref_image_size,
            "anchor_crop_mode": self.anchor_crop_mode,
            "motion_mode": self.motion_mode,
            "max_ref_megapixels": float(self.max_ref_megapixels),
            "trim_audio_silence": bool(self.trim_audio_silence),
            "silence_threshold": float(self.silence_threshold),
        }


def compute_ref_dimensions(src_w: int, src_h: int, target_w: int, target_h: int, policy: PreprocessPolicy) -> tuple[int, int]:
    """Resolve 32px-aligned dimensions for a reference image without upscaling."""
    if policy.ref_image_size == "match":
        scale = min(1.0, math.sqrt((target_w * target_h) / max(1, src_w * src_h)))
    elif policy.ref_image_size == "custom_mp":
        max_px = max(32 * 32, int(policy.max_ref_megapixels * 1_000_000))
        scale = min(1.0, math.sqrt(max_px / max(1, src_w * src_h)))
    else:
        scale = min(1.0, H3_REF_SHORT_EDGE / max(1, min(src_w, src_h)))
    rw, rh = align_canvas(round(src_w * scale), round(src_h * scale), CANVAS_MULTIPLE)
    if rw > src_w and src_w >= CANVAS_MULTIPLE:
        rw = (src_w // CANVAS_MULTIPLE) * CANVAS_MULTIPLE
    if rh > src_h and src_h >= CANVAS_MULTIPLE:
        rh = (src_h // CANVAS_MULTIPLE) * CANVAS_MULTIPLE
    return rw, rh


def resize_bhwc(image: torch.Tensor, width: int, height: int, crop: str = "disabled") -> torch.Tensor:
    """Resize BHWC float tensor in [0, 1] cleanly using bilinear/bicubic PyTorch ops."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    b, sh, sw, _ = image.shape
    x = image[..., :3].permute(0, 3, 1, 2).to(torch.float32)
    if crop == "center" and (sw / max(1, sh)) != (width / max(1, height)):
        scale = max(width / max(1, sw), height / max(1, sh))
        nw = max(width, int(round(sw * scale)))
        nh = max(height, int(round(sh * scale)))
        x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False)
        x0 = max(0, (nw - width) // 2)
        y0 = max(0, (nh - height) // 2)
        x = x[:, :, y0 : y0 + height, x0 : x0 + width]
    elif (sh, sw) != (height, width):
        x = F.interpolate(x, size=(height, width), mode="bicubic", align_corners=False)
    return x.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()


def prepare_anchor_frame(image: torch.Tensor, width: int, height: int, role: str, policy: PreprocessPolicy) -> torch.Tensor:
    """Apply explicit first/last frame crop policy cleanly."""
    if policy.anchor_crop_mode == "stretch":
        crop = "disabled"
    elif policy.anchor_crop_mode == "cover_crop":
        crop = "center"
    else:
        crop = "disabled" if role == "first" else "center"
    return resize_bhwc(image[:1], width, height, crop=crop)


def adapt_ref_video_frames(frames: torch.Tensor, max_target_frames: int, policy: PreprocessPolicy) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Resize ref video canvas and return aligned video frames, 2fps Qwen frames, and timestamps."""
    t, vh, vw, _ = frames.shape
    if t < 5:
        raise ValueError("Reference video must contain at least 5 frames.")
    ratio = vw / max(1, vh)
    nom_w = 768 * ratio if ratio >= 1.0 else 768
    nom_h = 768 if ratio >= 1.0 else 768 / max(1e-6, ratio)
    if nom_w * nom_h > H3_MAX_PIXELS:
        s = math.sqrt(H3_MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    cw, ch = align_canvas(round(nom_w), round(nom_h), CANVAS_MULTIPLE)
    if vw * vh < cw * ch:
        cw, ch = align_canvas(vw, vh, CANVAS_MULTIPLE)

    if policy.motion_mode == "compress_motion" and t > max_target_frames:
        idx = torch.linspace(0, t - 1, max_target_frames).round().long()
        sel = frames[idx]
    else:
        sel = frames[: min(t, max_target_frames)]
    aligned_n = trim_h3_frames(sel.shape[0])
    sel = resize_bhwc(sel[:aligned_n], cw, ch, crop="disabled")

    step = max(1, H3_FPS // 2)
    sample_idx = list(range(0, sel.shape[0], step))
    qwen_frames = sel[sample_idx]
    timestamps = [i / 2.0 for i in range(len(sample_idx))]
    return sel, qwen_frames, timestamps


def trim_audio_edges(waveform: torch.Tensor, sample_rate: int, threshold: float = 1e-3, pad_ms: int = 80) -> torch.Tensor:
    """Trim leading and trailing silence from [B, C, L] or [C, L] waveform without stripping speech tails."""
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    mono = waveform[0].abs().max(dim=0).values
    active = torch.nonzero(mono > threshold, as_tuple=False).flatten()
    if active.numel() == 0:
        return waveform
    pad = int(sample_rate * pad_ms / 1000)
    start = max(0, int(active[0].item()) - pad)
    end = min(waveform.shape[-1], int(active[-1].item()) + pad + 1)
    return waveform[..., start:end].contiguous()


def resample_audio_linear(waveform: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    """Dependency-free linear/sinc-friendly audio resampling for CPU and runtime paths."""
    if src_sr == dst_sr:
        return waveform
    if waveform.ndim == 2:
        waveform = waveform.unsqueeze(0)
    new_len = max(1, int(round(waveform.shape[-1] * dst_sr / src_sr)))
    return F.interpolate(waveform.to(torch.float32), size=new_len, mode="linear", align_corners=False)


def uint8_to_float_bhwc(tensor_u8: torch.Tensor) -> torch.Tensor:
    """Convert uint8 NHWC/HWC image tensor cleanly to float32 [0, 1] BHWC."""
    if tensor_u8.ndim == 3:
        tensor_u8 = tensor_u8.unsqueeze(0)
    return tensor_u8.to(torch.float32).div_(255.0).clamp_(0.0, 1.0)


def float_bhwc_to_uint8(image: torch.Tensor) -> torch.Tensor:
    """Convert float BHWC image tensor to uint8 BHWC (lossy quantization step documented explicitly)."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    arr = (image[..., :3].detach().cpu().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    return arr.contiguous()
