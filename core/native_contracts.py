"""Pinned native ComfyUI MiniMax H3 and LTX-2.5 tensor/grid contracts and assertions."""

from __future__ import annotations

import math

CONTRACT_VERSION = "refcast-contracts-2026.12.01"

CANVAS_MULTIPLE = 32
H3_FPS = 24
H3_MAX_PIXELS = 768 * 1344
H3_REF_SHORT_EDGE = 2048
H3_AUDIO_SAMPLE_RATE = 32000
H3_AUDIO_LATENT_FPS = 40
H3_QWEN_HIDDEN_DIM = 5120
H3_VIDEO_LATENT_CHANNELS = 24
H3_AUDIO_LATENT_CHANNELS = 32
H3_MAX_REF_IMAGES = 9
H3_MAX_REF_VIDEOS = 3
H3_MAX_REF_AUDIOS = 3

LTX_FPS = 24
LTX_VIDEO_LATENT_CHANNELS = 128
LTX_AUDIO_SAMPLE_RATE = 44100

MINIMAX_EXTRA_TOKENS = {
    "<d>": 151669,
    "</d>": 151670,
    "<|cutoff|>": 151671,
    "<|lyrics_start|>": 151672,
    "<|lyrics_end|>": 151673,
    "<|caption_start|>": 151674,
    "<|caption_end|>": 151675,
}


def align_h3_frames(n: int) -> int:
    """Snap frame count upward to native MiniMax H3 17k + 5 grid (min 5)."""
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def trim_h3_frames(n: int) -> int:
    """Snap frame count downward to native MiniMax H3 17k + 5 grid (min 5)."""
    n = max(5, int(n))
    while n % 17 != 5 and n > 5:
        n -= 1
    return n


def h3_video_latent_t(frame_count: int) -> int:
    """Native H3 temporal latent token count matching nodes_minimax_h3.video_latent_t."""
    if frame_count <= 5:
        return 2
    return ((frame_count - 5) // 17) * 5 + 2


def h3_audio_latent_t(frame_count: int, fps: int = H3_FPS) -> int:
    """Native H3 audio latent token length at 40 Hz audio latent rate."""
    return round((frame_count / fps) * H3_AUDIO_LATENT_FPS)


def align_ltx_frames(n: int) -> int:
    """Snap frame count upward to native LTX 8k + 1 grid (min 9)."""
    n = max(9, int(n))
    return ((n - 1 + 7) // 8) * 8 + 1


def ltx_video_latent_t(frame_count: int) -> int:
    """Native LTX temporal latent token count."""
    return ((frame_count - 1) // 8) + 1


def align_canvas(width: int, height: int, multiple: int = CANVAS_MULTIPLE) -> tuple[int, int]:
    """Align spatial dimensions strictly to a multiple of 32 (minimum 32)."""
    w = max(multiple, round(int(width) / multiple) * multiple)
    h = max(multiple, round(int(height) / multiple) * multiple)
    return int(w), int(h)


def seconds_to_frames(seconds: float, adapter: str, fps: int = 24) -> int:
    """Convert desired duration in seconds into adapter-native aligned frame count."""
    raw = max(1, math.ceil(float(seconds) * fps))
    if adapter == "ltx25":
        return align_ltx_frames(raw)
    return align_h3_frames(raw)


def assert_h3_av_shapes(video_shape, audio_shape, width: int, height: int, frame_count: int) -> None:
    """Validate native H3 NestedTensor video/audio shapes strictly."""
    if len(video_shape) != 5 or video_shape[1] != H3_VIDEO_LATENT_CHANNELS:
        raise ValueError(f"Invalid H3 video latent shape: {tuple(video_shape)}")
    exp_t = h3_video_latent_t(frame_count)
    exp_h, exp_w = height // 16, width // 16
    if tuple(video_shape[2:]) != (exp_t, exp_h, exp_w):
        raise ValueError(f"H3 video shape {tuple(video_shape[2:])} != expected {(exp_t, exp_h, exp_w)}")
    if len(audio_shape) != 4 or audio_shape[1] != H3_AUDIO_LATENT_CHANNELS or audio_shape[2] != 2:
        raise ValueError(f"Invalid H3 audio latent shape: {tuple(audio_shape)}")


def assert_ltx_shapes(video_shape, width: int, height: int, frame_count: int) -> None:
    """Validate native LTX-2.5 video latent shape strictly."""
    if len(video_shape) != 5 or video_shape[1] != LTX_VIDEO_LATENT_CHANNELS:
        raise ValueError(f"Invalid LTX video latent shape: {tuple(video_shape)}")
    exp_t = ltx_video_latent_t(frame_count)
    exp_h, exp_w = height // 32, width // 32
    if tuple(video_shape[2:]) != (exp_t, exp_h, exp_w):
        raise ValueError(f"LTX video shape {tuple(video_shape[2:])} != expected {(exp_t, exp_h, exp_w)}")


def assert_ltx_ref_audio_tokens(ref_tokens_shape) -> None:
    """Validate reshaped LTXVReferenceAudio tokens [B, T_ref, C*F]."""
    if len(ref_tokens_shape) != 3 or ref_tokens_shape[0] < 1 or ref_tokens_shape[1] < 1 or ref_tokens_shape[2] < 1:
        raise ValueError(f"Invalid LTX ref_audio token shape: {tuple(ref_tokens_shape)}")
