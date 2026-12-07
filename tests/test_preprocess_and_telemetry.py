"""Tests for media preprocessing policies, telemetry serialization, and edge-case frame/audio math."""

from __future__ import annotations

import json
import pytest
import torch

from comfyui_refcast.core.media_preprocess import (
    PreprocessPolicy,
    adapt_ref_video_frames,
    compute_ref_dimensions,
    prepare_anchor_frame,
    resample_audio_linear,
    resize_bhwc,
    trim_audio_edges,
)
from comfyui_refcast.core.native_contracts import assert_h3_av_shapes, seconds_to_frames
from comfyui_refcast.core.telemetry import BenchmarkStats, StageTimer


@pytest.mark.parametrize(
    "size_mode,src_w,src_h,tw,th",
    [
        ("max", 3000, 2000, 1344, 768),
        ("match", 1920, 1080, 1344, 768),
        ("custom_mp", 2048, 2048, 864, 480),
        ("max", 640, 480, 864, 480),  # Never upscales small refs
    ],
)
def test_compute_ref_dimensions_32px_aligned_and_no_upscale(size_mode, src_w, src_h, tw, th):
    pol = PreprocessPolicy(ref_image_size=size_mode, max_ref_megapixels=1.0)
    w, h = compute_ref_dimensions(src_w, src_h, tw, th, pol)
    assert w % 32 == 0 and h % 32 == 0
    assert w <= src_w or size_mode == "max" and src_w < 32
    assert w * h <= src_w * src_h + 32 * max(src_w, src_h)


@pytest.mark.parametrize("crop_mode,role", [("native", "first"), ("native", "last"), ("cover_crop", "first"), ("stretch", "last")])
def test_prepare_anchor_frame_modes(crop_mode, role):
    img = torch.rand((1, 200, 100, 3))
    pol = PreprocessPolicy(anchor_crop_mode=crop_mode)
    out = prepare_anchor_frame(img, 128, 64, role=role, policy=pol)
    assert out.shape == (1, 64, 128, 3)


def test_adapt_ref_video_frames_leading_and_compress():
    vid = torch.rand((40, 128, 256, 3))
    sel1, q1, ts1 = adapt_ref_video_frames(vid, max_target_frames=22, policy=PreprocessPolicy(motion_mode="leading_window"))
    sel2, q2, ts2 = adapt_ref_video_frames(vid, max_target_frames=22, policy=PreprocessPolicy(motion_mode="compress_motion"))
    assert sel1.shape[0] == 22 and sel2.shape[0] == 22
    assert q1.shape[0] == len(ts1) and q2.shape[0] == len(ts2)


def test_adapt_ref_video_rejects_short_clip():
    with pytest.raises(ValueError, match="at least 5 frames"):
        adapt_ref_video_frames(torch.rand((4, 64, 64, 3)), 22, PreprocessPolicy())


def test_trim_audio_edges_removes_silence_and_keeps_speech_tail():
    sr = 32000
    silence = torch.zeros((1, 1, sr))
    tone = torch.ones((1, 1, sr // 4)) * 0.5
    wf = torch.cat([silence, tone, silence], dim=-1)
    trimmed = trim_audio_edges(wf, sr, threshold=1e-3, pad_ms=80)
    assert trimmed.shape[-1] < wf.shape[-1]
    assert trimmed.shape[-1] >= tone.shape[-1]


def test_resample_audio_linear_changes_length():
    wf = torch.ones((1, 2, 16000))
    out = resample_audio_linear(wf, 16000, 32000)
    assert out.shape == (1, 2, 32000)


@pytest.mark.parametrize("sec,adapter", [(1.0, "minimax_h3"), (5.0, "minimax_h3"), (8.0, "minimax_h3"), (5.0, "ltx25"), (8.0, "ltx25")])
def test_seconds_to_frames_valid_grid(sec, adapter):
    f = seconds_to_frames(sec, adapter, fps=24)
    if adapter == "minimax_h3":
        assert f % 17 == 5
    else:
        assert f % 8 == 1


def test_assert_h3_av_shapes_passes_and_rejects():
    assert_h3_av_shapes((1, 24, 37, 30, 54), (1, 32, 2, 207), 864, 480, 124)
    with pytest.raises(ValueError):
        assert_h3_av_shapes((1, 16, 37, 30, 54), (1, 32, 2, 207), 864, 480, 124)


def test_benchmark_stats_write_and_timer(tmp_path):
    t = StageTimer()
    stats = BenchmarkStats(adapter="minimax_h3", portable_pack_bytes=123456, total_wall_ms=t.elapsed_ms())
    out = stats.write(tmp_path / "stats.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["portable_pack_bytes"] == 123456
    assert loaded["total_wall_ms"] >= 0.0


def test_resize_bhwc_crop_and_stretch():
    img = torch.rand((1, 100, 200, 3))
    c = resize_bhwc(img, 64, 64, crop="center")
    s = resize_bhwc(img, 64, 64, crop="disabled")
    assert c.shape == (1, 64, 64, 3) and s.shape == (1, 64, 64, 3)
