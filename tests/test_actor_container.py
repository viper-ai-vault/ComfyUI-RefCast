"""Tests for .refactor.safetensors actor container, atomic I/O, SHA-256 verification & path safety."""

from __future__ import annotations

import pytest
import torch

from comfyui_refcast.core.actor_container import (
    MAX_PNG_PIXELS,
    build_actor_pack,
    decode_png_uint8_tensor,
    encode_png_uint8_tensor,
    load_actor_pack,
    sanitize_rel_filename,
    save_actor_pack,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Elena_Vance", "Elena_Vance.refactor.safetensors"),
        ("actors/sub/Hero", "actors/sub/Hero.refactor.safetensors"),
        ("Hero.safetensors", "Hero.refactor.safetensors"),
        ("Hero.refactor.safetensors", "Hero.refactor.safetensors"),
    ],
)
def test_sanitize_rel_filename_valid(raw, expected):
    assert sanitize_rel_filename(raw).as_posix() == expected


@pytest.mark.parametrize("bad", ["", "   ", "../secret", "a/../../etc/passwd"])
def test_sanitize_rel_filename_rejects_traversal(bad):
    with pytest.raises(ValueError):
        sanitize_rel_filename(bad)


def test_png_roundtrip_preserves_uint8_exactness():
    u8 = torch.randint(0, 256, (1, 32, 48, 3), dtype=torch.uint8)
    enc, sha, dims = encode_png_uint8_tensor(u8)
    assert dims == (48, 32)
    assert len(sha) == 64
    dec = decode_png_uint8_tensor(enc)
    dec_u8 = (dec * 255.0).round().to(torch.uint8)
    assert torch.equal(u8, dec_u8)


def test_png_pixel_limit_enforced():
    # Mock tensor shape large enough to exceed MAX_PNG_PIXELS without allocating massive RGB buffer?
    # Build shape just above sqrt(MAX_PNG_PIXELS)=4096 -> 4097x4097 ~ 50MB uint8
    big = torch.zeros((1, 4097, 4097, 3), dtype=torch.uint8)
    assert big.shape[1] * big.shape[2] > MAX_PNG_PIXELS
    with pytest.raises(ValueError, match="MAX_PNG_PIXELS"):
        encode_png_uint8_tensor(big)


def test_build_and_save_actor_roundtrip(tmp_path, sample_img, sample_audio):
    outfit2 = torch.rand_like(sample_img)
    pack = build_actor_pack(
        actor_name="Elena",
        identity_images=sample_img,
        wardrobes={"emerald": sample_img, "crimson": outfit2},
        voice_audio=sample_audio,
        location_images=sample_img,
        item_images=sample_img,
    )
    dest = tmp_path / "Elena.refactor.safetensors"
    save_actor_pack(pack, dest, overwrite=False)
    assert dest.is_file()
    loaded = load_actor_pack(dest, verify_checksums=True)
    assert loaded.actor_name == "Elena"
    assert loaded.wardrobe_names() == ["default", "emerald", "crimson"]
    assert len(loaded.entries) == len(pack.entries)


def test_save_actor_overwrite_protection(tmp_path, sample_img):
    pack = build_actor_pack(actor_name="NoClobber", identity_images=sample_img)
    dest = tmp_path / "NoClobber.refactor.safetensors"
    save_actor_pack(pack, dest, overwrite=False)
    with pytest.raises(FileExistsError):
        save_actor_pack(pack, dest, overwrite=False)
    save_actor_pack(pack, dest, overwrite=True)


def test_tampered_checksum_raises(tmp_path, sample_img):
    pack = build_actor_pack(actor_name="TamperCheck", identity_images=sample_img)
    # Tamper recorded hash cleanly before writing
    pack.entries[0].sha256 = "0" * 64
    dest = tmp_path / "Tamper.refactor.safetensors"
    save_actor_pack(pack, dest, overwrite=True)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        load_actor_pack(dest, verify_checksums=True)
    # Verify optional skip check still loads metadata cleanly
    loaded = load_actor_pack(dest, verify_checksums=False)
    assert loaded.actor_name == "TamperCheck"


def test_motion_frames_container_roundtrip(tmp_path):
    frames = torch.rand((5, 32, 32, 3), dtype=torch.float32)
    pack = build_actor_pack(actor_name="MotionActor", motion_frames=frames, motion_fps=24)
    dest = tmp_path / "Motion.refactor.safetensors"
    save_actor_pack(pack, dest, overwrite=True)
    loaded = load_actor_pack(dest, verify_checksums=True)
    motion_entry = next(e for e in loaded.entries if e.kind == "video_frames")
    assert len(motion_entry.tensor_keys) == 5
    assert motion_entry.fps == 24


def test_empty_actor_raises():
    with pytest.raises(ValueError, match="zero media assets"):
        build_actor_pack(actor_name="Empty")


def test_actor_loader_prevents_path_escape(tmp_path):
    from comfyui_refcast.nodes.paths import resolve_safe_actor_path

    with pytest.raises(ValueError):
        resolve_safe_actor_path("../../outside", override=tmp_path)
