"""Tests for lossless typed JSON+safetensors conditioning codec (zero pickle, SHA-256 verified)."""

from __future__ import annotations

import pytest
import torch

from comfyui_refcast.core.conditioning_codec import (
    UnsupportedConditioningObject,
    deserialize_conditioning_tree,
    serialize_conditioning_tree,
)


def test_conditioning_codec_nested_roundtrip(tmp_path):
    t1 = torch.randn((1, 16, 64), dtype=torch.float32)
    t2 = torch.ones((1, 64), dtype=torch.float16)
    mask = torch.tensor([[1, 1, 0]], dtype=torch.int64)
    cond = [
        [t1, {"pooled_output": t2, "attention_mask": mask, "flags": [True, False, None, 42, 3.5, "ok"]}],
    ]
    out_file = tmp_path / "cond.safetensors"
    nbytes = serialize_conditioning_tree(cond, out_file, extra_meta={"branch": "positive"})
    assert nbytes > 0

    restored, extra = deserialize_conditioning_tree(out_file)
    assert extra == {"branch": "positive"}
    assert torch.equal(restored[0][0], t1)
    assert torch.equal(restored[0][1]["pooled_output"], t2)
    assert torch.equal(restored[0][1]["attention_mask"], mask)
    assert restored[0][1]["flags"] == [True, False, None, 42, 3.5, "ok"]


def test_conditioning_codec_preserves_tuples_and_bool_int_distinction(tmp_path):
    cond = [
        [torch.zeros((1, 4)), {"tup": (1, 2, True, False), "nested": {"x": (torch.ones(2), "s")}}]
    ]
    p = tmp_path / "tup.safetensors"
    serialize_conditioning_tree(cond, p)
    restored, _ = deserialize_conditioning_tree(p)
    tup = restored[0][1]["tup"]
    assert isinstance(tup, tuple)
    assert tup == (1, 2, True, False)
    assert isinstance(tup[0], int) and not isinstance(tup[0], bool)
    assert isinstance(tup[2], bool)
    assert isinstance(restored[0][1]["nested"]["x"], tuple)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64, torch.uint8])
def test_conditioning_codec_tensor_dtypes(tmp_path, dtype):
    val = torch.ones((2, 3), dtype=dtype)
    cond = [[val, {"k": val}]]
    p = tmp_path / f"dt_{str(dtype).split('.')[-1]}.safetensors"
    serialize_conditioning_tree(cond, p)
    restored, _ = deserialize_conditioning_tree(p)
    assert restored[0][0].dtype == dtype
    assert torch.equal(restored[0][0], val)


def test_conditioning_codec_rejects_unsupported_objects(tmp_path):
    class CustomOpaque:
        pass

    cond = [[torch.zeros((1, 4)), {"bad": CustomOpaque()}]]
    p = tmp_path / "bad.safetensors"
    with pytest.raises(UnsupportedConditioningObject):
        serialize_conditioning_tree(cond, p)
    assert not p.exists()


def test_conditioning_codec_corrupt_header_fails(tmp_path):
    p = tmp_path / "corrupt.safetensors"
    p.write_bytes(b"not a valid safetensors file at all")
    with pytest.raises(Exception):
        deserialize_conditioning_tree(p)


def test_cold_vs_warm_recursive_conditioning_bitwise_equal(tmp_path):
    """Verify cold vs warm conditioning trees have identical types, shapes, dtypes, and bitwise tensor values."""
    cond_cold = [
        [
            torch.randn((1, 32, 128), dtype=torch.float16),
            {
                "pooled_output": torch.randn((1, 128), dtype=torch.float32),
                "minimax_token_tags": torch.tensor([151652, 151653, 151669], dtype=torch.int64),
                "schedule": (0.0, 1.0, {"nested_flag": True}),
            },
        ]
    ]
    p = tmp_path / "cold_warm.safetensors"
    serialize_conditioning_tree(cond_cold, p, extra_meta={"branch": "positive"})
    cond_warm, extra = deserialize_conditioning_tree(p)
    assert extra == {"branch": "positive"}
    assert len(cond_warm) == len(cond_cold)
    assert cond_warm[0][0].dtype == cond_cold[0][0].dtype
    assert torch.equal(cond_warm[0][0], cond_cold[0][0])
    assert torch.equal(cond_warm[0][1]["pooled_output"], cond_cold[0][1]["pooled_output"])
    assert torch.equal(cond_warm[0][1]["minimax_token_tags"], cond_cold[0][1]["minimax_token_tags"])
    assert cond_warm[0][1]["schedule"] == cond_cold[0][1]["schedule"]
    assert isinstance(cond_warm[0][1]["schedule"], tuple)
