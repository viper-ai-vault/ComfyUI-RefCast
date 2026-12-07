"""Shared pytest fixtures and clean-room CPU mocks for ComfyUI-RefCast."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


def load_refcast_package():
    """Import ComfyUI-RefCast cleanly under package alias `comfyui_refcast` without mutating ComfyUI."""
    pkg_name = "comfyui_refcast"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    pkg_dir = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(pkg_dir / "__init__.py"),
        submodule_search_locations=[str(pkg_dir)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


refcast = load_refcast_package()


class DummyTokenizer:
    def __init__(self, vocab_size: int = 152064, tag: str = "tok_v1"):
        self.vocab_size = vocab_size
        self.tag = tag


class DummyClip:
    """CPU mock simulating ComfyUI CLIP/Qwen3-VL tokenization + encoding call counts."""

    def __init__(self, hidden_dim: int = 64, tag: str = "clip_v1", with_unsupported: bool = False):
        self.checkpoint_name = tag
        self.tokenizer = DummyTokenizer(tag=tag)
        self.patches = {}
        self.hidden_dim = hidden_dim
        self.with_unsupported = with_unsupported
        self.tokenize_calls = 0
        self.encode_calls = 0
        self.last_ref_items = None
        self.last_prompt = None

    def tokenize(self, prompt: str, **kwargs):
        self.tokenize_calls += 1
        self.last_prompt = prompt
        self.last_ref_items = kwargs.get("minimax_ref_items")
        return {"prompt": prompt, "kwargs": kwargs}

    def encode_from_tokens_scheduled(self, tokens):
        self.encode_calls += 1
        seed_val = (sum(ord(c) for c in (tokens["prompt"] or "")) % 97) / 100.0
        n_refs = len(tokens["kwargs"].get("minimax_ref_items") or [])
        seq = 12 + n_refs * 4
        t = torch.full((1, seq, self.hidden_dim), seed_val, dtype=torch.float32)
        pooled = torch.ones((1, self.hidden_dim), dtype=torch.float32) * (seed_val + 0.1)
        meta = {"pooled_output": pooled, "attention_mask": torch.ones((1, seq), dtype=torch.int64)}
        if self.with_unsupported:
            meta["opaque_hook"] = object()
        return [[t, meta]]


class DummyVideoVAE:
    """CPU mock simulating MiniMax/LTX Video VAE with call tracking."""

    def __init__(self, channels: int = 24, spatial_scale: int = 16, tag: str = "vae_v1"):
        self.checkpoint_name = tag
        self.channels = channels
        self.spatial_scale = spatial_scale
        self.encode_calls = 0

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        if pixels.ndim == 3:
            pixels = pixels.unsqueeze(0)
        t, h, w = pixels.shape[0], pixels.shape[1], pixels.shape[2]
        lt = 1 if t == 1 else ((t - 5) // 17) * 5 + 2 if t >= 5 else 2
        val = float(pixels.mean().item())
        return torch.full((1, self.channels, lt, max(1, h // self.spatial_scale), max(1, w // self.spatial_scale)), val)


class DummyAudioVAE:
    """CPU mock simulating MiniMax/LTX Audio VAE with call tracking."""

    def __init__(self, sample_rate: int = 32000, tag: str = "aud_v1"):
        self.checkpoint_name = tag
        self.audio_sample_rate = sample_rate
        self.sample_rate = sample_rate
        self.encode_calls = 0

    def encode(self, audio_or_tensor):
        self.encode_calls += 1
        if isinstance(audio_or_tensor, dict):
            wf = audio_or_tensor["waveform"]
            return {"waveform": wf.clone(), "sample_rate": self.sample_rate}
        length = audio_or_tensor.shape[1]
        t40 = max(1, round((length / self.audio_sample_rate) * 40))
        return torch.zeros((1, 32, 2, t40), dtype=torch.float32)

    def decode(self, latent):
        t = int(latent.shape[-1]) if hasattr(latent, "shape") else 20
        return torch.zeros((1, 1, max(320, t * 800)), dtype=torch.float32)


class DummyModel:
    def __init__(self, checkpoint_name: str = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"):
        self.checkpoint_name = checkpoint_name


@pytest.fixture
def sample_img():
    return torch.rand((1, 64, 96, 3), dtype=torch.float32)


@pytest.fixture
def sample_audio():
    t = torch.linspace(0, 1.0, 32000)
    wf = torch.sin(2 * torch.pi * 220 * t).view(1, 1, -1).to(torch.float32)
    return {"waveform": wf, "sample_rate": 32000}


@pytest.fixture
def dummy_factory():
    return {
        "model": DummyModel,
        "clip": DummyClip,
        "vae": DummyVideoVAE,
        "audio_vae": DummyAudioVAE,
    }
