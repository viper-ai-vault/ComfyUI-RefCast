"""Structured benchmark telemetry aligned with RefCast release scorecard requirements."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .native_contracts import CONTRACT_VERSION


@dataclass
class BenchmarkStats:
    adapter: str = "minimax_h3"
    contract_version: str = CONTRACT_VERSION
    portable_pack_bytes: int | None = None
    vae_cache_bytes: int | None = None
    conditioning_cache_bytes: int | None = None
    vae_cache_state: str | None = None
    positive_cache_state: str | None = None
    negative_cache_state: str | None = None
    qwen_forward_calls: int | None = None
    vae_encode_calls: int | None = None
    text_encode_ms: float | None = None
    cache_read_ms: float | None = None
    sampling_ms: float | None = None
    decode_ms: float | None = None
    total_wall_ms: float | None = None
    vram_peak_allocated_mb: float | None = None
    vram_peak_reserved_mb: float | None = None
    frame_grid_valid: bool | None = None
    voice_conditioning_active: bool | None = None
    checkpoint_label: str = ""
    model_weights_fingerprint: str = ""
    requested_mode: str = ""
    resolved_mode: str = ""
    active_ref_counts: dict[str, int] = field(default_factory=dict)
    active_keyframe_indices: list[int] = field(default_factory=list)
    per_asset_cache_decisions: list[dict[str, Any]] = field(default_factory=list)
    conditioning_roundtrip_max_abs_diff: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)

    def write(self, path: Path) -> Path:
        from .conditioning_codec import _atomic_replace_with_retry, _unique_tmp_path

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = _unique_tmp_path(path)
        try:
            tmp.write_text(self.to_json() + "\n", encoding="utf-8")
            _atomic_replace_with_retry(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path


def read_vram_peaks_mb() -> tuple[float | None, float | None]:
    """Read PyTorch CUDA allocated and reserved peak VRAM in MB without assuming availability."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None, None
        alloc = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        res = round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2)
        return alloc, res
    except Exception:
        return None, None


class StageTimer:
    """Simple monotonic millisecond timer for deterministic node telemetry."""

    def __init__(self):
        self.t0 = time.perf_counter()

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000.0, 2)
