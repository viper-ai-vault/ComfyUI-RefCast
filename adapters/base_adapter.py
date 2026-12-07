"""Abstract adapter interface separating core RefCast logic from model-family native contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..core.media_preprocess import PreprocessPolicy
from ..core.reference_plan import ReferencePlan
from ..core.smart_cache import SmartCache
from ..core.telemetry import BenchmarkStats


@dataclass
class AdapterExecutionResult:
    positive: list
    negative: list
    latent: dict[str, Any]
    plan: ReferencePlan
    stats: BenchmarkStats
    model: Any = None


class BaseRefCastAdapter(ABC):
    """Base contract for any video/image generative model adapter."""

    adapter_id: str = "base"
    adapter_version: str = "1.0.0"

    @abstractmethod
    def execute_bridge(
        self,
        *,
        plan: ReferencePlan,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        frame_count: int,
        generation_mode: str,
        batch_size: int,
        model: Any,
        clip: Any,
        vae: Any,
        audio_vae: Any,
        cache: SmartCache | None,
        policy: PreprocessPolicy,
        auto_bind_wardrobe: bool = True,
        allow_structured_passthrough: bool = False,
        voice_lock: bool = True,
        use_cache: bool = True,
        ref_spoken_transcripts: tuple[str, ...] = (),
        guide_strength: float = 1.0,
        checkpoint_label: str = "",
        filter_unused_refs: bool = False,
    ) -> AdapterExecutionResult:
        raise NotImplementedError
