"""Registered ComfyUI node mappings for ComfyUI-RefCast."""

from .actor_builder import RefCastActorBuilder
from .actor_loader import RefCastActorLoader, RefCastMergeBundles
from .model_bridge import RefCastFrameStitcher, RefCastModelBridge, RefCastStageGuard
from .scene_director import RefCastDurationHelper, RefCastInspector, RefCastSceneDirector

NODE_CLASS_MAPPINGS = {
    "RefCastActorBuilder": RefCastActorBuilder,
    "RefCastActorLoader": RefCastActorLoader,
    "RefCastMergeBundles": RefCastMergeBundles,
    "RefCastInspector": RefCastInspector,
    "RefCastSceneDirector": RefCastSceneDirector,
    "RefCastDurationHelper": RefCastDurationHelper,
    "RefCastModelBridge": RefCastModelBridge,
    "RefCastStageGuard": RefCastStageGuard,
    "RefCastFrameStitcher": RefCastFrameStitcher,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RefCastActorBuilder": "RefCast Actor Builder",
    "RefCastActorLoader": "RefCast Actor Loader",
    "RefCastMergeBundles": "RefCast Merge Bundles",
    "RefCastInspector": "RefCast Inspector",
    "RefCastSceneDirector": "RefCast Scene Director",
    "RefCastDurationHelper": "RefCast Duration Helper",
    "RefCastModelBridge": "RefCast Model Bridge",
    "RefCastStageGuard": "RefCast Stage Guard",
    "RefCastFrameStitcher": "RefCast Frame Stitcher",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
