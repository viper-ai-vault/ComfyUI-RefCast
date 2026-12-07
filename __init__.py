"""ComfyUI-RefCast: Clean-room portable AI actor containers, Dual-Circuit Smart Cache, and native H3/LTX-2.5 bridges."""

from pathlib import Path

if __package__:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
else:  # Standalone inspection (e.g. bare pytest collection at repo root)
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
if (Path(__file__).resolve().parent / "web" / "js").is_dir():
    WEB_DIRECTORY = "./web/js"
    __all__.append("WEB_DIRECTORY")
