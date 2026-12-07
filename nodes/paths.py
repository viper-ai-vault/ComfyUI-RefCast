"""Storage path resolution for RefCast actors, scenes, and disposable Dual-Circuit cache."""

from __future__ import annotations

import os
from pathlib import Path

from ..core.actor_container import sanitize_rel_filename


def get_refcast_base_dir(override: str | Path | None = None) -> Path:
    """Resolve ComfyUI/models/refcast cleanly with standalone fallback for unit tests."""
    if override:
        base = Path(override)
    else:
        try:
            import folder_paths  # type: ignore

            base = Path(folder_paths.models_dir) / "refcast"
        except Exception:
            base = Path(__file__).resolve().parents[1] / ".local_refcast"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_actors_dir(override: str | Path | None = None) -> Path:
    d = get_refcast_base_dir(override) / "actors"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_scenes_dir(override: str | Path | None = None) -> Path:
    d = get_refcast_base_dir(override) / "scenes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_cache_dir(override: str | Path | None = None) -> Path:
    d = get_refcast_base_dir(override) / ".cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_actor_files(override: str | Path | None = None) -> list[str]:
    """Enumerate relative paths to .refactor.safetensors files cleanly."""
    actors_dir = get_actors_dir(override)
    files = sorted(
        p.relative_to(actors_dir).as_posix()
        for p in actors_dir.rglob("*.refactor.safetensors")
        if p.is_file()
    )
    return files if files else ["(none)"]


def resolve_safe_actor_path(rel_name: str, override: str | Path | None = None) -> Path:
    actors_dir = Path(os.path.realpath(get_actors_dir(override)))
    rel = sanitize_rel_filename(rel_name, suffix=".refactor.safetensors")
    # Reject symlinks/junctions anywhere along parent components or final path escaping actors_dir
    candidate = actors_dir / rel
    target = Path(os.path.realpath(candidate))
    try:
        target.relative_to(actors_dir)
    except ValueError as exc:
        raise ValueError(f"Actor path escapes actors directory via symlink/junction: {rel_name!r}") from exc
    return target
