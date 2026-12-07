"""Dual-Circuit disk Smart Cache (Circuit 1: Native VAE latents, Circuit 2: Zero-ReEncode conditioning)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from .conditioning_codec import (
    UnsupportedConditioningObject,
    _atomic_replace_with_retry,
    _unique_tmp_path,
    deserialize_conditioning_tree,
    serialize_conditioning_tree,
)

DEFAULT_MAX_CACHE_BYTES = 16 * 1024 * 1024 * 1024  # 16 GB disposable local cache budget


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        _atomic_replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _is_symlink_or_reparse(path: Path) -> bool:
    """Return True if path itself is a POSIX symlink or Windows symlink/junction reparse point."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        return bool(attrs & 0x0400)  # FILE_ATTRIBUTE_REPARSE_POINT (symlinks & directory junctions)
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _norm_real(p: Path) -> str:
    r = os.path.realpath(p)
    if r.startswith("\\\\?\\UNC\\"):
        r = "\\\\" + r[8:]
    elif r.startswith("\\\\?\\"):
        r = r[4:]
    return os.path.normcase(r)


def _assert_safe_dir(path: Path, ancestor: Path | None = None) -> Path:
    """Verify every existing path component from ancestor (if given) down to path is real and not symlinked."""
    check = Path(path)
    if _is_symlink_or_reparse(check):
        raise PermissionError(f"Symlink or reparse point forbidden in SmartCache path: {check}")
    if ancestor is not None:
        anc_real = _norm_real(ancestor)
        cur_real = _norm_real(check)
        try:
            contained = os.path.commonpath([anc_real, cur_real]) == anc_real
        except ValueError:
            contained = False
        if not contained:
            raise PermissionError(f"SmartCache path escapes cache root: {check} -> {cur_real}")
    return check


def _hash_tensor_dict(tensors: dict[str, torch.Tensor]) -> str:
    """Compute complete SHA-256 covering tensor names, shapes, dtypes, and every payload byte."""
    h = hashlib.sha256()
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().cpu().contiguous()
        h.update(f"{k}:{list(t.shape)}:{t.dtype};".encode("utf-8"))
        raw = t.view(torch.uint8).numpy().tobytes()
        h.update(len(raw).to_bytes(8, "little"))
        h.update(raw)
    return h.hexdigest()


class SmartCache:
    """Atomic, checksummed, evictable Dual-Circuit cache under models/refcast/.cache/."""

    def __init__(self, cache_root: Path, max_bytes: int = DEFAULT_MAX_CACHE_BYTES):
        self.root = _assert_safe_dir(Path(cache_root))
        self.root.mkdir(parents=True, exist_ok=True)
        _assert_safe_dir(self.root)
        self.vae_dir = _assert_safe_dir(self.root / "vae", self.root)
        self.enc_dir = _assert_safe_dir(self.root / "encoder", self.root)
        self.max_bytes = int(max_bytes)
        self.vae_dir.mkdir(parents=True, exist_ok=True)
        self.enc_dir.mkdir(parents=True, exist_ok=True)
        _assert_safe_dir(self.vae_dir, self.root)
        _assert_safe_dir(self.enc_dir, self.root)

    # --- Circuit 1: Native VAE Latents ---
    def get_vae_tensors(self, key: str) -> tuple[dict[str, torch.Tensor] | None, str]:
        p = self.vae_dir / f"{key}.safetensors"
        if not p.is_file():
            return None, "MISS"
        try:
            with safe_open(str(p), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
            expected_sha = meta.get("payload_sha256")
            tensors = safetensors_load_file(str(p), device="cpu")
            if not expected_sha or _hash_tensor_dict(tensors) != expected_sha:
                raise ValueError("VAE cache checksum mismatch")
            os.utime(p, None)
            return tensors, "WARM_HIT"
        except Exception:
            p.unlink(missing_ok=True)
            return None, "CORRUPT_RECOVERED"

    def put_vae_tensors(self, key: str, tensors: dict[str, torch.Tensor], meta: dict[str, Any] | None = None) -> int:
        p = self.vae_dir / f"{key}.safetensors"
        tmp = _unique_tmp_path(p)
        cpu_tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        payload_sha = _hash_tensor_dict(cpu_tensors)
        header = {
            "cache_key": key,
            "payload_sha256": payload_sha,
            "meta_json": json.dumps(meta or {}, sort_keys=True),
        }
        try:
            safetensors_save_file(cpu_tensors, str(tmp), metadata=header)
            _atomic_replace_with_retry(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)
        self.enforce_budget()
        return p.stat().st_size if p.is_file() else 0

    # --- Circuit 2: Zero-ReEncode Encoder Conditioning ---
    def get_conditioning(self, key: str) -> tuple[list | None, dict[str, Any], str]:
        p = self.enc_dir / f"{key}.safetensors"
        if not p.is_file():
            return None, {}, "MISS"
        try:
            cond, extra = deserialize_conditioning_tree(p)
            os.utime(p, None)
            return cond, extra, "WARM_HIT"
        except Exception:
            p.unlink(missing_ok=True)
            return None, {}, "CORRUPT_RECOVERED"

    def put_conditioning(self, key: str, conditioning: list, extra: dict[str, Any] | None = None) -> tuple[int, str]:
        p = self.enc_dir / f"{key}.safetensors"
        try:
            size_bytes = serialize_conditioning_tree(conditioning, p, extra_meta=extra)
            self.enforce_budget()
            return size_bytes, "STORED"
        except UnsupportedConditioningObject:
            return 0, "BYPASSED_UNSUPPORTED"

    def _safe_files_in(self, d: Path, pattern: str) -> list[Path]:
        _assert_safe_dir(d, self.root)
        out: list[Path] = []
        for f in d.glob(pattern):
            if _is_symlink_or_reparse(f):
                continue
            try:
                _assert_safe_dir(f, self.root)
                if f.is_file():
                    out.append(f)
            except (PermissionError, FileNotFoundError, OSError):
                continue
        return out

    def total_bytes(self) -> tuple[int, int]:
        vae_b = sum(f.stat().st_size for f in self._safe_files_in(self.vae_dir, "*.safetensors"))
        enc_b = sum(f.stat().st_size for f in self._safe_files_in(self.enc_dir, "*.safetensors"))
        return vae_b, enc_b

    def enforce_budget(self) -> int:
        """LRU-evict oldest cache entries and sweep stale crashed .tmp artifacts."""
        now = time.time()
        for d in (self.vae_dir, self.enc_dir):
            for tmp in self._safe_files_in(d, "*.tmp"):
                try:
                    if (now - tmp.stat().st_mtime) > 60.0:
                        tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        files = self._safe_files_in(self.vae_dir, "*.safetensors") + self._safe_files_in(self.enc_dir, "*.safetensors")
        total = sum(f.stat().st_size for f in files)
        if total <= self.max_bytes:
            return 0
        files.sort(key=lambda f: f.stat().st_mtime)
        removed = 0
        for f in files:
            if total <= self.max_bytes:
                break
            sz = f.stat().st_size
            try:
                _assert_safe_dir(f, self.root)
                f.unlink(missing_ok=True)
                total -= sz
                removed += 1
            except (OSError, PermissionError):
                pass
        return removed

    def clear_all(self) -> int:
        removed = 0
        for d in (self.vae_dir, self.enc_dir):
            for f in self._safe_files_in(d, "*.safetensors") + self._safe_files_in(d, "*.tmp"):
                try:
                    _assert_safe_dir(f, self.root)
                    f.unlink(missing_ok=True)
                    removed += 1
                except (OSError, PermissionError):
                    pass
        return removed
