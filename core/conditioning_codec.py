"""Safe typed recursive serialization for ComfyUI conditioning trees without pickle."""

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
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

CODEC_VERSION = "refcast-cond-codec-v1"


def _unique_tmp_path(target: Path) -> Path:
    return target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")


def _atomic_replace_with_retry(tmp: Path, dst: Path, retries: int = 8) -> None:
    for attempt in range(retries):
        try:
            os.replace(tmp, dst)
            return
        except PermissionError:
            if attempt >= retries - 1:
                raise
            time.sleep(0.015 * (attempt + 1))


class UnsupportedConditioningObject(ValueError):
    """Raised when conditioning contains a callable/hook/unknown object that must bypass cache."""


def _is_nested_tensor(obj: Any) -> bool:
    return bool(getattr(obj, "is_nested", False) and hasattr(obj, "unbind"))


def _encode_value(val: Any, tensors: dict[str, torch.Tensor], counter: list[int]) -> Any:
    if isinstance(val, torch.Tensor):
        if _is_nested_tensor(val):
            children = [_encode_value(c, tensors, counter) for c in val.unbind()]
            return {"__t__": "nested_tensor", "children": children}
        key = f"t_{counter[0]}"
        counter[0] += 1
        tensors[key] = val.detach().cpu().contiguous().clone()
        return {"__t__": "tensor", "key": key, "dtype": str(val.dtype), "shape": list(val.shape)}
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, list):
        return {"__t__": "list", "items": [_encode_value(x, tensors, counter) for x in val]}
    if isinstance(val, tuple):
        return {"__t__": "tuple", "items": [_encode_value(x, tensors, counter) for x in val]}
    if isinstance(val, dict):
        encoded_items = []
        for k, v in val.items():
            if not isinstance(k, str):
                raise UnsupportedConditioningObject(f"Non-string dict key in conditioning: {type(k).__name__}")
            encoded_items.append([k, _encode_value(v, tensors, counter)])
        return {"__t__": "dict", "items": encoded_items}
    raise UnsupportedConditioningObject(f"Unsupported object in conditioning tree: {type(val).__name__}")


def _decode_value(node: Any, tensors: dict[str, torch.Tensor]) -> Any:
    if node is None or isinstance(node, (bool, int, float, str)):
        return node
    if isinstance(node, dict) and "__t__" in node:
        tag = node["__t__"]
        if tag == "tensor":
            t = tensors[node["key"]]
            return t.clone()
        if tag == "nested_tensor":
            children = [_decode_value(c, tensors) for c in node["children"]]
            try:
                import comfy.nested_tensor

                return comfy.nested_tensor.NestedTensor(tuple(children))
            except Exception:
                return torch.nested.nested_tensor(children)
        if tag == "list":
            return [_decode_value(x, tensors) for x in node["items"]]
        if tag == "tuple":
            return tuple(_decode_value(x, tensors) for x in node["items"])
        if tag == "dict":
            return {k: _decode_value(v, tensors) for k, v in node["items"]}
    raise ValueError(f"Corrupt typed node in conditioning tree: {node!r}")


def serialize_conditioning_tree(conditioning: list, path: Path, extra_meta: dict[str, Any] | None = None) -> int:
    """Serialize full ComfyUI conditioning tree into safetensors + validated JSON header atomically."""
    tensors: dict[str, torch.Tensor] = {}
    counter = [0]
    tree = _encode_value(conditioning, tensors, counter)
    tree_json = json.dumps({"codec": CODEC_VERSION, "tree": tree, "extra": extra_meta or {}}, sort_keys=True, ensure_ascii=True)
    digest = hashlib.sha256(tree_json.encode("utf-8")).hexdigest()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    metadata = {"refcast_cond_tree": tree_json, "refcast_tree_sha256": digest, "refcast_codec": CODEC_VERSION}
    if not tensors:
        tensors["_empty"] = torch.zeros((1,), dtype=torch.uint8)
    try:
        safetensors_save_file(tensors, str(tmp), metadata=metadata)
        _atomic_replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path.stat().st_size if path.is_file() else 0


def deserialize_conditioning_tree(path: Path) -> tuple[list, dict[str, Any]]:
    """Reconstruct full ComfyUI conditioning tree losslessly with SHA-256 verification and fresh containers."""
    path = Path(path)
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if meta.get("refcast_codec") != CODEC_VERSION:
        raise ValueError("Conditioning cache codec mismatch")
    tree_json = meta.get("refcast_cond_tree")
    expected_sha = meta.get("refcast_tree_sha256")
    if not tree_json or hashlib.sha256(tree_json.encode("utf-8")).hexdigest() != expected_sha:
        raise ValueError("Conditioning cache metadata SHA-256 verification failed")
    payload = json.loads(tree_json)
    tensors = safetensors_load_file(str(path), device="cpu")
    cond = _decode_value(payload["tree"], tensors)
    if not isinstance(cond, list):
        raise ValueError("Conditioning root must be a list")
    return cond, dict(payload.get("extra") or {})
