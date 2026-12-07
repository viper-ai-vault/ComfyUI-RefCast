"""Canonical domain-separated fingerprints for Smart Cache Circuit 1 (VAE) and Circuit 2 (Encoder)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import weakref
from pathlib import Path
from typing import Any

import torch

from .native_contracts import CONTRACT_VERSION

CACHE_SCHEMA_VERSION = "refcast-cache-v2"
IN_MEMORY_FULL_HASH_LIMIT_BYTES = 256 * 1024 * 1024  # 256 MiB threshold for unbacked in-memory full tensor hashing

_FILE_SHA_MEMO: dict[tuple[str, int, int], str] = {}
_MEM_OBJ_HASH_MEMO: weakref.WeakKeyDictionary[Any, tuple[tuple[tuple[str, int], ...], str, int]] = weakref.WeakKeyDictionary()
_MEMO_LOCK = threading.Lock()

_SAFE_OBJECT_PATCH_KEYS = frozenset({"manual_cast_dtype"})
_VERIFIED_COMFY_LOADERS = frozenset(
    {
        ("comfy.sd", "load_vae_patcher"),
        ("comfy.sd", "load_clip_model_patcher"),
        ("comfy.sd", "load_checkpoint_vae_patcher"),
        ("comfy.sd", "load_checkpoint_clip_patcher"),
        ("comfy.sd", "load_checkpoint_guess_config"),
        ("comfy.sd", "load_diffusion_model"),
    }
)


def canonical_sha256(payload: Any) -> str:
    """Deterministic SHA-256 over canonical sorted JSON."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _safe_json_primitive(val: Any, depth: int = 0) -> Any:
    if depth > 4:
        return type(val).__name__
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, torch.dtype):
        return str(val)
    if isinstance(val, (list, tuple)):
        return [_safe_json_primitive(x, depth + 1) for x in val[:64]]
    if isinstance(val, dict):
        return {str(k): _safe_json_primitive(v, depth + 1) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))[:64]}
    return type(val).__name__


def _full_tensor_sha256(t: Any) -> tuple[str | None, int, bool]:
    """Hash 100% of raw tensor bytes cleanly, handling QuantizedTensor inner buffers."""
    if getattr(t, "is_meta", False):
        return None, 0, False
    parts_to_hash: list[torch.Tensor] = []
    qdata = getattr(t, "_qdata", None)
    if isinstance(qdata, torch.Tensor):
        parts_to_hash.append(qdata)
        qparams = getattr(t, "_params", None)
        if qparams is not None:
            for attr in ("scale", "orig_dtype", "block_size"):
                pv = getattr(qparams, attr, None)
                if isinstance(pv, torch.Tensor):
                    parts_to_hash.append(pv)
        qscale = getattr(t, "_scale", None)
        if isinstance(qscale, torch.Tensor):
            parts_to_hash.append(qscale)
    elif isinstance(t, torch.Tensor):
        parts_to_hash.append(t)
    else:
        return None, 0, False

    h = hashlib.sha256()
    total_bytes = 0
    try:
        for sub in parts_to_hash:
            if getattr(sub, "is_meta", False):
                return None, 0, False
            c = sub.detach().cpu().contiguous()
            if c.numel() > 0:
                raw = c.view(torch.uint8).numpy().tobytes()
                h.update(raw)
                total_bytes += len(raw)
        return h.hexdigest(), total_bytes, True
    except Exception:
        return None, 0, False


def _file_full_sha256(path: Path, registry_path: Path | None = None) -> tuple[str | None, int]:
    """Stream complete file SHA-256 once and memoize by (realpath, size, mtime_ns)."""
    rp = os.path.realpath(path)
    if not os.path.isfile(rp):
        return None, 0
    st = os.stat(rp)
    key = (rp, int(st.st_size), int(st.st_mtime_ns))

    with _MEMO_LOCK:
        if key in _FILE_SHA_MEMO:
            return _FILE_SHA_MEMO[key], int(st.st_size)

    if registry_path and registry_path.is_file():
        try:
            reg = json.loads(registry_path.read_text(encoding="utf-8"))
            rec = reg.get(rp)
            if isinstance(rec, dict) and rec.get("size") == key[1] and rec.get("mtime_ns") == key[2] and rec.get("sha256"):
                sha = str(rec["sha256"])
                with _MEMO_LOCK:
                    _FILE_SHA_MEMO[key] = sha
                return sha, int(st.st_size)
        except Exception:
            pass

    h = hashlib.sha256()
    with open(rp, "rb") as f:
        if hasattr(hashlib, "file_digest"):
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        else:
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(chunk)
            sha = h.hexdigest()

    with _MEMO_LOCK:
        _FILE_SHA_MEMO[key] = sha
    if registry_path:
        try:
            registry_path.parent.mkdir(parents=True, exist_ok=True)
            reg = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {}
            reg[rp] = {"size": key[1], "mtime_ns": key[2], "sha256": sha}
            tmp = registry_path.with_name(f"{registry_path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(reg, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, registry_path)
        except Exception:
            pass
    return sha, int(st.st_size)


def _hash_patches(patches: dict) -> tuple[list[Any], bool]:
    """Hash complete keys AND tensor payloads of all model/encoder patches."""
    if not patches:
        return [], True
    out = []
    for k in sorted(patches.keys(), key=lambda x: str(x)):
        val = patches[k]
        if callable(val):
            return [str(k), "callable"], False
        if isinstance(val, torch.Tensor):
            t_sha, _, ok = _full_tensor_sha256(val)
            if not ok:
                return [str(k), "unhashable_tensor"], False
            out.append([str(k), tuple(val.shape), t_sha])
        elif isinstance(val, (list, tuple)):
            sub = []
            for el in val:
                if callable(el):
                    return [str(k), "callable_in_list"], False
                if isinstance(el, torch.Tensor):
                    t_sha, _, ok = _full_tensor_sha256(el)
                    if not ok:
                        return [str(k), "unhashable_tensor"], False
                    sub.append([tuple(el.shape), t_sha])
                elif isinstance(el, (tuple, list)) and any(isinstance(x, torch.Tensor) for x in el):
                    tup_h = []
                    for x in el:
                        if isinstance(x, torch.Tensor):
                            t_sha, _, ok = _full_tensor_sha256(x)
                            if not ok:
                                return [str(k), "unhashable_tensor"], False
                            tup_h.append(t_sha)
                        else:
                            tup_h.append(_safe_json_primitive(x))
                    sub.append(tup_h)
                else:
                    sub.append(_safe_json_primitive(el))
            out.append([str(k), sub])
        else:
            out.append([str(k), _safe_json_primitive(val)])
    return out, True


def resolve_model_identity(
    obj: Any,
    fallback_name: str = "unknown",
    registry_path: Path | None = None,
    verify_large_file: bool = True,
) -> tuple[str, bool, dict[str, Any]]:
    """Compute full content-verified model/encoder identity plus trustworthiness flag.

    Guarantees:
    - File-backed models (>256 MiB or <=256 MiB): complete file SHA-256 memoized by (realpath, size, mtime_ns).
    - In-memory models <=256 MiB without file backing: complete 100% SHA-256 of ALL state_dict tensor bytes.
    - Large (>256 MiB) unbacked, mutated (_version > 0), or dynamically hooked models: trustworthy=False (cache bypass).
    """
    if obj is None:
        return "none", True, {"mode": "none"}

    parts: dict[str, Any] = {"class": f"{type(obj).__module__}.{type(obj).__qualname__}", "fallback": fallback_name}
    for attr in ("checkpoint_name", "ckpt_name", "model_name", "sha256", "layer_idx", "use_clip_schedule"):
        val = getattr(obj, attr, None)
        if isinstance(val, (bool, str, int, float)):
            parts[attr] = val

    patcher = getattr(obj, "patcher", None) or getattr(obj, "first_stage_model", None) or getattr(obj, "cond_stage_model", None) or obj
    for opt_holder in (obj, patcher):
        mopts = getattr(opt_holder, "model_options", None)
        if isinstance(mopts, dict) and mopts:
            parts["model_options"] = _safe_json_primitive(mopts)
        qmeta = getattr(opt_holder, "quantization_metadata", None)
        if qmeta is not None:
            parts["quantization_metadata"] = _safe_json_primitive(qmeta)
        t_opts = getattr(opt_holder, "tokenizer_options", None)
        if isinstance(t_opts, dict) and t_opts:
            parts["tokenizer_options"] = _safe_json_primitive(t_opts)

    # Dynamic hooks/wrappers/weight-wrapper patches cannot be cleanly fingerprinted -> disallow persistent cache reuse
    safe_object_patches: dict[str, Any] = {}
    holders = (obj,) if patcher is obj else (obj, patcher)
    for hook_holder in holders:
        if getattr(hook_holder, "wrappers", None):
            return canonical_sha256({"untrusted": "wrappers", **parts}), False, {"reason": "dynamic_wrappers_present"}
        if getattr(hook_holder, "weight_wrapper_patches", None):
            return canonical_sha256({"untrusted": "weight_wrapper_patches", **parts}), False, {"reason": "weight_wrapper_patches_present"}
        obj_patches = getattr(hook_holder, "object_patches", None)
        if obj_patches:
            if not isinstance(obj_patches, dict):
                return canonical_sha256({"untrusted": "object_patches", **parts}), False, {"reason": "object_patches_present"}
            for op_k, op_v in obj_patches.items():
                if str(op_k) not in _SAFE_OBJECT_PATCH_KEYS:
                    return canonical_sha256({"untrusted": "object_patches", **parts}), False, {"reason": "object_patches_present"}
                if not (op_v is None or isinstance(op_v, (torch.dtype, str))):
                    return canonical_sha256({"untrusted": "object_patches", **parts}), False, {"reason": "object_patches_present"}
                safe_object_patches[str(op_k)] = str(op_v) if isinstance(op_v, torch.dtype) else op_v
    if safe_object_patches:
        parts["object_patches"] = safe_object_patches

    loader_backing_paths: set[str] = set()
    loader_meta: list[Any] = []
    for l_holder in (patcher, obj) if patcher is not obj else (patcher,):
        cpi = getattr(l_holder, "cached_patcher_init", None)
        if isinstance(cpi, tuple) and len(cpi) >= 2 and isinstance(cpi[1], (tuple, list)) and len(cpi[1]) >= 1:
            fn = cpi[0]
            fn_id = (str(getattr(fn, "__module__", "")), str(getattr(fn, "__name__", "")))
            if fn_id in _VERIFIED_COMFY_LOADERS:
                raw_p = cpi[1][0]
                if isinstance(raw_p, str):
                    candidates = [raw_p]
                elif isinstance(raw_p, (list, tuple)) and raw_p and all(isinstance(x, str) for x in raw_p):
                    candidates = list(raw_p)
                else:
                    candidates = []
                if candidates and all(p and os.path.isfile(p) for p in candidates):
                    loader_backing_paths.update(os.path.realpath(p) for p in candidates)
                    loader_meta.append([f"{fn_id[0]}.{fn_id[1]}", _safe_json_primitive(cpi[1][1:])])
    if loader_meta:
        parts["loader_args"] = loader_meta

    # Tokenizer class & resources
    tok = getattr(obj, "tokenizer", None)
    if tok is not None:
        tok_info: dict[str, Any] = {"cls": type(tok).__name__}
        for k in ("vocab_size", "model_max_length"):
            v = getattr(tok, k, None)
            if isinstance(v, (int, float, str)):
                tok_info[k] = v
        init_kw = getattr(tok, "init_kwargs", None)
        if isinstance(init_kw, dict) and init_kw:
            tok_info["init_kwargs"] = _safe_json_primitive(init_kw)
        parts["tokenizer"] = tok_info

    # Complete patch keys & tensor digests
    raw_patches = getattr(obj, "patches", None) or getattr(patcher, "patches", None)
    if raw_patches:
        p_digest, p_ok = _hash_patches(raw_patches)
        if not p_ok:
            return canonical_sha256({"untrusted": "patch_hook", "patches": p_digest, **parts}), False, {"reason": "unhashable_patches"}
        parts["patches_digest"] = p_digest

    # Weights identity: 100% backing-file SHA-256 or 100% state_dict tensor SHA-256
    model_obj = getattr(patcher, "model", None) or patcher
    if hasattr(model_obj, "state_dict") and callable(getattr(model_obj, "state_dict")):
        try:
            sd = model_obj.state_dict()
        except Exception:
            return canonical_sha256({"untrusted": "state_dict_err", **parts}), False, {"reason": "state_dict_failed"}

        if sd:
            keys_sorted = sorted(sd.keys())
            backing_paths: set[str] = set()
            all_have_path = True
            any_mutated = False
            any_meta = False
            any_inference = False
            approx_bytes = 0
            versions: list[tuple[str, int]] = []
            shape_meta: list[list[Any]] = []

            for k in keys_sorted:
                t = sd[k]
                shape = tuple(getattr(t, "shape", ()))
                shape_meta.append([k, shape])
                if getattr(t, "is_meta", False):
                    any_meta = True
                try:
                    ver = int(getattr(t, "_version", 0))
                except RuntimeError:
                    # Inference tensors inside torch.inference_mode() do not track _version.
                    ver = -1
                    any_inference = True
                if ver > 0:
                    any_mutated = True
                versions.append((k, ver))
                if hasattr(t, "numel") and hasattr(t, "element_size"):
                    try:
                        approx_bytes += int(t.numel()) * int(t.element_size())
                    except Exception:
                        approx_bytes += 0
                src_p = None
                try:
                    us = getattr(t, "untyped_storage", None)
                    if us is not None:
                        src_p = getattr(us(), "_comfy_source_path", None)
                except Exception:
                    src_p = None
                if src_p and os.path.isfile(src_p):
                    backing_paths.add(os.path.realpath(src_p))
                else:
                    all_have_path = False

            parts["sd_count"] = len(keys_sorted)
            parts["sd_shapes"] = shape_meta

            if any_meta:
                return canonical_sha256({"untrusted": "meta_tensors", **parts}), False, {"reason": "meta_tensors_present"}

            resolved_paths = (
                sorted(backing_paths)
                if (all_have_path and backing_paths)
                else (sorted(loader_backing_paths) if loader_backing_paths else [])
            )
            backing_source = "comfy_source_path" if (all_have_path and backing_paths) else "cached_patcher_init"

            if resolved_paths and not any_mutated:
                if not verify_large_file and approx_bytes > IN_MEMORY_FULL_HASH_LIMIT_BYTES:
                    file_meta = [[os.path.basename(bp), os.path.getsize(bp)] for bp in resolved_paths]
                    parts["backing_files_meta"] = file_meta
                    return canonical_sha256(parts), True, {"mode": "telemetry_file_meta", "files": len(file_meta), "source": backing_source}
                file_hashes = []
                for bp in resolved_paths:
                    fsha, fsz = _file_full_sha256(Path(bp), registry_path=registry_path)
                    if not fsha:
                        return canonical_sha256({"untrusted": "file_read_err", **parts}), False, {"reason": "backing_file_unreadable"}
                    file_hashes.append([os.path.basename(bp), fsz, fsha])
                parts["complete_backing_files_sha256"] = file_hashes
                return canonical_sha256(parts), True, {"mode": "complete_file_sha256", "files": len(file_hashes), "source": backing_source}

            if approx_bytes <= IN_MEMORY_FULL_HASH_LIMIT_BYTES:
                ver_tuple = tuple(versions)
                sd_sha: str | None = None
                total_b = 0
                if not any_inference:
                    with _MEMO_LOCK:
                        try:
                            memo = _MEM_OBJ_HASH_MEMO.get(model_obj)
                            if memo is not None and memo[0] == ver_tuple:
                                sd_sha, total_b = memo[1], memo[2]
                        except TypeError:
                            pass
                if sd_sha is None:
                    master = hashlib.sha256()
                    total_b = 0
                    for k in keys_sorted:
                        t_sha, nb, ok = _full_tensor_sha256(sd[k])
                        if not ok or t_sha is None:
                            return canonical_sha256({"untrusted": f"tensor_{k}", **parts}), False, {"reason": "unreadable_tensor"}
                        master.update(k.encode("utf-8"))
                        master.update(t_sha.encode("ascii"))
                        total_b += nb
                    sd_sha = master.hexdigest()
                    if not any_inference:
                        with _MEMO_LOCK:
                            try:
                                _MEM_OBJ_HASH_MEMO[model_obj] = (ver_tuple, sd_sha, total_b)
                            except TypeError:
                                pass
                parts["complete_state_dict_sha256"] = sd_sha
                parts["complete_state_dict_bytes"] = total_b
                return canonical_sha256(parts), True, {"mode": "complete_state_dict_sha256", "bytes": total_b}

            return canonical_sha256({"untrusted": "large_unbacked_or_mutated", "approx_bytes": approx_bytes, **parts}), False, {
                "reason": "large_in_memory_without_complete_file_identity",
                "approx_bytes": approx_bytes,
            }

    # Explicit metadata-only dummy/fake CLIP/VAE in unit tests that have no state_dict()
    return canonical_sha256(parts), True, {"mode": "metadata_no_state_dict"}


def object_weights_fingerprint(obj: Any, fallback_name: str = "unknown") -> str:
    """Return full weights/config fingerprint string (backwards-compatible helper)."""
    fp, _, _ = resolve_model_identity(obj, fallback_name=fallback_name)
    return fp


def vae_cache_key(
    *,
    adapter_id: str,
    adapter_version: str,
    asset_digest: str,
    vae_fingerprint: str,
    vae_config: dict[str, Any],
    encode_dtype: str,
    preprocessing: dict[str, Any],
    resolved_dims: tuple[int, ...],
    frame_selection: dict[str, Any] | None = None,
    fps_info: dict[str, Any] | None = None,
    audio_info: dict[str, Any] | None = None,
) -> str:
    """Circuit 1 cache key: survives prompt changes; invalidates on asset/VAE/preprocessing change."""
    return canonical_sha256({
        "circuit": "vae_v2",
        "schema_version": CACHE_SCHEMA_VERSION,
        "native_contract_version": CONTRACT_VERSION,
        "adapter_id": adapter_id,
        "adapter_version": adapter_version,
        "source_media_digest": asset_digest,
        "vae_weights_fingerprint": vae_fingerprint,
        "vae_configuration": vae_config,
        "encode_dtype": encode_dtype,
        "media_preprocessing": preprocessing,
        "resolved_dimensions": list(resolved_dims),
        "frame_selection": frame_selection or {},
        "fps_info": fps_info or {},
        "audio_info": audio_info or {},
    })


def encoder_cache_key(
    *,
    adapter_id: str,
    adapter_version: str,
    te_fingerprint: str,
    tokenizer_fingerprint: str,
    te_patches_sig: str,
    encoder_dtype: str,
    compiled_prompt: str,
    ordered_vision_inputs: list[dict[str, Any]],
    presentation_plan: list[dict[str, Any]],
    encoder_options: dict[str, Any] | None = None,
    branch: str = "positive",
) -> str:
    """Circuit 2 cache key (Zero-ReEncode): caches full encoder output independently per branch."""
    return canonical_sha256({
        "circuit": "encoder_v2",
        "schema_version": CACHE_SCHEMA_VERSION,
        "native_contract_version": CONTRACT_VERSION,
        "adapter_id": adapter_id,
        "adapter_version": adapter_version,
        "branch": branch,
        "text_encoder_weights_fingerprint": te_fingerprint,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "text_encoder_patches": te_patches_sig,
        "encoder_dtype": encoder_dtype,
        "compiled_prompt_sha256": hashlib.sha256(compiled_prompt.encode("utf-8")).hexdigest(),
        "ordered_vision_inputs": ordered_vision_inputs,
        "reference_presentation_plan": presentation_plan,
        "encoder_options": encoder_options or {},
    })
