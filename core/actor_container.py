"""Portable atomic .refactor.safetensors actor and scene container reader/writer."""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

CONTAINER_SCHEMA = "refcast.actor/v1"
SCENE_SCHEMA = "refcast.scene/v1"
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_PNG_PIXELS = 4096 * 4096
MAX_ASSET_BYTES = 512 * 1024 * 1024
CAST_SLOT_ROLES = {
    "character",
    "subject",
    "item",
    "outfit",
    "location",
    "style",
    "motion",
    "video",
    "audio",
    "reference",
}


def sanitize_rel_filename(raw: str, suffix: str = ".refactor.safetensors") -> Path:
    """Validate relative filename inside actors/ or scenes/ rejecting traversal or absolute escapes."""
    cleaned = raw.strip().replace("\\", "/").lstrip("/")
    if not cleaned or ".." in cleaned.split("/"):
        raise ValueError(f"Unsafe RefCast filename: {raw!r}")
    rel = Path(cleaned)
    if rel.is_absolute():
        raise ValueError(f"Absolute paths are not allowed: {raw!r}")
    name_str = str(rel)
    if not name_str.endswith(suffix):
        if name_str.endswith(".safetensors"):
            name_str = name_str[: -len(".safetensors")] + suffix
        else:
            name_str = name_str + suffix
    return Path(name_str)


def encode_png_uint8_tensor(image_bhwc: torch.Tensor) -> tuple[torch.Tensor, str, tuple[int, int]]:
    """Encode single BHWC/HWC float [0,1] or uint8 image into lossless compressed PNG byte tensor (uint8)."""
    if image_bhwc.ndim == 4:
        image_bhwc = image_bhwc[0]
    arr = image_bhwc[..., :3].detach().cpu()
    if arr.dtype != torch.uint8:
        arr = (arr.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    np_img = arr.numpy()
    h, w, _ = np_img.shape
    if h * w > MAX_PNG_PIXELS:
        raise ValueError(f"Image pixel count {w}x{h} exceeds MAX_PNG_PIXELS ({MAX_PNG_PIXELS})")
    pil = Image.fromarray(np_img)
    buf = io.BytesIO()
    pil.save(buf, format="PNG", compress_level=6)
    raw_bytes = buf.getvalue()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    tensor = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).clone()
    return tensor, sha, (w, h)


def decode_png_uint8_tensor(png_tensor: torch.Tensor) -> torch.Tensor:
    """Decode compressed PNG byte tensor safely back to float32 [1, H, W, 3] in [0, 1]."""
    raw = bytes(png_tensor.detach().cpu().numpy().tobytes())
    if len(raw) > MAX_ASSET_BYTES:
        raise ValueError("Encoded PNG exceeds MAX_ASSET_BYTES")
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_PNG_PIXELS
    try:
        with Image.open(io.BytesIO(raw)) as pil:
            pil = pil.convert("RGB")
            np_img = np.asarray(pil, dtype=np.float32) / 255.0
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit
    return torch.from_numpy(np_img).unsqueeze(0).contiguous()


@dataclass
class RefCastEntry:
    entry_id: str
    role: str
    kind: str                  # "image" | "video_frames" | "audio"
    tensor_keys: list[str]
    sha256: str
    width: int = 0
    height: int = 0
    fps: int = 24
    sample_rate: int = 32000
    preset_name: str = "default"
    label: str = ""
    provenance: str = "original_source"
    subject_group: str = ""
    timestamps: list[float] | None = None


@dataclass
class RefCastActorPack:
    actor_name: str
    entries: list[RefCastEntry] = field(default_factory=list)
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    default_wardrobe: str = "default"
    provenance: str = "original_source"
    extra: dict[str, Any] = field(default_factory=dict)

    def wardrobe_names(self) -> list[str]:
        names = [e.preset_name for e in self.entries if e.role == "outfit"]
        out: list[str] = []
        for n in ["default"] + names:
            if n and n not in out:
                out.append(n)
        return out

    def asset_digest(self) -> str:
        payload = [[e.entry_id, e.role, e.kind, e.sha256, e.preset_name] for e in self.entries]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_actor_pack(
    *,
    actor_name: str,
    identity_images: torch.Tensor | list[Any] | None = None,
    wardrobes: dict[str, torch.Tensor | list[torch.Tensor]] | None = None,
    voice_audio: dict[str, Any] | list[dict[str, Any]] | None = None,
    voice_preset_label: str = "",
    location_images: torch.Tensor | list[torch.Tensor] | None = None,
    style_images: torch.Tensor | list[torch.Tensor] | None = None,
    item_images: torch.Tensor | list[torch.Tensor] | None = None,
    motion_frames: torch.Tensor | None = None,
    motion_fps: int = 24,
    reference_images: torch.Tensor | list[torch.Tensor] | None = None,
    provenance: str = "original_source",
) -> RefCastActorPack:
    """Assemble an in-memory RefCastActorPack with PNG byte streams, PCM waveforms, and checksums."""
    entries: list[RefCastEntry] = []
    tensors: dict[str, torch.Tensor] = {}

    def _add_image_batch(
        prefix: str,
        role: str,
        batch: torch.Tensor | list[Any] | None,
        preset_name: str = "default",
        label: str = "",
    ) -> None:
        if batch is None:
            return
        chunks: list[tuple[torch.Tensor, str]] = []
        if isinstance(batch, (list, tuple)):
            for item in batch:
                if isinstance(item, tuple) and len(item) == 2:
                    t_item, s_grp = item[0], str(item[1] or "")
                else:
                    t_item, s_grp = item, ""
                if t_item is None:
                    continue
                tb = t_item.unsqueeze(0) if t_item.ndim == 3 else t_item
                for i in range(tb.shape[0]):
                    chunks.append((tb[i : i + 1], s_grp))
        else:
            tb = batch.unsqueeze(0) if batch.ndim == 3 else batch
            for i in range(tb.shape[0]):
                chunks.append((tb[i : i + 1], ""))

        for idx, (frame_t, s_grp) in enumerate(chunks):
            t_bytes, sha, (w, h) = encode_png_uint8_tensor(frame_t)
            key = f"{prefix}_{idx}"
            tensors[key] = t_bytes
            entries.append(RefCastEntry(
                entry_id=f"{prefix}_{idx}",
                role=role,
                kind="image",
                tensor_keys=[key],
                sha256=sha,
                width=w,
                height=h,
                preset_name=preset_name,
                label=label or f"{actor_name}:{role}:{preset_name}:{idx}",
                provenance=provenance,
                subject_group=s_grp,
            ))

    _add_image_batch("id", "character", identity_images, label=f"{actor_name}:identity")
    for w_name, w_imgs in (wardrobes or {}).items():
        clean_w = re.sub(r"[^a-zA-Z0-9_.-]+", "_", w_name).strip("_") or "outfit"
        _add_image_batch(f"outfit_{clean_w}", "outfit", w_imgs, preset_name=w_name, label=f"{actor_name}:outfit:{w_name}")
    _add_image_batch("loc", "location", location_images, label=f"{actor_name}:location")
    _add_image_batch("style", "style", style_images, label=f"{actor_name}:style")
    _add_image_batch("item", "item", item_images, label=f"{actor_name}:item")
    _add_image_batch("ref", "reference", reference_images, label=f"{actor_name}:reference")

    if motion_frames is not None:
        if motion_frames.ndim == 3:
            motion_frames = motion_frames.unsqueeze(0)
        keys, hashes = [], []
        mw, mh = 0, 0
        for idx in range(motion_frames.shape[0]):
            t_bytes, sha, (mw, mh) = encode_png_uint8_tensor(motion_frames[idx : idx + 1])
            k = f"motion_{idx}"
            tensors[k] = t_bytes
            keys.append(k)
            hashes.append(sha)
        combo_sha = hashlib.sha256("|".join(hashes).encode("utf-8")).hexdigest()
        entries.append(RefCastEntry(
            entry_id="motion_0",
            role="motion",
            kind="video_frames",
            tensor_keys=keys,
            sha256=combo_sha,
            width=mw,
            height=mh,
            fps=int(motion_fps),
            label=f"{actor_name}:motion",
            provenance=provenance,
        ))

    if voice_audio is not None:
        aud_list = list(voice_audio) if isinstance(voice_audio, (list, tuple)) else [voice_audio]
        for a_idx, aud_item in enumerate(aud_list):
            if aud_item is None or "waveform" not in aud_item:
                continue
            wf = aud_item["waveform"].detach().cpu().to(torch.float32).contiguous()
            if wf.ndim == 2:
                wf = wf.unsqueeze(0)
            sr = int(aud_item.get("sample_rate", 32000))
            raw = wf.numpy().tobytes()
            sha = hashlib.sha256(raw).hexdigest()
            vkey = f"voice_{a_idx}"
            tensors[vkey] = wf
            entries.append(RefCastEntry(
                entry_id=vkey,
                role="audio",
                kind="audio",
                tensor_keys=[vkey],
                sha256=sha,
                sample_rate=sr,
                label=str(aud_item.get("label") or voice_preset_label or f"{actor_name}:voice:{a_idx}"),
                provenance=provenance,
                subject_group=str(aud_item.get("subject_group") or ""),
            ))

    if not entries:
        raise ValueError("RefCastActorBuilder received zero media assets.")

    return RefCastActorPack(
        actor_name=actor_name,
        entries=entries,
        tensors=tensors,
        default_wardrobe=next(iter(wardrobes.keys()), "default") if wardrobes else "default",
        provenance=provenance,
    )


def save_actor_pack(pack: RefCastActorPack, dest_path: Path, overwrite: bool = False) -> Path:
    """Save RefCastActorPack atomically to .refactor.safetensors with overwrite protection."""
    dest_path = Path(dest_path)
    if dest_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing actor file (overwrite=False): {dest_path}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": CONTAINER_SCHEMA,
        "actor_name": pack.actor_name,
        "default_wardrobe": pack.default_wardrobe,
        "provenance": pack.provenance,
        "entries": [
            {
                "entry_id": e.entry_id,
                "role": e.role,
                "kind": e.kind,
                "tensor_keys": e.tensor_keys,
                "sha256": e.sha256,
                "width": e.width,
                "height": e.height,
                "fps": e.fps,
                "sample_rate": e.sample_rate,
                "preset_name": e.preset_name,
                "label": e.label,
                "provenance": e.provenance,
                **({"subject_group": e.subject_group} if e.subject_group else {}),
                **({"timestamps": e.timestamps} if e.timestamps is not None else {}),
            }
            for e in pack.entries
        ],
        "extra": pack.extra,
    }
    manifest_json = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
    if len(manifest_json.encode("utf-8")) > MAX_MANIFEST_BYTES:
        raise ValueError("Actor manifest exceeds MAX_MANIFEST_BYTES")
    metadata = {"refcast_manifest": manifest_json, "refcast_schema": CONTAINER_SCHEMA}
    from .conditioning_codec import _atomic_replace_with_retry, _unique_tmp_path

    tmp = _unique_tmp_path(dest_path)
    try:
        safetensors_save_file(pack.tensors, str(tmp), metadata=metadata)
        _atomic_replace_with_retry(tmp, dest_path)
    finally:
        tmp.unlink(missing_ok=True)
    return dest_path


def load_actor_pack(path: Path, verify_checksums: bool = True) -> RefCastActorPack:
    """Load RefCastActorPack and verify entry SHA-256 checksums cleanly."""
    path = Path(path)
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    if meta.get("refcast_schema") != CONTAINER_SCHEMA:
        raise ValueError(f"Not a valid {CONTAINER_SCHEMA} file: {path}")
    raw_manifest = meta.get("refcast_manifest", "")
    if len(raw_manifest.encode("utf-8")) > MAX_MANIFEST_BYTES:
        raise ValueError("Manifest size exceeds limit")
    manifest = json.loads(raw_manifest)
    tensors = safetensors_load_file(str(path), device="cpu")
    entries: list[RefCastEntry] = []
    for item in manifest["entries"]:
        role = item["role"]
        if role not in CAST_SLOT_ROLES:
            raise ValueError(f"Unsupported role in manifest: {role}")
        entry = RefCastEntry(**item)
        if verify_checksums:
            if entry.kind == "image":
                raw = bytes(tensors[entry.tensor_keys[0]].numpy().tobytes())
                if hashlib.sha256(raw).hexdigest() != entry.sha256:
                    raise ValueError(f"Checksum mismatch on entry {entry.entry_id}")
            elif entry.kind == "video_frames":
                hashes = [hashlib.sha256(bytes(tensors[k].numpy().tobytes())).hexdigest() for k in entry.tensor_keys]
                if hashlib.sha256("|".join(hashes).encode("utf-8")).hexdigest() != entry.sha256:
                    raise ValueError(f"Checksum mismatch on video entry {entry.entry_id}")
            elif entry.kind == "audio":
                raw = tensors[entry.tensor_keys[0]].numpy().tobytes()
                if hashlib.sha256(raw).hexdigest() != entry.sha256:
                    raise ValueError(f"Checksum mismatch on audio entry {entry.entry_id}")
        entries.append(entry)
    return RefCastActorPack(
        actor_name=manifest["actor_name"],
        entries=entries,
        tensors=tensors,
        default_wardrobe=manifest.get("default_wardrobe", "default"),
        provenance=manifest.get("provenance", "original_source"),
        extra=manifest.get("extra", {}),
    )
