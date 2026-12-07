"""Clean-room importer classifying and migrating external .safetensors packs with honest fidelity tags."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file

from .actor_container import (
    CONTAINER_SCHEMA,
    RefCastActorPack,
    build_actor_pack,
    load_actor_pack,
)

STATUS_EXACT = "EXACT_SOURCE"
STATUS_PNG8 = "PNG8_QUANTIZED"
STATUS_RECONSTRUCTED = "RECONSTRUCTED"
STATUS_PARTIAL = "PARTIAL"
STATUS_UNSUPPORTED = "UNSUPPORTED"


@dataclass
class LegacyImportResult:
    status: str
    pack: RefCastActorPack | None
    report: str


def _normalize_decoded_waveform(wf: torch.Tensor) -> torch.Tensor:
    if wf.ndim == 2:
        wf = wf.unsqueeze(0)
    if wf.ndim == 3 and wf.shape[-1] in (1, 2) and wf.shape[1] > 16:
        wf = wf.movedim(-1, 1)
    return wf.detach().cpu().float().contiguous()


def _parse_json_meta(meta: dict[str, str], key: str) -> dict[str, Any] | None:
    raw = meta.get(key)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def import_legacy_safetensors(path: Path, actor_name: str | None = None, vae: Any = None, audio_vae: Any = None) -> LegacyImportResult:
    """Import .refactor or external reference .safetensors files without mutating originals."""
    path = Path(path)
    if not path.is_file():
        return LegacyImportResult(STATUS_UNSUPPORTED, None, f"File not found: {path}")

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}

    if meta.get("refcast_schema") == CONTAINER_SCHEMA:
        pack = load_actor_pack(path)
        return LegacyImportResult(STATUS_EXACT, pack, f"{STATUS_EXACT}: native RefCast actor loaded losslessly.")

    tensors = safetensors_load_file(str(path), device="cpu")
    name = actor_name or path.stem

    # Dedicated clean parser for external RefPack (.safetensors) bundles (`bexplains_refpack` / `bexplains_references`)
    refpack_meta = _parse_json_meta(meta, "bexplains_refpack") or _parse_json_meta(meta, "bexplains_references")
    if isinstance(refpack_meta, dict):
        role_entries: list[tuple[str, str, str, dict[str, Any]]] = []
        top_name = str(refpack_meta.get("name") or name)
        for re_item in (refpack_meta.get("entries") or []):
            role_entries.append(("character", top_name, "", re_item))
        ref_groups = list(refpack_meta.get("groups") or []) + list((refpack_meta.get("references") or {}).get("groups") or [])
        for g_idx, g in enumerate(ref_groups):
            g_role = str(g.get("role") or "character").lower()
            g_name = str(g.get("name") or g_role)
            g_subj_id = g.get("subject_id")
            subj_group = f"subj_{g_subj_id}_{g_name}" if g_subj_id is not None else (g_name if g_role in ("character", "subject") else "")
            for re_item in (g.get("entries") or []):
                role_entries.append((g_role, g_name, subj_group, re_item))

        id_entries: list[tuple[torch.Tensor, str]] = []
        wardrobe_map: dict[str, list[torch.Tensor]] = {}
        location_imgs: list[torch.Tensor] = []
        style_imgs: list[torch.Tensor] = []
        item_imgs: list[torch.Tensor] = []
        vid_frames: list[torch.Tensor] = []
        latents_rp: list[torch.Tensor] = []
        audio_latents_rp: list[tuple[torch.Tensor, str]] = []
        total_images = 0
        any_float_quantized = False

        for g_role, g_name, subj_group, re_item in role_entries:
            ekind = str(re_item.get("kind") or "image").lower()
            vkey = re_item.get("vision_key")
            lkey = re_item.get("latent_key")
            akey = re_item.get("audio_latent_key")
            if vkey and vkey in tensors:
                vt = tensors[vkey]
                if vt.ndim == 3:
                    vt = vt.unsqueeze(0)
                if vt.dtype != torch.uint8:
                    any_float_quantized = True
                else:
                    vt = vt.to(torch.float32) / 255.0
                vt = vt[..., :3]
                if ekind == "video" and vt.shape[0] > 1:
                    vid_frames.append(vt)
                else:
                    total_images += 1
                    if g_role == "outfit":
                        wardrobe_map.setdefault(g_name, []).append(vt[:1])
                    elif g_role == "location":
                        location_imgs.append(vt[:1])
                    elif g_role == "style":
                        style_imgs.append(vt[:1])
                    elif g_role == "item":
                        item_imgs.append(vt[:1])
                    else:
                        id_entries.append((vt, subj_group))
            elif lkey and lkey in tensors:
                latents_rp.append(tensors[lkey])
            if akey and akey in tensors:
                audio_latents_rp.append((tensors[akey], subj_group))

        decoded_audios: list[dict[str, Any]] = []
        if audio_latents_rp and audio_vae is not None:
            sr_val = int(getattr(audio_vae, "audio_sample_rate", 32000))
            for a_idx, (a_lat, a_subj) in enumerate(audio_latents_rp):
                decoded_audios.append({
                    "waveform": _normalize_decoded_waveform(audio_vae.decode(a_lat)),
                    "sample_rate": sr_val,
                    "subject_group": a_subj,
                    "label": f"{top_name}:voice:{a_idx}",
                })

        if total_images > 0 or vid_frames or decoded_audios:
            motion_clip = vid_frames[0] if vid_frames else None
            omitted_videos = max(0, len(vid_frames) - 1)
            mixed_char_res = len({tuple(im[0].shape[1:]) for im in id_entries}) > 1 if len(id_entries) > 1 else False
            has_unrecovered_latents = bool(audio_latents_rp and not decoded_audios) or (len(latents_rp) > 0 and mixed_char_res) or bool(vid_frames)
            if decoded_audios:
                status = STATUS_RECONSTRUCTED if not (omitted_videos or bool(vid_frames)) else STATUS_PARTIAL
            elif has_unrecovered_latents:
                status = STATUS_PARTIAL
            elif any_float_quantized:
                status = STATUS_PNG8
            else:
                status = STATUS_EXACT

            pack = build_actor_pack(
                actor_name=top_name,
                identity_images=id_entries or None,
                wardrobes=wardrobe_map or None,
                voice_audio=decoded_audios or None,
                location_images=location_imgs or None,
                style_images=style_imgs or None,
                item_images=item_imgs or None,
                motion_frames=motion_clip,
                provenance=status,
            )
            notes: list[str] = []
            if omitted_videos:
                notes.append(f"{omitted_videos} additional video clip(s) omitted")
            if audio_latents_rp and not decoded_audios:
                notes.append(f"{len(audio_latents_rp)} encoded audio latent(s) skipped without audio_vae")
            if any_float_quantized:
                notes.append("float images quantized to 8-bit PNG")
            note_suffix = f" [{' ; '.join(notes)}]" if notes else ""
            return LegacyImportResult(
                status,
                pack,
                f"{status}: imported external RefPack '{name}' ({total_images} image(s)"
                + (f", {len(wardrobe_map)} wardrobe(s)" if wardrobe_map else "")
                + (f", {len(location_imgs)} location(s)" if location_imgs else "")
                + (f", {motion_clip.shape[0]} sampled video frame(s)" if motion_clip is not None else "")
                + (f", {len(decoded_audios)} decoded audio clip(s)" if decoded_audios else "")
                + f"){note_suffix}.",
            )
        if audio_latents_rp:
            return LegacyImportResult(
                STATUS_PARTIAL,
                None,
                f"{STATUS_PARTIAL}: RefPack '{name}' contains only encoded audio latent(s); connect audio_vae_for_legacy to decode.",
            )

    # Reject pooled/trained RefMods explicitly rather than silently misclassifying weights
    lower_keys = [k.lower() for k in tensors.keys()]
    if any("lora" in k or "adaln" in k or "weight" in k and tensors[list(tensors.keys())[i]].ndim == 2 and tensors[list(tensors.keys())[i]].shape[0] >= 512 for i, k in enumerate(lower_keys)):
        if "bexplains_refpack" not in meta and "bexplains_references" not in meta:
            return LegacyImportResult(
                STATUS_UNSUPPORTED,
                None,
                f"{STATUS_UNSUPPORTED}: trained/LoRA/RefMod weight tensors cannot be converted cleanly into source media.",
            )

    # Check if raw visual uint8/pixel tensors are already stored (exact source relative to stored pixels)
    pixel_tensors = []
    any_generic_float = False
    latent_tensors = []
    audio_waveform = None
    audio_latent = None
    sr = 32000

    for k, t in tensors.items():
        lk = k.lower()
        if "latent" in lk or (t.ndim == 5 and t.shape[1] in (24, 16, 128)):
            if "audio" in lk and t.ndim == 4:
                audio_latent = t
            else:
                latent_tensors.append(t)
        elif "vision" in lk or "pixel" in lk or "image" in lk:
            if t.ndim in (3, 4) and (t.shape[-1] == 3 or (t.ndim == 4 and t.shape[1] == 3)):
                px = t if t.shape[-1] == 3 else t.movedim(1, -1)
                if px.dtype != torch.uint8:
                    any_generic_float = True
                else:
                    px = px.to(torch.float32) / 255.0
                if px.ndim == 3:
                    px = px.unsqueeze(0)
                pixel_tensors.append(px)
        elif "audio" in lk and ("wave" in lk or "pcm" in lk):
            audio_waveform = t
        elif "audio" in lk and t.ndim == 4:
            audio_latent = t

    if pixel_tensors:
        status = (
            STATUS_PARTIAL
            if (audio_latent is not None and audio_waveform is None)
            else (STATUS_PNG8 if any_generic_float else STATUS_EXACT)
        )
        pack = build_actor_pack(
            actor_name=name,
            identity_images=pixel_tensors,
            voice_audio={"waveform": audio_waveform, "sample_rate": sr} if audio_waveform is not None else None,
            provenance=status,
        )
        return LegacyImportResult(
            status,
            pack,
            f"{status}: imported {len(pixel_tensors)} stored source pixel tensor(s)" + (" (cached latent audio skipped without audio_vae)" if status == STATUS_PARTIAL else "."),
        )

    if latent_tensors:
        if vae is None:
            return LegacyImportResult(
                STATUS_PARTIAL,
                None,
                f"{STATUS_PARTIAL}: file contains only encoded VAE latents ({len(latent_tensors)} tensor(s)); connect matching VAE to reconstruct approximate source pixels.",
            )
        decoded_list = []
        for z in latent_tensors:
            dec = vae.decode(z)
            if dec.ndim == 5:
                if dec.shape[-1] == 3:
                    dec = dec.reshape(-1, dec.shape[-3], dec.shape[-2], 3)
                else:
                    dec = dec.movedim(1, -1).reshape(-1, dec.shape[-2], dec.shape[-1], 3)
            elif dec.ndim == 4 and dec.shape[1] == 3:
                dec = dec.movedim(1, -1)
            decoded_list.append(dec[:1])
        recon_imgs = torch.cat(decoded_list, dim=0)
        recon_audio = None
        if audio_latent is not None and audio_vae is not None:
            recon_audio = {"waveform": _normalize_decoded_waveform(audio_vae.decode(audio_latent)), "sample_rate": getattr(audio_vae, "audio_sample_rate", 32000)}
        pack = build_actor_pack(actor_name=name, identity_images=recon_imgs, voice_audio=recon_audio, provenance=STATUS_RECONSTRUCTED)
        return LegacyImportResult(
            STATUS_RECONSTRUCTED,
            pack,
            f"{STATUS_RECONSTRUCTED}: decoded {recon_imgs.shape[0]} approximate frame(s) from cached latents (not lossless original source media).",
        )

    return LegacyImportResult(STATUS_UNSUPPORTED, None, f"{STATUS_UNSUPPORTED}: no recognizable reference pixels or latents found in {path.name}.")
