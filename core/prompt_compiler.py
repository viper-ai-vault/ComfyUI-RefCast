"""Prompt compiler for MiniMax H3 with deterministic aliases, Auto Outfit ambiguity guard, Raw JSON passthrough, and Voice Timbre Lock."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any, Iterable

from .reference_plan import AssetRefItem, ReferencePlan, TEMPORAL_ROLES, WEARING_ROLES, build_reference_plan

RESERVED_H3_CONTROL_TAGS = frozenset({
    "d",
    "/d",
    "scenetrans",
    "cutoff",
    "|cutoff|",
    "|lyrics_start|",
    "|lyrics_end|",
    "|caption_start|",
    "|caption_end|",
})

STRUCTURED_KEYS = ("subject_definitions", "description", "summary", "camera_movement", "scene")

ALIAS_MAP = {
    "character": "character",
    "char": "character",
    "item": "item",
    "prop": "item",
    "outfit": "outfit",
    "clothing": "outfit",
    "clothes": "outfit",
    "location": "location",
    "loc": "location",
    "scene": "location",
    "style": "style",
    "motion": "motion",
    "subject": "subject",
    "video": "video",
    "audio": "audio",
}


def is_structured_h3_prompt(prompt: str) -> bool:
    """Return True if prompt appears to be raw MiniMax H3 JSON or structured key notation."""
    stripped = (prompt or "").strip()
    if not stripped:
        return False
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and any(k in obj for k in STRUCTURED_KEYS):
                return True
        except Exception:
            pass
    lowered = stripped.lower()
    return any(f'"{k}"' in lowered or f"{k}:" in lowered for k in ("subject_definitions", "camera_movement"))


def _resolve_alias_tag(tag_kind: str, tag_num: int, plan: ReferencePlan) -> str | None:
    norm = ALIAS_MAP.get(tag_kind.lower())
    if not norm or tag_num < 1:
        return None
    if norm == "subject":
        matches = [x for x in plan.items if x.subject_id == tag_num]
        if matches and matches[0].ordinal_in_modality is not None:
            if matches[0].kind == "image":
                return f"<Picture {matches[0].ordinal_in_modality}>"
            if matches[0].kind == "video":
                return f"<Video {matches[0].ordinal_in_modality}>"
    elif norm == "video":
        matches = [x for x in plan.ref_videos if x.ordinal_in_modality == tag_num]
        if matches:
            return f"<Video {matches[0].ordinal_in_modality}>"
    elif norm == "audio":
        matches = [x for x in plan.ref_audios if x.ordinal_in_modality == tag_num]
        if matches:
            return f"<Audio {matches[0].ordinal_in_modality}>"
    elif norm == "character":
        # Group multi-angle photos of the same actor by subject_id so <Character 2> stays Actor 2
        char_groups: list[AssetRefItem] = []
        seen_subjs: set[Any] = set()
        for x in plan.items:
            if x.role == "character":
                key = x.subject_id if x.subject_id is not None else x.asset_id
                if key not in seen_subjs:
                    seen_subjs.add(key)
                    char_groups.append(x)
        if tag_num <= len(char_groups):
            target = char_groups[tag_num - 1]
            if target.kind == "image" and target.ordinal_in_modality is not None:
                return f"<Picture {target.ordinal_in_modality}>"
            if target.kind == "video" and target.ordinal_in_modality is not None:
                return f"<Video {target.ordinal_in_modality}>"
    else:
        role_items = [x for x in plan.items if x.role == norm]
        if tag_num <= len(role_items):
            target = role_items[tag_num - 1]
            if target.kind == "image" and target.ordinal_in_modality is not None:
                return f"<Picture {target.ordinal_in_modality}>"
            if target.kind == "video" and target.ordinal_in_modality is not None:
                return f"<Video {target.ordinal_in_modality}>"
    return None


def _build_named_alias_map(plan: ReferencePlan) -> dict[str, str | None]:
    """Map embedded actor_alias / subject names and wardrobe preset names to native <Picture i> / <Video k> tags."""
    groups_by_alias: dict[str, dict[tuple[str, str, str], str]] = {}

    def _reg(key: str, group_key: tuple[str, str, str], native_tag: str) -> None:
        norm = key.strip().lower()
        if not norm or norm in RESERVED_H3_CONTROL_TAGS:
            return
        groups_by_alias.setdefault(norm, {}).setdefault(group_key, native_tag)

    for item in plan.items:
        if item.ordinal_in_modality is None:
            continue
        if item.kind == "image":
            tag = f"<Picture {item.ordinal_in_modality}>"
        elif item.kind == "video":
            tag = f"<Video {item.ordinal_in_modality}>"
        else:
            continue

        actor_grp = str(item.entry.get("actor_group") or "").strip()
        if not actor_grp and item.subject_id is not None:
            actor_grp = f"sid:{item.subject_id}"
        elif not actor_grp:
            actor_grp = str(item.asset_id or "").split(":", 1)[0].strip()

        raw_alias = str(item.entry.get("actor_alias") or "").strip()
        if raw_alias:
            char_gkey = (item.role, actor_grp, "")
            _reg(raw_alias, char_gkey, tag)
            cleaned = re.sub(r"^subj_\d+_", "", raw_alias, flags=re.IGNORECASE)
            _reg(cleaned, char_gkey, tag)
            if "_" in cleaned:
                _reg(cleaned.split("_", 1)[0], char_gkey, tag)
        elif item.role in ("character", "subject"):
            raw_id = str(item.asset_id or "").split(":", 1)[0].strip()
            if raw_id:
                char_gkey = (item.role, actor_grp, "")
                _reg(raw_id, char_gkey, tag)
                if "_" in raw_id:
                    _reg(raw_id.split("_", 1)[0], char_gkey, tag)

        if item.role == "outfit" and item.preset_name and item.preset_name != "default":
            outfit_gkey = (item.role, actor_grp, str(item.preset_name))
            _reg(item.preset_name, outfit_gkey, tag)

    return {k: (next(iter(grp_map.values())) if len(grp_map) == 1 else None) for k, grp_map in groups_by_alias.items()}


def _apply_dialogue_tags(text: str, speakers: tuple, warnings: list[str], ref_spoken_transcripts: Iterable[str]) -> str:
    """Apply explicit (S1)/(S2) <d>...</d> dialogue tagging and guard against reference transcript repetition."""
    # Check if user echoed reference audio spoken text inside prompt
    norm_text = re.sub(r"\s+", " ", text.lower()).strip()
    for t in ref_spoken_transcripts:
        clean_ref = re.sub(r"\s+", " ", str(t).lower()).strip()
        if len(clean_ref) >= 10 and clean_ref in norm_text:
            warnings.append(
                "Prompt contains text matching reference-audio spoken words; MiniMax H3 recommends clean prompt dialogue distinct from ref audio."
            )

    def _repl(match: re.Match) -> str:
        spk = match.group(1).upper()
        spoken = match.group(2).strip()
        if "<d>" in spoken:
            return match.group(0)
        return f"({spk}) <d>{spoken}</d>"

    # Convert `(S1): "hello"` or `(S1) "hello"` or `S1: "hello"` into `(S1) <d>hello</d>`
    out = re.sub(r'\(?(S\d+)\)?\s*:?\s*"([^"]+)"', _repl, text, flags=re.IGNORECASE)
    return out


def _filter_plan_and_remap_text(
    plan: ReferencePlan,
    compiled_text: str,
    auto_bind_wardrobe: bool,
    voice_lock: bool,
    warnings: list[str],
) -> tuple[ReferencePlan, str]:
    """Filter unreferenced assets from plan when positive prompt explicitly cites >=1 semantic reference."""
    pic_ords = {int(m.group(1)) for m in re.finditer(r"<\s*Picture\s+(\d+)\s*>", compiled_text, flags=re.IGNORECASE)}
    vid_ords = {int(m.group(1)) for m in re.finditer(r"<\s*Video\s+(\d+)\s*>", compiled_text, flags=re.IGNORECASE)}
    aud_ords = {int(m.group(1)) for m in re.finditer(r"<\s*Audio\s+(\d+)\s*>", compiled_text, flags=re.IGNORECASE)}
    spk_tags = {m.group(1).upper() for m in re.finditer(r"\b(S\d+)\b", compiled_text, flags=re.IGNORECASE)}

    explicit_items: list[AssetRefItem] = []
    for item in plan.items:
        if item.kind == "image" and item.ordinal_in_modality in pic_ords:
            explicit_items.append(item)
        elif item.kind == "video" and item.ordinal_in_modality in vid_ords:
            explicit_items.append(item)
        elif item.kind == "audio" and item.ordinal_in_modality in aud_ords:
            explicit_items.append(item)

    if spk_tags and plan.speakers:
        spk_audio_ids = {s.audio_asset_id for s in plan.speakers if s.speaker_id.upper() in spk_tags}
        for item in plan.items:
            if item.asset_id in spk_audio_ids or (
                item.kind == "video" and f"{item.asset_id}_soundtrack" in spk_audio_ids
            ):
                if item not in explicit_items:
                    explicit_items.append(item)

    # Safety guard: if no semantic reference was named at all in prose prompt, keep full bundle.
    if not explicit_items:
        diag = dict(plan.diagnostics)
        diag.update({"filter_unused_refs": True, "filtered_out_count": 0, "filtered_out_assets": []})
        return replace(plan, diagnostics=diag), compiled_text

    kept_ids: set[str] = {x.asset_id for x in explicit_items}
    kept_subject_ids: set[int] = {x.subject_id for x in explicit_items if x.subject_id is not None}
    kept_actor_groups: set[str] = {
        str(x.entry.get("actor_group") or "").strip()
        for x in explicit_items
        if str(x.entry.get("actor_group") or "").strip()
    }
    kept_outfit_groups: set[tuple[str, str]] = {
        (str(x.entry.get("actor_group") or "").strip(), str(x.preset_name or ""))
        for x in explicit_items
        if x.role == "outfit"
    }
    has_explicit_outfit = any(x.role == "outfit" for x in explicit_items)

    # Expand to multi-view angles of kept actors/outfits, keyframes, plus bound wardrobes/voices.
    for item in plan.items:
        if item.role in TEMPORAL_ROLES:
            kept_ids.add(item.asset_id)
            continue
        item_grp = str(item.entry.get("actor_group") or "").strip()
        if item.role in WEARING_ROLES and item.subject_id is not None and item.subject_id in kept_subject_ids:
            kept_ids.add(item.asset_id)
        if item.role == "outfit" and (item_grp, str(item.preset_name or "")) in kept_outfit_groups:
            kept_ids.add(item.asset_id)
        if auto_bind_wardrobe and not has_explicit_outfit and item.role == "outfit":
            if (item_grp and item_grp in kept_actor_groups) or (
                not item_grp and len(kept_subject_ids) == 1 and len(kept_actor_groups) <= 1
            ):
                kept_ids.add(item.asset_id)
        if voice_lock and item.kind == "audio" and item.subject_id is not None and item.subject_id in kept_subject_ids:
            kept_ids.add(item.asset_id)

    dropped_assets = [x.asset_id for x in plan.items if x.asset_id not in kept_ids]
    if not dropped_assets:
        diag = dict(plan.diagnostics)
        diag.update({"filter_unused_refs": True, "filtered_out_count": 0, "filtered_out_assets": []})
        return replace(plan, diagnostics=diag), compiled_text

    kept_entries: list[dict[str, Any]] = []
    for item in plan.items:
        if item.asset_id in kept_ids:
            e_copy = dict(item.entry)
            if item.kind == "audio":
                e_copy.pop("speaker_id", None)
            kept_entries.append(e_copy)

    filtered_plan = build_reference_plan({"entries": kept_entries, "warnings": []})
    for w in filtered_plan.warnings:
        if w not in warnings:
            warnings.append(w)

    old_pics = {x.asset_id: x.ordinal_in_modality for x in plan.items if x.kind == "image" and x.ordinal_in_modality}
    new_pics = {x.asset_id: x.ordinal_in_modality for x in filtered_plan.items if x.kind == "image" and x.ordinal_in_modality}
    pic_remap = {old_pics[aid]: new_pics[aid] for aid in new_pics if aid in old_pics}

    old_vids = {x.asset_id: x.ordinal_in_modality for x in plan.items if x.kind == "video" and x.ordinal_in_modality}
    new_vids = {x.asset_id: x.ordinal_in_modality for x in filtered_plan.items if x.kind == "video" and x.ordinal_in_modality}
    vid_remap = {old_vids[aid]: new_vids[aid] for aid in new_vids if aid in old_vids}

    old_auds = {x.asset_id: x.ordinal_in_modality for x in plan.items if x.kind == "audio" and x.ordinal_in_modality}
    new_auds = {x.asset_id: x.ordinal_in_modality for x in filtered_plan.items if x.kind == "audio" and x.ordinal_in_modality}
    aud_remap = {old_auds[aid]: new_auds[aid] for aid in new_auds if aid in old_auds}

    old_spks = {s.audio_asset_id: s.speaker_id for s in plan.speakers}
    new_spks = {s.audio_asset_id: s.speaker_id for s in filtered_plan.speakers}
    spk_remap = {old_spks[aid].upper(): new_spks[aid] for aid in new_spks if aid in old_spks}

    def _remap_tag(m: re.Match) -> str:
        kind = m.group(1).lower()
        num = int(m.group(2))
        if kind == "picture" and num in pic_remap:
            return f"<Picture {pic_remap[num]}>"
        if kind == "video" and num in vid_remap:
            return f"<Video {vid_remap[num]}>"
        if kind == "audio" and num in aud_remap:
            return f"<Audio {aud_remap[num]}>"
        return m.group(0)

    remapped = re.sub(r"<\s*(Picture|Video|Audio)\s+(\d+)\s*>", _remap_tag, compiled_text, flags=re.IGNORECASE)
    if spk_remap:
        remapped = re.sub(
            r"\b(S\d+)\b",
            lambda m: spk_remap.get(m.group(1).upper(), m.group(0)),
            remapped,
            flags=re.IGNORECASE,
        )

    diag = dict(filtered_plan.diagnostics)
    diag.update({
        "filter_unused_refs": True,
        "filtered_out_count": len(dropped_assets),
        "filtered_out_assets": dropped_assets,
    })
    return replace(filtered_plan, diagnostics=diag), remapped


def compile_h3_prompt(
    prompt: str,
    plan: ReferencePlan,
    generation_mode: str = "video",
    auto_bind_wardrobe: bool = True,
    allow_structured_passthrough: bool = False,
    voice_lock: bool = True,
    ref_spoken_transcripts: Iterable[str] = (),
    filter_unused_refs: bool = False,
) -> ReferencePlan:
    """Compile user prompt into deterministic native H3 prompt and attach warnings into ReferencePlan."""
    warnings = list(plan.warnings)
    text = prompt or ""

    structured = is_structured_h3_prompt(text)
    if allow_structured_passthrough and structured:
        return replace(plan, compiled_prompt=text, raw_prompt_used=True, warnings=tuple(warnings))
    if not allow_structured_passthrough and structured:
        warnings.append(
            "Structured H3 prompt markers detected while allow_structured_passthrough is False; compiling tags normally."
        )

    # Resolve tags like <Character 1>, <Outfit 1>, <Location 1>, <Audio 1>, <Video 1>, <Subject 1>
    unresolved: list[str] = []

    def _tag_sub(match: re.Match) -> str:
        kind = match.group(1)
        num = int(match.group(2))
        resolved = _resolve_alias_tag(kind, num, plan)
        if resolved is None:
            unresolved.append(match.group(0))
            return match.group(0)
        return resolved

    compiled = re.sub(r"<\s*([A-Za-z]+)\s+(\d+)\s*>", _tag_sub, text)
    if unresolved:
        warnings.append(f"Unresolved RefCast tags left literal: {', '.join(sorted(set(unresolved)))}")

    # Resolve embedded named actor/wardrobe aliases (e.g. <Cleo>, <Alice>, <emerald_coat>) while
    # preserving official MiniMax H3 control tags (<d>, </d>, <scenetrans>, <cutoff>) untouched.
    alias_lookup = _build_named_alias_map(plan)
    ambiguous_aliases: list[str] = []

    def _named_sub(match: re.Match) -> str:
        raw_token = match.group(1).strip()
        low = raw_token.lower()
        if low in RESERVED_H3_CONTROL_TAGS:
            return match.group(0)
        if low in alias_lookup:
            resolved = alias_lookup[low]
            if resolved is None:
                ambiguous_aliases.append(match.group(0))
                return match.group(0)
            return resolved
        return match.group(0)

    compiled = re.sub(r"<\s*(/?[A-Za-z0-9_.-]+)\s*>", _named_sub, compiled)
    if ambiguous_aliases:
        warnings.append(f"Ambiguous named RefCast aliases left literal: {', '.join(sorted(set(ambiguous_aliases)))}")

    active_plan = plan
    if filter_unused_refs:
        active_plan, compiled = _filter_plan_and_remap_text(
            plan=plan,
            compiled_text=compiled,
            auto_bind_wardrobe=auto_bind_wardrobe,
            voice_lock=voice_lock,
            warnings=warnings,
        )

    # Auto Wardrobe with multi-angle actor deduplication & ambiguity guard:
    # Only inject auto wearer clothing clause when EXACTLY 1 distinct wearing actor AND EXACTLY 1 outfit exist.
    wearer_items = [x for x in active_plan.semantic_images if x.role in WEARING_ROLES]
    distinct_wearers = []
    seen_w_keys: set[Any] = set()
    for w_item in wearer_items:
        w_key = w_item.subject_id if w_item.subject_id is not None else w_item.asset_id
        if w_key not in seen_w_keys:
            seen_w_keys.add(w_key)
            distinct_wearers.append(w_item)
    outfits = [x for x in active_plan.semantic_images if x.role == "outfit"]
    if auto_bind_wardrobe and outfits:
        outfit_tag = f"<Picture {outfits[0].ordinal_in_modality}>"
        if len(distinct_wearers) == 1 and len(outfits) == 1:
            if outfit_tag not in compiled:
                wearer_tag = f"<Picture {distinct_wearers[0].ordinal_in_modality}>"
                compiled = f"{wearer_tag} is wearing the exact outfit shown in {outfit_tag}. {compiled.lstrip()}".strip()
        elif len(distinct_wearers) > 1 or len(outfits) > 1:
            warnings.append(
                f"Auto Outfit skipped due to ambiguity ({len(distinct_wearers)} wearers, {len(outfits)} outfits); reference <Character n> and <Outfit m> explicitly."
            )

    # Voice Timbre Lock: attach structured speaker bindings and <d>...</d> tags if voice audio exists
    if voice_lock and active_plan.speakers:
        compiled = _apply_dialogue_tags(compiled, active_plan.speakers, warnings, ref_spoken_transcripts)
        voice_defs = []
        for spk in active_plan.speakers:
            if spk.subject_id is not None:
                subj_item = next((x for x in active_plan.items if x.subject_id == spk.subject_id and x.ordinal_in_modality), None)
                pic_ref = f"<Picture {subj_item.ordinal_in_modality}>" if subj_item and subj_item.kind == "image" else f"Subject {spk.subject_id}"
                voice_defs.append(f"({spk.speaker_id}) {pic_ref} speaks with voice timbre of <Audio {spk.native_audio_ordinal}>")
            else:
                voice_defs.append(f"({spk.speaker_id}) speaks with voice timbre of <Audio {spk.native_audio_ordinal}>")
        if voice_defs and "<Audio" not in compiled:
            compiled = f"{compiled.rstrip()} [{'; '.join(voice_defs)}]".strip()

    if generation_mode == "image" and active_plan.ref_videos:
        warnings.append("Image generation mode active while reference videos are attached; MiniMax H3 image mode ignores motion video latents.")

    return replace(
        active_plan,
        compiled_prompt=compiled,
        raw_prompt_used=False,
        warnings=tuple(warnings),
    )
