"""Immutable canonical ReferencePlan builder and collision-safe bundle merger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .media_preprocess import PreprocessPolicy

ROLE_GROUPS = ("character", "item", "outfit", "location", "style", "motion", "subject", "first_frame", "last_frame", "voice", "soundtrack")
SEMANTIC_ROLES = ("character", "item", "outfit", "location", "style", "motion", "subject")
TEMPORAL_ROLES = ("first_frame", "last_frame")
WEARING_ROLES = ("character", "subject")


@dataclass(frozen=True)
class AssetRefItem:
    """Single resolved asset item inside an immutable ReferencePlan."""

    asset_id: str
    role: str
    kind: str  # "image" | "video" | "audio" | "text"
    entry: dict[str, Any]
    subject_id: int | None
    ordinal_in_modality: int | None  # <Picture i>, <Video k>, <Audio j>; None for keyframes!
    preset_name: str = ""
    source_label: str = ""


@dataclass(frozen=True)
class SpeakerBinding:
    """Canonical speaker-to-audio binding for Voice Timbre Lock."""

    speaker_id: str  # e.g. "S1", "S2"
    subject_id: int | None
    audio_asset_id: str
    native_audio_ordinal: int


@dataclass(frozen=True)
class ReferencePlan:
    """Immutable source-of-truth plan built before encoding, caching, or compilation."""

    items: tuple[AssetRefItem, ...]
    speakers: tuple[SpeakerBinding, ...]
    compiled_prompt: str = ""
    raw_prompt_used: bool = False
    vision_items: tuple[dict[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def semantic_images(self) -> tuple[AssetRefItem, ...]:
        return tuple(x for x in self.items if x.kind == "image" and x.role not in TEMPORAL_ROLES)

    @property
    def temporal_frames(self) -> tuple[AssetRefItem, ...]:
        return tuple(x for x in self.items if x.kind == "image" and x.role in TEMPORAL_ROLES)

    @property
    def ref_videos(self) -> tuple[AssetRefItem, ...]:
        return tuple(x for x in self.items if x.kind == "video")

    @property
    def ref_audios(self) -> tuple[AssetRefItem, ...]:
        return tuple(x for x in self.items if x.kind == "audio")

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "items": [
                {
                    "asset_id": x.asset_id,
                    "role": x.role,
                    "kind": x.kind,
                    "subject_id": x.subject_id,
                    "ordinal_in_modality": x.ordinal_in_modality,
                    "preset_name": x.preset_name,
                    "source_label": x.source_label,
                }
                for x in self.items
            ],
            "speakers": [
                {
                    "speaker_id": s.speaker_id,
                    "subject_id": s.subject_id,
                    "audio_asset_id": s.audio_asset_id,
                    "native_audio_ordinal": s.native_audio_ordinal,
                }
                for s in self.speakers
            ],
            "raw_prompt_used": self.raw_prompt_used,
            "warnings": list(self.warnings),
            "diagnostics": dict(self.diagnostics),
        }


def merge_reference_groups(groups_list: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Deterministically merge multiple REF_BUNDLE dicts with stable first-seen IDs and collision reassignment."""
    merged_entries: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_speakers: set[str] = set()
    warnings: list[str] = []

    for g_idx, g in enumerate(groups_list):
        if not g:
            continue
        entries = list(g.get("entries", []))
        if not entries and "images" in g:
            # Normalize legacy/simple dict shape gracefully
            for idx, img in enumerate(g.get("images", [])):
                entries.append({"asset_id": f"b{g_idx}_img_{idx+1}", "role": g.get("role", "character"), "kind": "image", "image": img})
        group_entries: list[dict[str, Any]] = []
        group_wearer_id: str | None = None
        for e in entries:
            item = dict(e)
            base_id = str(item.get("asset_id") or f"asset_{len(merged_entries) + len(group_entries) + 1}")
            unique_id = base_id
            suffix = 2
            while unique_id in seen_ids:
                unique_id = f"{base_id}__{suffix}"
                suffix += 1
            if unique_id != base_id:
                warnings.append(f"Asset ID collision '{base_id}' reassigned to '{unique_id}' during bundle merge.")
            seen_ids.add(unique_id)
            item["asset_id"] = unique_id
            if str(item.get("actor_group") or "").strip():
                item["actor_group"] = f"b{g_idx}:{item['actor_group']}"
            if group_wearer_id is None and item.get("kind") == "image" and item.get("role", "character") in WEARING_ROLES:
                group_wearer_id = unique_id
            group_entries.append(item)

        for item in group_entries:
            if item.get("kind") == "audio":
                if group_wearer_id and not item.get("linked_wearer_asset_id"):
                    item["linked_wearer_asset_id"] = group_wearer_id
                raw_spk = str(item.get("speaker_id") or f"S{len(seen_speakers) + 1}")
                if raw_spk in seen_speakers:
                    idx_s = len(seen_speakers) + 1
                    while f"S{idx_s}" in seen_speakers:
                        idx_s += 1
                    item["speaker_id"] = f"S{idx_s}"
                seen_speakers.add(str(item.get("speaker_id") or raw_spk))
            merged_entries.append(item)

    return {
        "schema": "refcast_bundle_v1",
        "entries": merged_entries,
        "warnings": warnings,
    }


def _has_audio_payload(entry: dict[str, Any]) -> bool:
    audio = entry.get("audio")
    if not isinstance(audio, dict):
        return False
    wf = audio.get("waveform")
    return wf is not None


def build_reference_plan(bundle: dict[str, Any] | None, policy: PreprocessPolicy | None = None) -> ReferencePlan:
    """Build an immutable ReferencePlan matching MiniMax H3 modality order while isolating keyframes."""
    del policy  # Policy affects tensor sizing & fingerprints; ReferencePlan owns identity/ordinals.
    entries = list((bundle or {}).get("entries", []))
    warnings: list[str] = list((bundle or {}).get("warnings", []))

    img_entries = [e for e in entries if e.get("kind") == "image" and e.get("role") not in TEMPORAL_ROLES]
    temporal_entries = [e for e in entries if e.get("kind") == "image" and e.get("role") in TEMPORAL_ROLES]
    vid_entries = [e for e in entries if e.get("kind") == "video"]
    aud_entries = [e for e in entries if e.get("kind") == "audio"]

    items: list[AssetRefItem] = []
    speakers: list[SpeakerBinding] = []

    pic_ord = 0
    vid_ord = 0
    aud_ord = 0
    subj_ord = 0

    role_counters: dict[str, int] = {}
    actor_group_subjects: dict[str, int] = {}

    def _next_role_num(r: str) -> int:
        role_counters[r] = role_counters.get(r, 0) + 1
        return role_counters[r]

    # 1. Semantic reference images (<Picture 1..N> + grouped <Subject 1..M>)
    for e in img_entries:
        role = str(e.get("role") or "character")
        pic_ord += 1
        actor_group = str(e.get("actor_group") or "").strip()
        if actor_group and role in WEARING_ROLES:
            if actor_group not in actor_group_subjects:
                subj_ord += 1
                actor_group_subjects[actor_group] = subj_ord
            item_subj_id = actor_group_subjects[actor_group]
        else:
            subj_ord += 1
            item_subj_id = subj_ord
        _next_role_num(role)
        items.append(
            AssetRefItem(
                asset_id=str(e.get("asset_id") or f"pic_{pic_ord}"),
                role=role,
                kind="image",
                entry=e,
                subject_id=item_subj_id,
                ordinal_in_modality=pic_ord,
                preset_name=str(e.get("preset_name") or ""),
                source_label=str(e.get("source_label") or ""),
            )
        )

    # 2. Temporal keyframes (first_frame / last_frame) are ISOLATED from <Picture i> and <Subject i> ordinals
    first_seen = False
    last_seen = False
    for e in temporal_entries:
        role = str(e.get("role"))
        if role == "first_frame":
            if first_seen:
                warnings.append("Multiple first_frame entries supplied; keeping latest.")
            first_seen = True
        elif role == "last_frame":
            if last_seen:
                warnings.append("Multiple last_frame entries supplied; keeping latest.")
            last_seen = True
        items.append(
            AssetRefItem(
                asset_id=str(e.get("asset_id") or role),
                role=role,
                kind="image",
                entry=e,
                subject_id=None,
                ordinal_in_modality=None,
                preset_name=str(e.get("preset_name") or ""),
                source_label=str(e.get("source_label") or ""),
            )
        )

    # 3. Reference videos (<Video k>) - if soundtrack audio exists inside video entry, audio ordinal comes BEFORE video ordinal
    for e in vid_entries:
        role = str(e.get("role") or "motion")
        vid_ord += 1
        subj_ord += 1
        _next_role_num(role)
        if _has_audio_payload(e):
            aud_ord += 1
            speakers.append(
                SpeakerBinding(
                    speaker_id=f"S{len(speakers) + 1}",
                    subject_id=subj_ord,
                    audio_asset_id=f"{e.get('asset_id')}_soundtrack",
                    native_audio_ordinal=aud_ord,
                )
            )
        items.append(
            AssetRefItem(
                asset_id=str(e.get("asset_id") or f"vid_{vid_ord}"),
                role=role,
                kind="video",
                entry=e,
                subject_id=subj_ord,
                ordinal_in_modality=vid_ord,
                preset_name=str(e.get("preset_name") or ""),
                source_label=str(e.get("source_label") or ""),
            )
        )

    # 4. Standalone reference audios (<Audio j>) + speaker bindings (S1, S2, ...)
    for e in aud_entries:
        role = str(e.get("role") or "voice")
        aud_ord += 1
        _next_role_num(role)
        aid = str(e.get("asset_id") or f"aud_{aud_ord}")
        linked_subj = e.get("linked_subject_id")
        if linked_subj is None and e.get("linked_wearer_asset_id"):
            target_item = next((x for x in items if x.asset_id == e.get("linked_wearer_asset_id") and x.subject_id is not None), None)
            if target_item is not None:
                linked_subj = target_item.subject_id
        if linked_subj is None:
            # Default bind first standalone voice to first wearing subject if present
            wearers = [x.subject_id for x in items if x.role in WEARING_ROLES and x.subject_id is not None]
            idx = len(speakers)
            if idx < len(wearers):
                linked_subj = wearers[idx]
        spk_id = str(e.get("speaker_id") or f"S{len(speakers) + 1}")
        used_spks = {s.speaker_id for s in speakers}
        if spk_id in used_spks:
            n_idx = len(speakers) + 1
            while f"S{n_idx}" in used_spks:
                n_idx += 1
            spk_id = f"S{n_idx}"
        speakers.append(
            SpeakerBinding(
                speaker_id=spk_id,
                subject_id=linked_subj,
                audio_asset_id=aid,
                native_audio_ordinal=aud_ord,
            )
        )
        items.append(
            AssetRefItem(
                asset_id=aid,
                role=role,
                kind="audio",
                entry=e,
                subject_id=linked_subj,
                ordinal_in_modality=aud_ord,
                preset_name=str(e.get("preset_name") or ""),
                source_label=str(e.get("source_label") or ""),
            )
        )

    if pic_ord > 9:
        warnings.append(f"Total semantic reference images ({pic_ord}) exceeds MiniMax H3 ceiling of 9.")
    if vid_ord > 3:
        warnings.append(f"Total reference videos ({vid_ord}) exceeds MiniMax H3 ceiling of 3.")
    if aud_ord > 3:
        warnings.append(f"Total reference audios ({aud_ord}) exceeds MiniMax H3 ceiling of 3.")

    diagnostics = {
        "semantic_image_count": pic_ord,
        "temporal_keyframe_count": len(temporal_entries),
        "video_count": vid_ord,
        "audio_count": aud_ord,
        "speaker_count": len(speakers),
    }

    return ReferencePlan(
        items=tuple(items),
        speakers=tuple(speakers),
        warnings=tuple(warnings),
        diagnostics=diagnostics,
    )
