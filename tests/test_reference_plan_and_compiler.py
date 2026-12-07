"""Tests for ReferencePlan ordinals, keyframe isolation, bundle merging, PromptCompiler, Auto Outfit & Voice Lock."""

from __future__ import annotations

import pytest
import torch

from comfyui_refcast.core.prompt_compiler import compile_h3_prompt, is_structured_h3_prompt
from comfyui_refcast.core.reference_plan import build_reference_plan, merge_reference_groups


def _img(seed=0.1):
    return torch.full((1, 64, 64, 3), seed, dtype=torch.float32)


def _vid():
    return torch.zeros((22, 64, 64, 3), dtype=torch.float32)


def _aud():
    return {"waveform": torch.ones((1, 1, 16000)), "sample_rate": 32000}


def test_reference_plan_modality_order_and_keyframe_isolation():
    bundle = {
        "entries": [
            {"asset_id": "kf1", "role": "first_frame", "kind": "image", "image": _img(0.2)},
            {"asset_id": "char1", "role": "character", "kind": "image", "image": _img(0.3)},
            {"asset_id": "out1", "role": "outfit", "kind": "image", "image": _img(0.4)},
            {"asset_id": "mot1", "role": "motion", "kind": "video", "frames": _vid(), "audio": _aud()},
            {"asset_id": "voc1", "role": "voice", "kind": "audio", "audio": _aud()},
            {"asset_id": "kf2", "role": "last_frame", "kind": "image", "image": _img(0.5)},
        ]
    }
    plan = build_reference_plan(bundle)
    # Semantic images get Picture 1 and 2; keyframes MUST get ordinal=None!
    pics = plan.semantic_images
    assert [(p.asset_id, p.ordinal_in_modality) for p in pics] == [("char1", 1), ("out1", 2)]
    kfs = plan.temporal_frames
    assert [(k.asset_id, k.ordinal_in_modality) for k in kfs] == [("kf1", None), ("kf2", None)]
    # Video soundtrack audio gets Audio 1 BEFORE standalone voc1 Audio 2!
    assert [(s.audio_asset_id, s.native_audio_ordinal) for s in plan.speakers] == [
        ("mot1_soundtrack", 1),
        ("voc1", 2),
    ]


def test_merge_reference_groups_collision_safe():
    b1 = {"entries": [{"asset_id": "hero:id_0", "role": "character", "kind": "image", "image": _img()}]}
    b2 = {"entries": [{"asset_id": "hero:id_0", "role": "outfit", "kind": "image", "image": _img(0.5)}]}
    merged = merge_reference_groups([b1, b2])
    assert [e["asset_id"] for e in merged["entries"]] == ["hero:id_0", "hero:id_0__2"]
    assert len(merged["warnings"]) == 1


@pytest.mark.parametrize(
    "prompt,expected_tag",
    [
        ("<Character 1> smiles", "<Picture 1> smiles"),
        ("<Outfit 1> texture", "<Picture 2> texture"),
        ("<Location 1> street", "<Picture 3> street"),
        ("<Item 1> blade", "<Picture 4> blade"),
        ("<Style 1> look", "<Picture 5> look"),
        ("<Subject 2> coat", "<Picture 2> coat"),
        ("<Char 1> in <Loc 1>", "<Picture 1> in <Picture 3>"),
    ],
)
def test_prompt_compiler_resolves_role_aliases(prompt, expected_tag):
    bundle = {
        "entries": [
            {"asset_id": "c1", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "o1", "role": "outfit", "kind": "image", "image": _img()},
            {"asset_id": "l1", "role": "location", "kind": "image", "image": _img()},
            {"asset_id": "i1", "role": "item", "kind": "image", "image": _img()},
            {"asset_id": "s1", "role": "style", "kind": "image", "image": _img()},
        ]
    }
    plan = build_reference_plan(bundle)
    res = compile_h3_prompt(prompt, plan, auto_bind_wardrobe=False, voice_lock=False)
    assert expected_tag in res.compiled_prompt


def test_auto_bind_wardrobe_injects_only_for_unambiguous_single_wearer_single_outfit():
    bundle = {
        "entries": [
            {"asset_id": "c1", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "o1", "role": "outfit", "kind": "image", "image": _img()},
        ]
    }
    plan = build_reference_plan(bundle)
    res = compile_h3_prompt("<Character 1> walks forward.", plan, auto_bind_wardrobe=True)
    assert "<Picture 1> is wearing the exact outfit shown in <Picture 2>." in res.compiled_prompt


def test_auto_bind_wardrobe_skips_when_multiple_characters_or_outfits_ambiguous():
    bundle = {
        "entries": [
            {"asset_id": "c1", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "c2", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "o1", "role": "outfit", "kind": "image", "image": _img()},
        ]
    }
    plan = build_reference_plan(bundle)
    res = compile_h3_prompt("<Character 1> meets <Character 2>.", plan, auto_bind_wardrobe=True)
    assert "exact outfit shown in" not in res.compiled_prompt
    assert any("Auto Outfit skipped due to ambiguity" in w for w in res.warnings)


def test_multi_angle_actor_keeps_single_subject_and_preserves_character_2():
    bundle = {
        "entries": [
            {"asset_id": "Cleo:id_0", "actor_group": "Cleo", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "Cleo:id_1", "actor_group": "Cleo", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "Kevin:id_0", "actor_group": "Kevin", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "o1", "role": "outfit", "kind": "image", "image": _img()},
        ]
    }
    plan = build_reference_plan(bundle)
    res = compile_h3_prompt("<Character 1> talks to <Character 2>.", plan, auto_bind_wardrobe=False)
    assert "<Picture 1> talks to <Picture 3>." in res.compiled_prompt

    single_multi_angle = build_reference_plan({
        "entries": [
            {"asset_id": "Cleo:id_0", "actor_group": "Cleo", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "Cleo:id_1", "actor_group": "Cleo", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "o1", "role": "outfit", "kind": "image", "image": _img()},
        ]
    })
    res_auto = compile_h3_prompt("<Character 1> smiles.", single_multi_angle, auto_bind_wardrobe=True)
    assert "<Picture 1> is wearing the exact outfit shown in <Picture 3>." in res_auto.compiled_prompt


def test_structured_h3_prompt_requires_allow_structured_passthrough_flag():
    raw = '{"subject_definitions": [{"name": "<Picture 1>"}], "description": "test"}'
    assert is_structured_h3_prompt(raw) is True
    bundle = {"entries": [{"asset_id": "c1", "role": "character", "kind": "image", "image": _img()}, {"asset_id": "o1", "role": "outfit", "kind": "image", "image": _img()}]}
    plan = build_reference_plan(bundle)

    # When flag is False, camera_movement/structured text MUST NOT silently disable compiler
    res_off = compile_h3_prompt("camera_movement: <Character 1> pan", plan, auto_bind_wardrobe=False, allow_structured_passthrough=False, voice_lock=True)
    assert res_off.raw_prompt_used is False
    assert "<Picture 1>" in res_off.compiled_prompt
    assert any("allow_structured_passthrough is False" in w for w in res_off.warnings)

    # When flag is True and structured, passes through verbatim with zero mutation
    res_on = compile_h3_prompt(raw, plan, allow_structured_passthrough=True)
    assert res_on.raw_prompt_used is True
    assert res_on.compiled_prompt == raw


def test_voice_timbre_lock_dialogue_tags_and_transcript_guard():
    bundle = {
        "entries": [
            {"asset_id": "c1", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "v1", "role": "voice", "kind": "audio", "audio": _aud()},
        ]
    }
    plan = build_reference_plan(bundle)
    res = compile_h3_prompt(
        '<Character 1> says (S1) "Hello everyone watching tonight."',
        plan,
        voice_lock=True,
        ref_spoken_transcripts=("Hello everyone watching tonight.",),
    )
    assert "(S1) <d>Hello everyone watching tonight.</d>" in res.compiled_prompt
    assert "<Audio 1>" in res.compiled_prompt
    assert any("matches" in w.lower() or "matching reference-audio" in w.lower() for w in res.warnings)


def test_unresolved_tag_warns_clearly():
    plan = build_reference_plan(None)
    res = compile_h3_prompt("<Character 9> enters", plan)
    assert "<Character 9>" in res.compiled_prompt
    assert any("Unresolved RefCast tags" in w for w in res.warnings)


def test_h3_ceiling_warnings():
    entries = [{"asset_id": f"i{i}", "role": "character", "kind": "image", "image": _img()} for i in range(10)]
    plan = build_reference_plan({"entries": entries})
    assert any("exceeds MiniMax H3 ceiling of 9" in w for w in plan.warnings)


def test_v131_leapfrog_embedded_actor_aliases_and_reserved_h3_control_tags():
    b_cleo = {
        "entries": [
            {
                "asset_id": "Cleo_Hawaii:id_0",
                "actor_group": "Cleo_Hawaii",
                "actor_alias": "Cleo_Hawaii",
                "role": "character",
                "kind": "image",
                "image": _img(),
            }
        ]
    }
    b_kevin = {
        "entries": [
            {
                "asset_id": "Kevin_Hawaii:id_0",
                "actor_group": "Kevin_Hawaii",
                "actor_alias": "Kevin_Hawaii",
                "role": "character",
                "kind": "image",
                "image": _img(),
            }
        ]
    }
    merged = merge_reference_groups([b_cleo, b_kevin])
    plan = build_reference_plan(merged)
    res = compile_h3_prompt("<Cleo> greets <Kevin> <d>Welcome!</d> <scenetrans> <cutoff>", plan, auto_bind_wardrobe=False)
    assert "<Picture 1> greets <Picture 2>" in res.compiled_prompt
    assert "<d>Welcome!</d>" in res.compiled_prompt
    assert "<scenetrans>" in res.compiled_prompt
    assert "<cutoff>" in res.compiled_prompt
    assert not any("Unresolved" in w for w in res.warnings)


def test_multiview_named_aliases_and_cross_actor_ambiguity():
    # Same actor Cleo (2 identity views) + 1 outfit preset emerald_coat (2 views) -> resolves to first view of each group
    single_multiview = {
        "entries": [
            {"asset_id": "Cleo:id_0", "actor_group": "Cleo", "actor_alias": "Cleo", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "Cleo:id_1", "actor_group": "Cleo", "actor_alias": "Cleo", "role": "character", "kind": "image", "image": _img()},
            {"asset_id": "Cleo:outfit_emerald_0", "actor_group": "Cleo", "preset_name": "emerald_coat", "role": "outfit", "kind": "image", "image": _img()},
            {"asset_id": "Cleo:outfit_emerald_1", "actor_group": "Cleo", "preset_name": "emerald_coat", "role": "outfit", "kind": "image", "image": _img()},
        ]
    }
    plan_mv = build_reference_plan(single_multiview)
    res_mv = compile_h3_prompt("<Cleo> wears <emerald_coat> in fog", plan_mv, auto_bind_wardrobe=False)
    assert "<Picture 1> wears <Picture 3> in fog" == res_mv.compiled_prompt
    assert not any("Unresolved" in w for w in res_mv.warnings)

    # Distinct merged groups sharing short name "Cleo" must stay ambiguous rather than picking one arbitrarily
    b0 = {"entries": [{"asset_id": "Cleo:id_0", "actor_group": "Cleo", "actor_alias": "Cleo", "role": "character", "kind": "image", "image": _img()}]}
    b1 = {"entries": [{"asset_id": "Cleo:id_0", "actor_group": "Cleo", "actor_alias": "Cleo", "role": "character", "kind": "image", "image": _img()}]}
    plan_amb = build_reference_plan(merge_reference_groups([b0, b1]))
    res_amb = compile_h3_prompt("<Cleo> enters", plan_amb, auto_bind_wardrobe=False)
    assert "<Cleo> enters" == res_amb.compiled_prompt
    assert any("ambiguous" in w.lower() or "unresolved" in w.lower() for w in res_amb.warnings)


def test_filter_unused_refs_positive_prompt_pruning_and_safety_guard():
    from comfyui_refcast.nodes.scene_director import RefCastInspector
    import json as _json

    b_cleo = {
        "entries": [
            {"asset_id": "Cleo:id_0", "actor_group": "Cleo", "actor_alias": "Cleo", "role": "character", "kind": "image", "image": _img(0.1)},
            {"asset_id": "Cleo:outfit_0", "actor_group": "Cleo", "preset_name": "emerald_coat", "role": "outfit", "kind": "image", "image": _img(0.2)},
            {"asset_id": "Cleo:voice_0", "role": "voice", "kind": "audio", "audio": _aud()},
        ]
    }
    b_kevin = {
        "entries": [
            {"asset_id": "Kevin:id_0", "actor_group": "Kevin", "actor_alias": "Kevin", "role": "character", "kind": "image", "image": _img(0.3)},
            {"asset_id": "Kevin:outfit_0", "actor_group": "Kevin", "preset_name": "hawaii_shirt", "role": "outfit", "kind": "image", "image": _img(0.4)},
            {"asset_id": "Kevin:voice_0", "role": "voice", "kind": "audio", "audio": _aud()},
        ]
    }
    merged = merge_reference_groups([b_cleo, b_kevin])
    plan = build_reference_plan(merged)

    # Filtering enabled and prompt mentions ONLY Kevin + his (S2) speaker tag -> Cleo/emerald_coat/voice_0 pruned
    res_filt = compile_h3_prompt(
        '<Kevin> waves cheerfully (S2) "Aloha!"',
        plan,
        auto_bind_wardrobe=True,
        voice_lock=True,
        filter_unused_refs=True,
    )
    assert res_filt.diagnostics["filtered_out_count"] == 3
    assert set(res_filt.diagnostics["filtered_out_assets"]) == {"Cleo:id_0", "Cleo:outfit_0", "Cleo:voice_0"}
    assert [x.asset_id for x in res_filt.semantic_images] == ["Kevin:id_0", "Kevin:outfit_0"]
    assert "<Picture 1> is wearing the exact outfit shown in <Picture 2>." in res_filt.compiled_prompt
    assert '<Picture 1> waves cheerfully (S1) <d>Aloha!</d>' in res_filt.compiled_prompt
    assert "speaks with voice timbre of <Audio 1>" in res_filt.compiled_prompt

    # Numbered tag <Character 2> remaps to <Picture 1> when Character 1 is pruned
    res_num = compile_h3_prompt("<Character 2> looks around", plan, auto_bind_wardrobe=False, voice_lock=False, filter_unused_refs=True)
    assert "<Picture 1> looks around" == res_num.compiled_prompt
    assert len(res_num.semantic_images) == 1 and res_num.semantic_images[0].asset_id == "Kevin:id_0"

    # Safety guard: untagged prose keeps full bundle without dropping anything
    res_prose = compile_h3_prompt("A sunny ocean wave rolls in", plan, auto_bind_wardrobe=True, voice_lock=True, filter_unused_refs=True)
    assert res_prose.diagnostics["filtered_out_count"] == 0
    assert len(res_prose.semantic_images) == 4

    # Legacy behavior with filter_unused_refs=False keeps all 4 images and skips ambiguous Auto Outfit
    res_legacy = compile_h3_prompt('<Kevin> waves cheerfully (S2) "Aloha!"', plan, auto_bind_wardrobe=True, voice_lock=True, filter_unused_refs=False)
    assert len(res_legacy.semantic_images) == 4
    assert any("Auto Outfit skipped due to ambiguity" in w for w in res_legacy.warnings)

    # RefCastInspector reflects filtered preview_images and slots
    _, insp_json, previews, _ = RefCastInspector().execute(
        merged, prompt="<Kevin> smiles on the beach", auto_bind_wardrobe=True, voice_lock=True, allow_structured_passthrough=False, filter_unused_refs=True
    )
    insp_data = _json.loads(insp_json)
    assert previews.shape[0] == 2
    assert insp_data["diagnostics"]["filtered_out_count"] == 3



