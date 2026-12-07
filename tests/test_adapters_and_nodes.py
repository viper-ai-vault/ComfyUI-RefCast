"""Tests for MiniMax H3 & LTX-2.5 adapters, capability guards, LegacyImporter, ping-pong continuity, StageGuard & all 8 nodes."""

from __future__ import annotations

import json
import pytest
import torch
from safetensors.torch import save_file

from comfyui_refcast import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from comfyui_refcast.core.continuity_stitcher import (
    crop_ltx_guide_latents,
    extract_clean_last_frame,
    select_ping_pong_anchors,
)
from comfyui_refcast.core.legacy_importer import (
    STATUS_EXACT,
    STATUS_PARTIAL,
    STATUS_RECONSTRUCTED,
    STATUS_UNSUPPORTED,
    import_legacy_safetensors,
)
from comfyui_refcast.core.native_contracts import (
    align_canvas,
    align_h3_frames,
    align_ltx_frames,
    h3_audio_latent_t,
    h3_video_latent_t,
    seconds_to_frames,
)
from comfyui_refcast.core.vram_stage_guard import guard_stage
from comfyui_refcast.nodes.actor_builder import RefCastActorBuilder
from comfyui_refcast.nodes.actor_loader import RefCastActorLoader, RefCastMergeBundles
from comfyui_refcast.nodes.model_bridge import RefCastFrameStitcher, RefCastModelBridge, RefCastStageGuard
from comfyui_refcast.nodes.scene_director import RefCastDurationHelper, RefCastInspector, RefCastSceneDirector


def test_all_nine_nodes_registered():
    expected = {
        "RefCastActorBuilder",
        "RefCastActorLoader",
        "RefCastMergeBundles",
        "RefCastInspector",
        "RefCastSceneDirector",
        "RefCastDurationHelper",
        "RefCastModelBridge",
        "RefCastStageGuard",
        "RefCastFrameStitcher",
    }
    assert set(NODE_CLASS_MAPPINGS.keys()) == expected
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected


@pytest.mark.parametrize("raw,exp", [(5, 5), (6, 22), (120, 124), (192, 192), (193, 209)])
def test_h3_frame_alignment_17k_plus_5(raw, exp):
    assert align_h3_frames(raw) == exp


@pytest.mark.parametrize("raw,exp", [(1, 9), (9, 9), (10, 17), (120, 121)])
def test_ltx_frame_alignment_8k_plus_1(raw, exp):
    assert align_ltx_frames(raw) == exp


@pytest.mark.parametrize("w,h,ew,eh", [(854, 480, 864, 480), (1344, 768, 1344, 768), (15, 20, 32, 32)])
def test_canvas_multiple_32(w, h, ew, eh):
    assert align_canvas(w, h) == (ew, eh)


def test_duration_helper_node():
    node = RefCastDurationHelper()
    f_h3, sec_h3, vt_h3, at_h3, _ = node.execute(8.0, adapter="minimax_h3", fps=24)
    assert f_h3 == 192 and vt_h3 == h3_video_latent_t(192) and at_h3 == h3_audio_latent_t(192)
    assert sec_h3 == 8.0
    f_ltx, sec_ltx, vt_ltx, _, _ = node.execute(5.0, adapter="ltx25", fps=24)
    assert f_ltx == 121 and vt_ltx == 16 and sec_ltx > 5.0


def test_end_to_end_minimax_h3_dual_circuit_cache_hits_and_wardrobe_swap(tmp_path, sample_img, sample_audio, dummy_factory):
    em_img = torch.rand_like(sample_img)
    outfit2 = torch.rand_like(sample_img)
    loc = torch.rand_like(sample_img)

    builder = RefCastActorBuilder()
    _, path_str, report_json = builder.execute(
        actor_name="Elena",
        save_to_disk=True,
        overwrite=True,
        identity_image=sample_img,
        wardrobe_1_name="emerald",
        wardrobe_1_image=em_img,
        wardrobe_2_name="crimson",
        wardrobe_2_image=outfit2,
        voice_audio=sample_audio,
        location_image=loc,
        storage_root=str(tmp_path),
    )
    assert "Elena.refactor.safetensors" in path_str
    assert json.loads(report_json)["wardrobes"] == ["default", "emerald", "crimson"]

    loader = RefCastActorLoader()
    bundle_em, prev, aud, _ = loader.execute(
        actor_file="Elena.refactor.safetensors",
        wardrobe_preset="emerald",
        storage_root=str(tmp_path),
    )
    assert prev.shape[0] >= 2 and aud["sample_rate"] == 32000

    director = RefCastSceneDirector()
    scene1, comp1, _ = director.execute(
        prompt='<Character 1> speaks (S1) "Ready for camera." in <Location 1>.',
        ref_bundle=bundle_em,
    )
    assert "<Picture 1>" in comp1 and "<Audio 1>" in comp1

    model = dummy_factory["model"]("minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    clip = dummy_factory["clip"]()
    vae = dummy_factory["vae"]()
    avae = dummy_factory["audio_vae"]()
    bridge = RefCastModelBridge()

    # Shot 1: Cold
    pos1, neg1, lat1, _, st1_json, out_m1 = bridge.execute(
        model=model, clip=clip, vae=vae, audio_vae=avae,
        adapter="minimax_h3", refcast_scene=scene1, storage_root=str(tmp_path),
    )
    assert out_m1 is model
    st1 = json.loads(st1_json)
    assert st1["qwen_forward_calls"] == 2
    assert st1["vae_encode_calls"] == 4  # id + emerald + loc + audio
    assert st1["frame_grid_valid"] is True
    assert st1["voice_conditioning_active"] is True
    assert len(lat1["samples"].tensors) == 2

    # Shot 2: Warm identical shot -> ZERO Qwen & ZERO VAE encodes!
    pos2, neg2, _, _, st2_json, _ = bridge.execute(
        model=model, clip=clip, vae=vae, audio_vae=avae,
        adapter="minimax_h3", refcast_scene=scene1, storage_root=str(tmp_path),
    )
    st2 = json.loads(st2_json)
    assert st2["qwen_forward_calls"] == 0
    assert st2["vae_encode_calls"] == 0
    assert st2["positive_cache_state"] == "WARM_HIT"
    assert st2["negative_cache_state"] == "WARM_HIT"
    assert st2["vae_cache_state"] == "WARM_HIT"
    assert torch.equal(pos1[0][0], pos2[0][0])
    assert torch.equal(neg1[0][0], neg2[0][0])

    # Shot 3: Prompt edit ONLY -> Circuit 1 VAE hits (0 VAE calls), Circuit 2 re-encodes pos (1 Qwen call) & hits neg!
    scene_p2, _, _ = director.execute(prompt="<Character 1> turns dramatically in <Location 1>.", ref_bundle=bundle_em)
    _, _, _, _, st3_json, _ = bridge.execute(
        model=model, clip=clip, vae=vae, audio_vae=avae,
        adapter="minimax_h3", refcast_scene=scene_p2, storage_root=str(tmp_path),
    )
    st3 = json.loads(st3_json)
    assert st3["vae_encode_calls"] == 0
    assert st3["vae_cache_state"] == "WARM_HIT"
    assert st3["negative_cache_state"] == "WARM_HIT"
    assert st3["qwen_forward_calls"] == 1

    # Shot 4: Wardrobe swap -> Circuit 1 re-encodes ONLY the new outfit (1 VAE call) while identity/loc/audio stay cached!
    bundle_cr, _, _, _ = loader.execute(actor_file="Elena.refactor.safetensors", wardrobe_preset="crimson", storage_root=str(tmp_path))
    scene_cr, _, _ = director.execute(prompt="<Character 1> in <Location 1>.", ref_bundle=bundle_cr)
    _, _, _, _, st4_json, _ = bridge.execute(
        model=model, clip=clip, vae=vae, audio_vae=avae,
        adapter="minimax_h3", refcast_scene=scene_cr, storage_root=str(tmp_path),
    )
    st4 = json.loads(st4_json)
    assert st4["vae_encode_calls"] == 1


def test_h3_image_only_checkpoint_rejects_video_mode(tmp_path, sample_img, dummy_factory):
    director = RefCastSceneDirector()
    scene, _, _ = director.execute(prompt="test", first_frame=sample_img)
    bridge = RefCastModelBridge()
    with pytest.raises(ValueError, match="image-only"):
        bridge.execute(
            model=dummy_factory["model"]("minimax_h3_image_only.safetensors"),
            clip=dummy_factory["clip"](), vae=dummy_factory["vae"](),
            adapter="minimax_h3", generation_mode="video", refcast_scene=scene, storage_root=str(tmp_path),
        )


def test_h3_auto_mode_switches_image_model_to_image_latent(tmp_path, sample_img, dummy_factory):
    director = RefCastSceneDirector()
    scene, _, _ = director.execute(prompt="portrait", first_frame=sample_img)
    bridge = RefCastModelBridge()
    _, _, lat, _, st_json, _ = bridge.execute(
        model=dummy_factory["model"]("minimax_h3_image_v1.safetensors"),
        clip=dummy_factory["clip"](), vae=dummy_factory["vae"](),
        adapter="minimax_h3", generation_mode="auto", batch_size=2, refcast_scene=scene, storage_root=str(tmp_path),
    )
    st = json.loads(st_json)
    assert st["frame_grid_valid"] is True
    assert lat["samples"].shape[0] == 2 and lat["samples"].shape[2] == 1


def test_ltx25_adapter_temporal_guides_and_semantic_rejection_warning(tmp_path, sample_img, sample_audio, dummy_factory):
    builder = RefCastActorBuilder()
    bundle, _, _ = builder.execute("Actor", save_to_disk=False, identity_image=sample_img, voice_audio=sample_audio, storage_root=str(tmp_path))
    director = RefCastSceneDirector()
    scene, _, _ = director.execute(prompt="Host speaks clearly.", ref_bundle=bundle, first_frame=sample_img)
    bridge = RefCastModelBridge()
    ltx_model = dummy_factory["model"]("ltx25_model.safetensors")
    pos, _, lat, _, st_json, out_model = bridge.execute(
        model=ltx_model,
        clip=dummy_factory["clip"](), vae=dummy_factory["vae"](channels=128, spatial_scale=32), audio_vae=dummy_factory["audio_vae"](44100),
        adapter="ltx25", length=120, refcast_scene=scene, storage_root=str(tmp_path),
    )
    assert out_model is ltx_model
    st = json.loads(st_json)
    assert st["adapter"] == "ltx25"
    assert st["frame_grid_valid"] is True
    assert st["voice_conditioning_active"] is True
    assert "reference_audio" in pos[0][1]
    assert "keyframe_idxs" in pos[0][1]
    assert any("does not perform multi-concept Mix-and-Match" in w for w in st["extra"]["warnings"])


def test_merge_bundles_node_executes(sample_img):
    b1 = {"entries": [{"asset_id": "x1", "role": "character", "kind": "image", "image": sample_img}]}
    b2 = {"entries": [{"asset_id": "x1", "role": "location", "kind": "image", "image": sample_img}]}
    merged, rep = RefCastMergeBundles().execute(bundle_1=b1, bundle_2=b2)
    assert len(merged["entries"]) == 2
    assert json.loads(rep)["asset_ids"] == ["x1", "x1__2"]


def test_ping_pong_anchors_alternation(sample_img):
    a = sample_img
    b = torch.ones_like(sample_img) * 0.5
    c = torch.ones_like(sample_img) * 0.9
    f0, l0, t0 = select_ping_pong_anchors(0, a, b, c)
    f1, l1, t1 = select_ping_pong_anchors(1, a, b, c)
    f4, l4, t4 = select_ping_pong_anchors(4, a, b, c)
    assert t0 == "A->B" and torch.equal(f0, a) and torch.equal(l0, b)
    assert t1 == "B->A" and torch.equal(f1, b) and torch.equal(l1, a)
    assert t4 == "A->C" and torch.equal(f4, a) and torch.equal(l4, c)


def test_frame_stitcher_and_crop_ltx_guides():
    imgs = torch.rand((8, 64, 64, 3))
    lat = torch.zeros((1, 128, 18, 4, 4))
    stitcher = RefCastFrameStitcher()
    last, cropped = stitcher.execute(images=imgs, latent={"samples": lat}, crop_ltx_guides=True, num_guide_keyframes=2)
    assert last.shape == (1, 64, 64, 3) and torch.equal(last[0], imgs[-1])
    assert cropped["samples"].shape[2] == 16


def test_crop_ltx_guides_rejects_excess():
    with pytest.raises(ValueError):
        crop_ltx_guide_latents(torch.zeros((1, 128, 2, 4, 4)), None, num_guide_keyframes=2)


def test_stage_guard_node_modes():
    info_auto = guard_stage("post_sample", "comfy_auto")
    info_low = guard_stage("post_encode", "staged_low_vram")
    assert info_auto["unloaded_models"] is False
    assert info_low["mode"] == "staged_low_vram"
    _, _, rep = RefCastStageGuard().execute(boundary="post_sample", mode="comfy_auto")
    assert json.loads(rep)["boundary"] == "post_sample"
    with pytest.raises(ValueError):
        guard_stage("bad_boundary", "comfy_auto")


def test_legacy_importer_classifications(tmp_path, sample_img):
    # 1. EXACT_SOURCE via native .refactor
    pack_path = tmp_path / "nat.refactor.safetensors"
    _, _, _ = RefCastActorBuilder().execute("Nat", save_to_disk=True, overwrite=True, identity_image=sample_img, storage_root=str(tmp_path))
    nat_file = tmp_path / "actors" / "Nat.refactor.safetensors"
    res1 = import_legacy_safetensors(nat_file)
    assert res1.status == STATUS_EXACT

    # 2. EXACT_SOURCE via external pixel tensor
    ext_px = tmp_path / "ext_pixels.safetensors"
    save_file({"vision_pixel_0": (torch.ones((1, 32, 32, 3), dtype=torch.uint8) * 128)}, str(ext_px))
    res2 = import_legacy_safetensors(ext_px)
    assert res2.status == STATUS_EXACT and res2.pack is not None

    # 3. RECONSTRUCTED when decoded from latent via VAE
    class FakeDecodeVAE:
        def decode(self, z):
            return torch.full((1, 1, 32, 32, 3), 0.5)

    ext_lat = tmp_path / "ext_latent.safetensors"
    save_file({"vision_latent_0": torch.zeros((1, 24, 1, 2, 2))}, str(ext_lat))
    res3 = import_legacy_safetensors(ext_lat, vae=FakeDecodeVAE())
    assert res3.status == STATUS_RECONSTRUCTED and res3.pack is not None

    # 4. PARTIAL when latent-only without VAE decode
    res4 = import_legacy_safetensors(ext_lat, vae=None)
    assert res4.status == STATUS_PARTIAL and res4.pack is None

    # 5. UNSUPPORTED on LoRA / weight checkpoint
    ext_lora = tmp_path / "refmod_lora.safetensors"
    save_file({"lora_unet_down.weight": torch.zeros((512, 512))}, str(ext_lora))
    res5 = import_legacy_safetensors(ext_lora)
    assert res5.status == STATUS_UNSUPPORTED and res5.pack is None


def test_real_bexplains_refpack_migration(tmp_path):
    rp_path = tmp_path / "elena.refpack.safetensors"
    rp_meta = {
        "format": "bexplains.refpack",
        "version": 1,
        "name": "ElenaLegacy",
        "entries": [
            {"kind": "image", "vision_key": "references.0.vision", "latent_key": "references.0.latent"},
            {"kind": "image", "vision_key": "references.1.vision", "latent_key": "references.1.latent"},
        ],
    }
    save_file(
        {
            "references.0.vision": torch.full((1, 64, 64, 3), 0.5),
            "references.0.latent": torch.zeros((1, 24, 1, 4, 4)),
            "references.1.vision": torch.full((1, 64, 64, 3), 0.25),
            "references.1.latent": torch.zeros((1, 24, 1, 4, 4)),
        },
        str(rp_path),
        metadata={"bexplains_refpack": json.dumps(rp_meta)},
    )
    res = import_legacy_safetensors(rp_path)
    assert res.status == "PNG8_QUANTIZED"  # Float32 source quantized cleanly to 8-bit PNG
    assert res.pack is not None and res.pack.actor_name == "ElenaLegacy"
    assert len(res.pack.entries) == 2

    # With audio_latent but no audio_vae -> PARTIAL
    rp_aud_path = tmp_path / "elena_aud.refpack.safetensors"
    rp_aud_meta = {
        "format": "bexplains.refpack",
        "version": 1,
        "name": "ElenaAudLegacy",
        "entries": [
            {"kind": "image", "vision_key": "references.0.vision"},
            {"kind": "audio", "audio_latent_key": "references.1.audio_latent"},
        ],
    }
    save_file(
        {
            "references.0.vision": torch.full((1, 64, 64, 3), 0.5),
            "references.1.audio_latent": torch.zeros((1, 32, 2, 40)),
        },
        str(rp_aud_path),
        metadata={"bexplains_refpack": json.dumps(rp_aud_meta)},
    )
    res_aud = import_legacy_safetensors(rp_aud_path)
    assert res_aud.status == STATUS_PARTIAL
    assert res_aud.pack is not None


def test_real_bexplains_references_nested_multi_asset_mixed_res(tmp_path, dummy_factory):
    ref_path = tmp_path / "scene.references.safetensors"
    meta = {
        "format": "bexplains.references",
        "version": 1,
        "name": "MultiScene",
        "references": {
            "target": "h3_video",
            "groups": [
                {"role": "character", "name": "elena", "entries": [{"kind": "image", "vision_key": "groups.0.entries.0.vision"}]},
                {"role": "outfit", "name": "emerald", "entries": [{"kind": "image", "vision_key": "groups.1.entries.0.vision"}]},
                {"role": "location", "name": "alley", "entries": [{"kind": "image", "vision_key": "groups.2.entries.0.vision"}]},
                {"role": "audio", "name": "voice", "entries": [{"kind": "audio", "audio_latent_key": "groups.3.entries.0.audio_latent"}]},
            ],
        },
    }
    save_file(
        {
            "groups.0.entries.0.vision": torch.full((1, 64, 48, 3), 0.5),
            "groups.1.entries.0.vision": torch.full((1, 64, 48, 3), 0.3),
            "groups.2.entries.0.vision": torch.full((1, 48, 96, 3), 0.7),
            "groups.3.entries.0.audio_latent": torch.zeros((1, 32, 2, 20)),
        },
        str(ref_path),
        metadata={"bexplains_references": json.dumps(meta)},
    )
    res = import_legacy_safetensors(ref_path, audio_vae=dummy_factory["audio_vae"]())
    assert res.status == STATUS_RECONSTRUCTED and res.pack is not None
    roles = [e.role for e in res.pack.entries]
    assert "character" in roles and "outfit" in roles and "location" in roles and "audio" in roles


@pytest.mark.parametrize("ckpt_label,exp_variant", [
    ("minimax_h3_fl2va_pruned_int8_convrot.safetensors", "fl2va"),
    ("minimax_h3_ref2va_pruned_int8_convrot.safetensors", "ref2va"),
    ("fasth3_omniref_8step_pruned_int8_convrot.safetensors", "hybrid"),
])
def test_checkpoint_label_and_enriched_telemetry(tmp_path, sample_img, dummy_factory, ckpt_label, exp_variant):
    director = RefCastSceneDirector()
    scene, _, _ = director.execute(prompt="<Character 1> walks", ref_bundle={"entries": [{"asset_id": "c1", "role": "character", "kind": "image", "image": sample_img}]}, first_frame=sample_img)
    bridge = RefCastModelBridge()
    _, _, _, _, st_json, _ = bridge.execute(
        model=dummy_factory["model"]("opaque_patcher"),
        clip=dummy_factory["clip"](),
        vae=dummy_factory["vae"](),
        adapter="minimax_h3",
        refcast_scene=scene,
        checkpoint_label=ckpt_label,
        storage_root=str(tmp_path),
    )
    st = json.loads(st_json)
    assert st["extra"]["checkpoint_variant"] == exp_variant
    assert st["checkpoint_label"] == ckpt_label
    assert st["requested_mode"] == "video" and st["resolved_mode"] == "video"
    assert st["active_ref_counts"]["semantic_images"] == 1
    assert st["active_ref_counts"]["keyframes"] == 1
    assert st["active_keyframe_indices"] == [0]
    assert len(st["per_asset_cache_decisions"]) == 2
    assert st["conditioning_roundtrip_max_abs_diff"] == 0.0


def test_inspector_multi_actor_and_over_capacity_warnings(tmp_path, sample_img, sample_audio):
    b = RefCastActorBuilder()
    b1, _, _ = b.execute(
        "ActorA", save_to_disk=False,
        identity_image=sample_img,
        wardrobe_1_name="suit", wardrobe_1_image=torch.rand_like(sample_img),
        voice_audio=sample_audio, voice_label="S1", storage_root=str(tmp_path),
    )
    b2, _, _ = b.execute(
        "ActorB", save_to_disk=False,
        identity_image=torch.rand_like(sample_img),
        wardrobe_1_name="coat", wardrobe_1_image=torch.rand_like(sample_img),
        voice_audio=sample_audio, voice_label="S1", storage_root=str(tmp_path),
    )
    merged, _ = RefCastMergeBundles().execute(bundle_1=b1, bundle_2=b2)
    insp = RefCastInspector()
    out_b, rep_json, prev, aud = insp.execute(
        ref_bundle=merged,
        prompt='<Character 1> in <Outfit 1> greets <Character 2> in <Outfit 2>. (S1) "Hi." (S2) "Hello."',
    )
    assert out_b is merged
    assert prev.shape[0] == 4 and aud["sample_rate"] == 32000
    rep = json.loads(rep_json)
    assert len(rep["speakers"]) == 2
    assert [s["speaker_id"] for s in rep["speakers"]] == ["S1", "S2"]
    assert "<Picture 1>" in rep["compiled_prompt"] and "<Picture 3>" in rep["compiled_prompt"]
    assert "<Audio 1>" in rep["compiled_prompt"] and "<Audio 2>" in rep["compiled_prompt"]

    # Over-capacity warning check (>9 semantic images)
    many = {"entries": [{"asset_id": f"p{i}", "role": "item", "kind": "image", "image": sample_img} for i in range(11)]}
    _, many_json, _, _ = insp.execute(ref_bundle=many, prompt="<Item 1>")
    many_rep = json.loads(many_json)
    assert len(many_rep["slots"]) == 11
    assert any("exceeds MiniMax H3 ceiling of 9" in w for w in many_rep["warnings"])


def test_starter_workflows_portable_and_stageguard_wired():
    import re
    from pathlib import Path

    ex_dir = Path(__file__).resolve().parent.parent / "examples"
    files = sorted(ex_dir.glob("*.json"))
    assert len(files) >= 4
    abs_path_rx = re.compile(r"(?:[A-Za-z]:[/\\\\]|/Users/|/home/)")

    for p in files:
        raw_txt = p.read_text(encoding="utf-8")
        assert not abs_path_rx.search(raw_txt), f"Non-portable absolute path found in {p.name}"
        json.loads(raw_txt)

    g04 = json.loads((ex_dir / "04_RefCast_Import_Legacy_Pack.json").read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in g04["nodes"]}
    links = {l[0]: l for l in g04["links"]}

    loader = nodes[7]
    assert loader["type"] == "RefCastActorLoader"
    assert loader["widgets_values_named"]["legacy_pack_path"] == "models/refpacks/my_legacy_actor.safetensors"

    guard = nodes[11]
    assert guard["type"] == "RefCastStageGuard"
    assert guard["widgets_values_named"]["mode"] == "comfy_auto"
    guard_in = {inp["name"]: inp["link"] for inp in guard["inputs"]}
    guard_out = {out["name"]: out["links"] for out in guard["outputs"]}
    assert links[guard_in["conditioning"]][1:3] == [10, 0]
    assert links[guard_in["latent"]][1:3] == [10, 2]

    guider_in = {inp["name"]: inp["link"] for inp in nodes[15]["inputs"]}
    assert links[guider_in["conditioning"]][1:3] == [11, 0]
    sampler_in = {inp["name"]: inp["link"] for inp in nodes[16]["inputs"]}
    assert links[sampler_in["latent_image"]][1:3] == [11, 1]
    # Zero bypass links from ModelBridge (10) directly to BasicGuider (15) or SamplerCustomAdvanced (16)
    bridge_out = {out["name"]: out["links"] for out in nodes[10]["outputs"]}
    assert bridge_out["positive"] == [guard_in["conditioning"]]
    assert bridge_out["latent"] == [guard_in["latent"]]


def test_clean_room_p0_p1_regressions(tmp_path, sample_img, sample_audio, dummy_factory):
    # 1. RefCastInspector uses clean-room output name `inspector_plan_json`
    assert RefCastInspector.RETURN_NAMES[1] == "inspector_plan_json"

    # 2. NestedTensor.unbind() without .tensors attribute works in RefCastFrameStitcher
    class UnbindOnlyNested:
        is_nested = True
        def __init__(self, items):
            self._items = items
        def unbind(self):
            return list(self._items)

    stitcher = RefCastFrameStitcher()
    vid_t = torch.zeros([1, 24, 5, 4, 4])
    aud_t = torch.zeros([1, 32, 2, 10])
    _, cropped = stitcher.execute(
        images=sample_img,
        latent={"samples": UnbindOnlyNested((vid_t, aud_t))},
        crop_ltx_guides=True,
        num_guide_keyframes=1,
    )
    assert cropped["samples"].shape[2] == 4

    # 3. LTX25 adapter does not lie about guide_keyframe_count when guides are in keyframe_idxs only
    builder = RefCastActorBuilder()
    bundle, _, _ = builder.execute("ActorLtx", save_to_disk=False, identity_image=sample_img, storage_root=str(tmp_path))
    director = RefCastSceneDirector()
    scene_ltx, _, _ = director.execute(prompt="test", ref_bundle=bundle, first_frame=sample_img)
    bridge = RefCastModelBridge()
    _, _, ltx_lat, _, _, _ = bridge.execute(
        model=dummy_factory["model"]("ltx25_model.safetensors"),
        clip=dummy_factory["clip"](), vae=dummy_factory["vae"](channels=128, spatial_scale=32),
        adapter="ltx25", length=17, refcast_scene=scene_ltx, storage_root=str(tmp_path),
    )
    assert ltx_lat["guide_keyframe_count"] == 0

    # 4. MiniMaxH3 passes BOTH minimax_ref_items AND keyframe images when both are present
    class BothKwargsClip(dummy_factory["clip"]):
        def __init__(self):
            super().__init__()
            self.calls = []
        def tokenize(self, prompt: str, **kwargs):
            self.calls.append(kwargs)
            return super().tokenize(prompt, **kwargs)

    c_both = BothKwargsClip()
    scene_both, _, _ = director.execute(prompt="<Character 1> enters.", ref_bundle=bundle, first_frame=sample_img)
    bridge.execute(
        model=dummy_factory["model"]("minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        clip=c_both, vae=dummy_factory["vae"](), audio_vae=dummy_factory["audio_vae"](),
        adapter="minimax_h3", refcast_scene=scene_both, storage_root=str(tmp_path),
    )
    assert any("minimax_ref_items" in kw and "images" in kw for kw in c_both.calls)

    # 5. SmartCache detects payload byte corruption even with identical shapes & dtypes
    from comfyui_refcast.core.smart_cache import SmartCache
    from safetensors.torch import save_file as st_save, load_file as st_load
    from safetensors import safe_open

    sc = SmartCache(tmp_path / "sc_test")
    sc.put_vae_tensors("k1", {"latent": torch.ones([1, 4, 4, 4], dtype=torch.float32)})
    fpath = sc.vae_dir / "k1.safetensors"
    with safe_open(str(fpath), framework="pt", device="cpu") as f:
        orig_meta = f.metadata() or {}
        corrupt_t = {k: f.get_tensor(k).clone() for k in f.keys()}
    corrupt_t["latent"][0, 0, 0, 0] = 999.0
    corrupt_tmp = fpath.with_suffix(".corrupt.tmp")
    st_save(corrupt_t, str(corrupt_tmp), metadata=orig_meta)
    corrupt_tmp.replace(fpath)
    got, state = sc.get_vae_tensors("k1")
    assert got is None and state == "CORRUPT_RECOVERED"

    # 6. RefCastActorLoader.IS_CHANGED detects file overwrite even with identical name
    builder.execute("ReloadActor", save_to_disk=True, overwrite=True, identity_image=sample_img, storage_root=str(tmp_path))
    s1 = RefCastActorLoader.IS_CHANGED(actor_file="ReloadActor.refactor.safetensors", storage_root=str(tmp_path))
    import time
    time.sleep(0.02)
    builder.execute("ReloadActor", save_to_disk=True, overwrite=True, identity_image=sample_img * 0.5, location_image=sample_img, storage_root=str(tmp_path))
    s2 = RefCastActorLoader.IS_CHANGED(actor_file="ReloadActor.refactor.safetensors", storage_root=str(tmp_path))
    assert s1 != s2


def test_chatgpt_round1_p1_security_and_v131_compat_regressions(tmp_path, sample_img, sample_audio, dummy_factory):
    import json
    import os
    import subprocess
    from safetensors.torch import save_file as st_save
    from comfyui_refcast.core.actor_container import build_actor_pack
    from comfyui_refcast.core.legacy_importer import (
        STATUS_EXACT,
        STATUS_PNG8,
        import_legacy_safetensors,
    )
    from comfyui_refcast.core.smart_cache import SmartCache
    from comfyui_refcast.nodes.actor_builder import pack_to_bundle
    from comfyui_refcast.adapters.minimax_h3 import _image_digest

    # P1-01: Symlink/junction cache subdir must raise PermissionError and NEVER delete external files
    outside = tmp_path / "outside_victim"
    outside.mkdir()
    victim = outside / "victim.safetensors"
    victim.write_bytes(b"keep-me")
    cache_dir = tmp_path / "smart_cache"
    cache_dir.mkdir()
    enc_link = cache_dir / "encoder"
    if os.name == "nt":
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(enc_link), str(outside)], capture_output=True)
        if r.returncode != 0:
            enc_link.symlink_to(outside, target_is_directory=True)
    else:
        enc_link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(PermissionError):
        SmartCache(cache_dir)
    assert victim.exists()

    # P1-09: Float32 tensors 0.5000 vs 0.5009 must never collide in digest
    t_a = torch.full([1, 16, 16, 3], 0.5000, dtype=torch.float32)
    t_b = torch.full([1, 16, 16, 3], 0.5009, dtype=torch.float32)
    assert _image_digest(t_a) != _image_digest(t_b)

    # P1-07: Multiple images under the same wardrobe preset must ALL reach pack_to_bundle
    w1 = torch.zeros([1, 16, 16, 3], dtype=torch.float32)
    w2 = torch.ones([1, 24, 24, 3], dtype=torch.float32)
    pack_multi_w = build_actor_pack(actor_name="MultiLook", wardrobes={"coat": [w1, w2]})
    bundle_ml, _, _ = pack_to_bundle(pack_multi_w, wardrobe_preset="coat")
    coat_entries = [e for e in bundle_ml["entries"] if e["role"] == "outfit" and e["preset_name"] == "coat"]
    assert len(coat_entries) == 2

    # P1-05 + P1-06 + P1-11 + P1-12: v1.3.1 RefPack with mixed-res chars, Alice+Bob subject_ids, 2 audio latents & float quantization
    v_alice_big = torch.full([1, 24, 24, 3], 0.6, dtype=torch.float32)
    v_alice_sm = torch.full([1, 16, 16, 3], 0.6, dtype=torch.float32)
    v_bob = torch.full([1, 16, 16, 3], 0.2, dtype=torch.float32)
    a_lat1 = torch.zeros([1, 32, 2, 12], dtype=torch.float32)
    a_lat2 = torch.ones([1, 32, 2, 12], dtype=torch.float32) * 0.3
    rp_meta = {
        "format": "bexplains.references",
        "version": 1,
        "name": "DualHostScene",
        "groups": [
            {"role": "character", "name": "Alice", "subject_id": 1, "entries": [{"kind": "image", "vision_key": "a1"}, {"kind": "image", "vision_key": "a2"}, {"kind": "audio", "audio_latent_key": "au1"}]},
            {"role": "character", "name": "Bob", "subject_id": 2, "entries": [{"kind": "image", "vision_key": "b1"}, {"kind": "audio", "audio_latent_key": "au2"}]},
        ],
    }
    rp_path = tmp_path / "v131_multi_subj.references.safetensors"
    st_save({"a1": v_alice_big, "a2": v_alice_sm, "b1": v_bob, "au1": a_lat1, "au2": a_lat2}, str(rp_path), metadata={"bexplains_references": json.dumps(rp_meta)})

    res = import_legacy_safetensors(rp_path, audio_vae=dummy_factory["audio_vae"]())
    assert res.pack is not None
    assert res.status != STATUS_EXACT  # float32 quantized + reconstructed audio must not claim EXACT_SOURCE
    id_entries = [e for e in res.pack.entries if e.role == "character"]
    assert len(id_entries) == 3  # no char frame reclassified as outfit!
    subj_groups = {e.subject_group for e in id_entries}
    assert len(subj_groups) == 2
    aud_entries = [e for e in res.pack.entries if e.role == "audio"]
    assert len(aud_entries) == 2  # both audio latents decoded!

    # Uint8 RefPack import preserves EXACT_SOURCE, whereas float32 RefPack gets PNG8_QUANTIZED
    u8_meta = {"format": "bexplains.refpack", "version": 1, "name": "ExactU8", "entries": [{"kind": "image", "vision_key": "u8img"}]}
    u8_path = tmp_path / "u8.safetensors"
    st_save({"u8img": torch.full([1, 8, 8, 3], 128, dtype=torch.uint8)}, str(u8_path), metadata={"bexplains_refpack": json.dumps(u8_meta)})
    assert import_legacy_safetensors(u8_path).status == STATUS_EXACT

    f32_meta = {"format": "bexplains.refpack", "version": 1, "name": "QuantF32", "entries": [{"kind": "image", "vision_key": "fimg"}]}
    f32_path = tmp_path / "f32.safetensors"
    st_save({"fimg": torch.full([1, 8, 8, 3], 0.5, dtype=torch.float32)}, str(f32_path), metadata={"bexplains_refpack": json.dumps(f32_meta)})
    assert import_legacy_safetensors(f32_path).status == STATUS_PNG8


def test_merged_actor_packs_prune_unused_actor_wardrobe_when_filtered():
    from comfyui_refcast.core.actor_container import build_actor_pack
    from comfyui_refcast.core.prompt_compiler import compile_h3_prompt
    from comfyui_refcast.core.reference_plan import build_reference_plan, merge_reference_groups
    from comfyui_refcast.nodes.actor_builder import pack_to_bundle

    img = torch.zeros([1, 16, 16, 3], dtype=torch.float32)
    aud = {"waveform": torch.ones([1, 1, 3200]), "sample_rate": 32000}
    p_cleo = build_actor_pack(actor_name="Cleo", identity_images=img, wardrobes={"coral": img + 0.1}, voice_audio=aud)
    p_kevin = build_actor_pack(actor_name="Kevin", identity_images=img + 0.2, wardrobes={"linen": img + 0.3}, voice_audio=aud)
    b_cleo, _, _ = pack_to_bundle(p_cleo)
    b_kevin, _, _ = pack_to_bundle(p_kevin)
    assert all(e.get("actor_group") == "Cleo" for e in b_cleo["entries"] if e["kind"] == "image")

    merged = merge_reference_groups([b_cleo, b_kevin])
    res = compile_h3_prompt(
        "<Cleo> smiles warmly",
        build_reference_plan(merged),
        auto_bind_wardrobe=True,
        voice_lock=True,
        filter_unused_refs=True,
    )
    assert [x.asset_id for x in res.semantic_images] == ["Cleo:id_0", "Cleo:outfit_coral_0"]
    assert not any("Auto Outfit skipped due to ambiguity" in w for w in res.warnings)
    assert "<Picture 1> is wearing the exact outfit shown in <Picture 2>." in res.compiled_prompt


