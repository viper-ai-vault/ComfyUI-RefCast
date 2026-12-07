"""Tests for Dual-Circuit Smart Cache, fingerprints, LRU budget eviction & corrupt cache auto-recovery."""

from __future__ import annotations

import time
import pytest
import torch

from comfyui_refcast.core.fingerprints import (
    encoder_cache_key,
    object_weights_fingerprint,
    vae_cache_key,
)
from comfyui_refcast.core.smart_cache import SmartCache


def _make_vae_key(**overrides):
    base = dict(
        adapter_id="minimax_h3",
        adapter_version="1.0.0",
        asset_digest="abc123",
        vae_fingerprint="vae_fp_1",
        vae_config={"w": 864, "h": 480},
        encode_dtype="float32",
        preprocessing={"ref_image_size": "max"},
        resolved_dims=(864, 480),
    )
    base.update(overrides)
    return vae_cache_key(**base)


def _make_enc_key(**overrides):
    base = dict(
        adapter_id="minimax_h3",
        adapter_version="1.0.0",
        te_fingerprint="te_1",
        tokenizer_fingerprint="tok_1",
        te_patches_sig="[]",
        encoder_dtype="float16",
        compiled_prompt="<Picture 1> walks in the rain",
        ordered_vision_inputs=[{"digest": "abc123", "w": 864, "h": 480}],
        presentation_plan=[{"kind": "image", "ordinal": 1}],
        encoder_options={"mode": "video"},
        branch="positive",
    )
    base.update(overrides)
    return encoder_cache_key(**base)


def test_vae_cache_roundtrip_and_hit(tmp_path):
    cache = SmartCache(tmp_path)
    k = _make_vae_key()
    t = torch.randn((1, 24, 1, 30, 54))
    assert cache.get_vae_tensors(k) == (None, "MISS")
    nbytes = cache.put_vae_tensors(k, {"latent": t})
    assert nbytes > 0
    res, st = cache.get_vae_tensors(k)
    assert st == "WARM_HIT"
    assert torch.equal(res["latent"], t)


def test_encoder_cache_roundtrip_and_hit(tmp_path):
    cache = SmartCache(tmp_path)
    k = _make_enc_key()
    cond = [[torch.ones((1, 10, 16)), {"pooled_output": torch.zeros((1, 16))}]]
    assert cache.get_conditioning(k)[2] == "MISS"
    nbytes, st_put = cache.put_conditioning(k, cond, {"branch": "positive"})
    assert nbytes > 0 and st_put == "STORED"
    got, extra, st_get = cache.get_conditioning(k)
    assert st_get == "WARM_HIT"
    assert extra["branch"] == "positive"
    assert torch.equal(got[0][0], cond[0][0])


def test_encoder_cache_unsupported_object_bypass(tmp_path):
    cache = SmartCache(tmp_path)
    k = _make_enc_key()
    cond = [[torch.ones((1, 4)), {"bad": object()}]]
    nbytes, st = cache.put_conditioning(k, cond)
    assert nbytes == 0 and st == "BYPASSED_UNSUPPORTED"


def test_corrupt_vae_cache_auto_recovers(tmp_path):
    cache = SmartCache(tmp_path)
    k = _make_vae_key()
    p = cache.vae_dir / f"{k}.safetensors"
    p.write_bytes(b"corrupted bytes")
    got, st = cache.get_vae_tensors(k)
    assert got is None and st == "CORRUPT_RECOVERED"
    assert not p.exists()


def test_corrupt_encoder_cache_auto_recovers(tmp_path):
    cache = SmartCache(tmp_path)
    k = _make_enc_key()
    p = cache.enc_dir / f"{k}.safetensors"
    p.write_bytes(b"corrupted encoder bytes")
    got, extra, st = cache.get_conditioning(k)
    assert got is None and extra == {} and st == "CORRUPT_RECOVERED"
    assert not p.exists()


@pytest.mark.parametrize(
    "field,val",
    [
        ("asset_digest", "different_asset"),
        ("vae_fingerprint", "vae_fp_2"),
        ("encode_dtype", "float16"),
        ("preprocessing", {"ref_image_size": "match"}),
        ("resolved_dims", (1344, 768)),
        ("adapter_id", "ltx25"),
        ("adapter_version", "2.0.0"),
        ("audio_info", {"sr": 44100}),
    ],
)
def test_vae_key_invalidation_matrix(field, val):
    assert _make_vae_key() != _make_vae_key(**{field: val})


@pytest.mark.parametrize(
    "field,val",
    [
        ("te_fingerprint", "te_2"),
        ("tokenizer_fingerprint", "tok_2"),
        ("te_patches_sig", '["lora_A"]'),
        ("encoder_dtype", "bfloat16"),
        ("compiled_prompt", "<Picture 1> sprints in sunset"),
        ("ordered_vision_inputs", [{"digest": "xyz", "w": 864, "h": 480}]),
        ("presentation_plan", [{"kind": "video", "ordinal": 1}]),
        ("encoder_options", {"mode": "image"}),
        ("branch", "negative"),
    ],
)
def test_encoder_key_invalidation_matrix(field, val):
    assert _make_enc_key() != _make_enc_key(**{field: val})


def test_object_weights_fingerprint_detects_state_dict_and_patches():
    class FakeModel:
        def __init__(self, shape, patches=None):
            self.w = torch.zeros(shape)
            self.patches = patches or {}

        def state_dict(self):
            return {"proj.weight": self.w}

    m1 = FakeModel((16, 16))
    m2 = FakeModel((32, 16))
    m3 = FakeModel((16, 16), patches={"lora1": True})
    f1 = object_weights_fingerprint(m1, "same_name")
    f2 = object_weights_fingerprint(m2, "same_name")
    f3 = object_weights_fingerprint(m3, "same_name")
    assert f1 != f2
    assert f1 != f3


def test_lru_budget_evicts_oldest_files(tmp_path):
    cache = SmartCache(tmp_path, max_bytes=20_000)
    t_big = torch.zeros((1, 24, 10, 10), dtype=torch.float32)  # ~9.6 KB each
    k1 = _make_vae_key(asset_digest="old")
    k2 = _make_vae_key(asset_digest="mid")
    k3 = _make_vae_key(asset_digest="new")
    cache.put_vae_tensors(k1, {"latent": t_big})
    time.sleep(0.02)
    cache.put_vae_tensors(k2, {"latent": t_big})
    time.sleep(0.02)
    cache.put_vae_tensors(k3, {"latent": t_big})
    # Budget 20 KB can keep at most ~2 files
    remaining = list(cache.vae_dir.glob("*.safetensors"))
    assert len(remaining) <= 2
    assert not (cache.vae_dir / f"{k1}.safetensors").exists()


def test_weight_values_change_with_same_filename_and_shapes_invalidates():
    class FakeWeightModel:
        def __init__(self, val: float):
            self.ckpt_name = "same_model_name.safetensors"
            self.w = torch.full((16, 16), val)

        def state_dict(self):
            return {"proj.weight": self.w}

    assert object_weights_fingerprint(FakeWeightModel(0.1), "same") != object_weights_fingerprint(
        FakeWeightModel(0.2), "same"
    )


def test_adversarial_deep_weight_modification_outside_head_invalidates():
    from comfyui_refcast.core.fingerprints import resolve_model_identity

    class DeepModel:
        def __init__(self, tail_val: float):
            self.ckpt_name = "identical_name.safetensors"
            self.sd = {f"layer_{i:02d}.weight": torch.ones((8, 8)) for i in range(12)}
            self.sd["layer_11.weight"][-1, -1] = tail_val

        def state_dict(self):
            return self.sd

    fp_a, ok_a, _ = resolve_model_identity(DeepModel(1.0), "m")
    fp_b, ok_b, _ = resolve_model_identity(DeepModel(2.5), "m")
    assert ok_a and ok_b
    assert fp_a != fp_b


def test_unverifiable_large_or_hooked_model_bypasses_persistent_cache(tmp_path):
    from comfyui_refcast.core.fingerprints import IN_MEMORY_FULL_HASH_LIMIT_BYTES, resolve_model_identity

    class LargeUnbackedModel:
        def __init__(self):
            self.ckpt_name = "big.safetensors"
            self.t = torch.empty((1,))  # small placeholder; override numel/element_size cleanly via wrapper check

        wrappers = {"diffusion_model": [lambda x: x]}

    fp_w, ok_w, meta_w = resolve_model_identity(LargeUnbackedModel(), "m")
    assert not ok_w and meta_w["reason"] == "dynamic_wrappers_present"
    assert fp_w

    class FakeBigTensor:
        shape = (1024, 1024)
        is_meta = False
        _version = 0

        def numel(self):
            return IN_MEMORY_FULL_HASH_LIMIT_BYTES + 1024

        def element_size(self):
            return 2

    class HugeUnbacked:
        def state_dict(self):
            return {"big.weight": FakeBigTensor()}

    _, ok_h, meta_h = resolve_model_identity(HugeUnbacked(), "big")
    assert not ok_h and meta_h["reason"] == "large_in_memory_without_complete_file_identity"


def test_multiprocess_writer_crash_recovery(tmp_path):
    import os
    import subprocess
    import sys

    cache = SmartCache(tmp_path)
    vk = _make_vae_key(asset_digest="mp_crash")
    ek = _make_enc_key(compiled_prompt="mp crash test")
    # Seed initial valid entries first
    ten = torch.ones((1, 24, 2, 4, 4))
    cond = [[torch.ones((1, 6, 8)), {"pooled_output": torch.zeros((1, 8))}]]
    cache.put_vae_tensors(vk, {"latent": ten})
    cache.put_conditioning(ek, cond, {"branch": "positive"})

    from pathlib import Path

    tests_dir = str(Path(__file__).resolve().parent)
    child_code = (
        "import sys, torch; "
        "from pathlib import Path; "
        f"sys.path.insert(0, r'{tests_dir}'); "
        "from conftest import load_refcast_package; load_refcast_package(); "
        "from comfyui_refcast.core.smart_cache import SmartCache; "
        f"c = SmartCache(Path(r'{tmp_path}')); "
        "t = torch.ones((1, 24, 2, 4, 4)); "
        "cd = [[torch.ones((1, 6, 8)), {'pooled_output': torch.zeros((1, 8))}]]; "
        "while True:\n"
        f"    c.put_vae_tensors('{vk}', {{'latent': t}})\n"
        f"    c.put_conditioning('{ek}', cd, {{'branch': 'positive'}})\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", child_code])
    try:
        for _ in range(15):
            got_v, st_v = cache.get_vae_tensors(vk)
            got_c, _, st_c = cache.get_conditioning(ek)
            assert st_v in ("WARM_HIT", "MISS", "CORRUPT_RECOVERED")
            if got_v is not None:
                assert torch.equal(got_v["latent"], ten)
            if got_c is not None:
                assert torch.equal(got_c[0][0], cond[0][0])
            time.sleep(0.03)
    finally:
        proc.kill()
        proc.wait(timeout=5)

    # Simulate partial atomic leftover right after crash & verify recovery
    (cache.enc_dir / f"{ek}.safetensors.{proc.pid}.1.crashed.tmp").write_bytes(b"half written")
    cache.enforce_budget()
    got_v, st_v = cache.get_vae_tensors(vk)
    got_c, _, st_c = cache.get_conditioning(ek)
    if got_v is None:
        cache.put_vae_tensors(vk, {"latent": ten})
        got_v, st_v = cache.get_vae_tensors(vk)
    if got_c is None:
        cache.put_conditioning(ek, cond, {"branch": "positive"})
        got_c, _, st_c = cache.get_conditioning(ek)
    assert st_v == "WARM_HIT" and st_c == "WARM_HIT"


def test_concurrent_readers_and_writers_same_key_and_crashed_tmp_cleanup(tmp_path):
    import concurrent.futures

    cache = SmartCache(tmp_path)
    vk = _make_vae_key(asset_digest="race_v")
    ek = _make_enc_key(compiled_prompt="race prompt")
    ten = torch.ones((1, 24, 2, 8, 8))
    cond = [[torch.ones((1, 8, 16)), {"pooled_output": torch.zeros((1, 16))}]]

    # Simulate stale crashed .tmp artifacts left beside cache files
    stale = cache.vae_dir / f"{vk}.safetensors.99999.1.deadbeef.tmp"
    stale.write_bytes(b"incomplete atomic crash write")
    import os

    os.utime(stale, (time.time() - 120.0, time.time() - 120.0))

    def _rw_worker(idx: int):
        cache.put_vae_tensors(vk, {"latent": ten})
        cache.put_conditioning(ek, cond, {"w": idx})
        v_res, _ = cache.get_vae_tensors(vk)
        c_res, _, _ = cache.get_conditioning(ek)
        assert v_res is None or torch.equal(v_res["latent"], ten)
        assert c_res is None or torch.equal(c_res[0][0], cond[0][0])

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_rw_worker, i) for i in range(12)]
        for f in futs:
            f.result()

    assert not stale.exists()
    got_v, st_v = cache.get_vae_tensors(vk)
    got_c, _, st_c = cache.get_conditioning(ek)
    assert st_v == "WARM_HIT" and torch.equal(got_v["latent"], ten)
    assert st_c == "WARM_HIT" and torch.equal(got_c[0][0], cond[0][0])


def test_path_canonicalization_rejects_junction_or_symlink_escape(tmp_path):
    import os
    import subprocess
    from comfyui_refcast.nodes.paths import get_actors_dir, resolve_safe_actor_path

    actors_dir = get_actors_dir(tmp_path)
    outside = tmp_path / "outside_dir"
    outside.mkdir(parents=True, exist_ok=True)
    secret = outside / "secret.refactor.safetensors"
    secret.write_bytes(b"nope")

    link_path = actors_dir / "linked_escape"
    created = False
    try:
        os.symlink(str(outside), str(link_path), target_is_directory=True)
        created = True
    except OSError:
        res = subprocess.run(["cmd", "/c", "mklink", "/J", str(link_path), str(outside)], capture_output=True)
        created = res.returncode == 0
    if not created:
        pytest.skip("Symlink/junction creation not permitted cleanly in this environment")

    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_actor_path("linked_escape/secret.refactor.safetensors", override=tmp_path)


def test_resolve_model_identity_inside_inference_mode(tmp_path):
    """ComfyUI runs nodes under torch.inference_mode(); _version raises RuntimeError there."""
    from comfyui_refcast.core.fingerprints import resolve_model_identity

    with torch.inference_mode():
        w = torch.randn((16, 16), dtype=torch.float32)

        class InferenceNet:
            def state_dict(self):
                return {"layer_0.weight": w}

        d1, ok1, meta1 = resolve_model_identity(InferenceNet(), "inf_net")
        assert ok1 and meta1["mode"] == "complete_state_dict_sha256"

        # Mutate in-place inside inference_mode; uncached re-hash must catch deep weight drift
        w[-1, -1] += 0.25
        d2, ok2, _ = resolve_model_identity(InferenceNet(), "inf_net")
        assert ok2 and d2 != d1

        # Also verify file-backed inference tensor storage resolves backing file SHA cleanly
        backing = tmp_path / "inf_backed.safetensors"
        backing.write_bytes(b"mock-inference-safetensors-payload")
        w.untyped_storage()._comfy_source_path = str(backing)
        d3, ok3, meta3 = resolve_model_identity(InferenceNet(), "inf_file")
        assert ok3 and meta3["mode"] == "complete_file_sha256" and d3 != d2


def test_safe_manual_cast_object_patches_and_wrapper_rejection():
    from comfyui_refcast.core.fingerprints import resolve_model_identity

    class TinyNet:
        def state_dict(self):
            return {"w": torch.ones((4, 4))}

    class PatchedHolder:
        def __init__(self, object_patches=None, weight_wrapper_patches=None):
            self.model = TinyNet()
            self.object_patches = object_patches or {}
            self.weight_wrapper_patches = weight_wrapper_patches or {}

    h32 = PatchedHolder(object_patches={"manual_cast_dtype": torch.float32})
    h16 = PatchedHolder(object_patches={"manual_cast_dtype": torch.bfloat16})
    d32, ok32, _ = resolve_model_identity(h32, "clip")
    d16, ok16, _ = resolve_model_identity(h16, "clip")
    assert ok32 and ok16 and d32 != d16

    h_bad_obj = PatchedHolder(object_patches={"manual_cast_dtype": torch.float32, "custom_fn": lambda x: x})
    _, ok_bad_obj, meta_bad_obj = resolve_model_identity(h_bad_obj, "clip")
    assert not ok_bad_obj and meta_bad_obj["reason"] == "object_patches_present"

    h_bad_wrap = PatchedHolder(
        object_patches={"manual_cast_dtype": torch.float32},
        weight_wrapper_patches={"w": [lambda x: x]},
    )
    _, ok_bad_wrap, meta_bad_wrap = resolve_model_identity(h_bad_wrap, "clip")
    assert not ok_bad_wrap and meta_bad_wrap["reason"] == "weight_wrapper_patches_present"


def test_cached_patcher_init_complete_file_sha256_and_mutation_rejection(tmp_path):
    import os
    from comfyui_refcast.core.fingerprints import IN_MEMORY_FULL_HASH_LIMIT_BYTES, resolve_model_identity

    backing = tmp_path / "large_vae.safetensors"
    backing.write_bytes(b"hdr-vae-payload-0001")

    def fake_load_vae_patcher(*args, **kwargs):
        return None

    fake_load_vae_patcher.__module__ = "comfy.sd"
    fake_load_vae_patcher.__name__ = "load_vae_patcher"

    class FakeBigTensor:
        shape = (1024, 1024)
        is_meta = False

        def __init__(self, version=0):
            self._version = version

        def numel(self):
            return IN_MEMORY_FULL_HASH_LIMIT_BYTES + 1024

        def element_size(self):
            return 2

    class LargeLoaderModel:
        def __init__(self, version=0):
            self._v = version

        def state_dict(self):
            return {"big.weight": FakeBigTensor(version=self._v)}

    class LargePatcher:
        def __init__(self, path, version=0):
            self.model = LargeLoaderModel(version=version)
            self.cached_patcher_init = (fake_load_vae_patcher, (str(path), {"fmt": "int8"}, None))

    reg = tmp_path / "sha_reg.json"
    d1, ok1, m1 = resolve_model_identity(LargePatcher(backing, version=0), "vae", registry_path=reg)
    assert ok1 and m1["mode"] == "complete_file_sha256" and m1["source"] == "cached_patcher_init"

    # Modify 1 byte with different mtime_ns -> full file SHA must change
    backing.write_bytes(b"hdr-vae-payload-0002")
    st = os.stat(backing)
    os.utime(backing, ns=(st.st_atime_ns, st.st_mtime_ns + 1000))
    d2, ok2, m2 = resolve_model_identity(LargePatcher(backing, version=0), "vae", registry_path=reg)
    assert ok2 and m2["mode"] == "complete_file_sha256" and d2 != d1

    # In-place tensor mutation (_version > 0) must still reject cache reuse even with backing file
    _, ok_mut, meta_mut = resolve_model_identity(LargePatcher(backing, version=1), "vae", registry_path=reg)
    assert not ok_mut and meta_mut["reason"] == "large_in_memory_without_complete_file_identity"
