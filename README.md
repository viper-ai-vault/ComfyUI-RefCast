# ComfyUI-RefCast (MIT)

Clean-room portable AI actor containers (`.refactor.safetensors`), **Dual-Circuit Zero-ReEncode Smart Cache**, integrated wardrobe/voice/continuity management, and legacy RefPack migration for **MiniMax H3** in ComfyUI (`17k+5`, `<Picture i>/<Video k>/<Audio j>`).

> **Model Support Scope (Read First)**
> - **MiniMax H3 (`minimax_h3` adapter):** **GPU-validated** on RTX 3090 (`Ref2VA` + `FL2VA`, 8-step turbo LoRA, 864x480 / 124 frames @ 24 fps).
> - **LTX-2.5 (`ltx25` adapter):** **EXPERIMENTAL / CPU-contract-tested only.** LTX-2.5 weights were not present on the validation workstation, no live GPU generation was run for LTX-2.5, and LTX-2.5 does *not* provide H3-equivalent semantic multi-concept Mix-and-Match conditioning (it enforces temporal `LTXVAddGuide` + single `LTXVReferenceAudio` boundaries).

## Key Capabilities & Honest Tradeoffs
- **Compact Portable Actor Containers (`.refactor.safetensors`):** Stores normalized 8-bit PNG images (lossless for 8-bit RGB sources; float32 ComfyUI tensors quantized to 8-bit sRGB) + uncompressed PCM audio with SHA-256 verification, embedded actor-name aliases, and multiple named wardrobe presets in a single file (`6.22 MiB` measured for 5 showcase assets vs `47.19 MiB` across 5 pre-encoded `.safetensors` files).
- **Dual-Circuit Smart Cache (`ComfyUI/models/refcast/.cache/`):**
  - *Circuit 1 (`vae/`):* Native VAE latents keyed on media SHA-256, VAE weights/file identity, dtype, dimensions, and preprocessing policy. Survives prompt edits and seed sweeps.
  - *Circuit 2 (`encoder/`):* Lossless typed conditioning trees (`safetensors` + SHA-256 metadata, zero `pickle`) keyed on text-encoder/CLIP file identity + patches + compiled prompt + vision signature. On final `v1.0.0` complete-file SHA-256 validation, post-restart conditioning restoration measured **`0.688 s`** at the external `RefCastModelBridge` node (`1.022 s` internal bridge wall time) with **zero Qwen3-VL forward passes and zero VAE encodes** (earlier v1 prototype medians were `0.190 s` node / `0.278 s` bridge vs `42.445 s` RefPacks).
  - *Storage & Cache Maintenance Disclosure:* The `.cache/` folder stores disposable working latents and conditioning tensors locally (`~272–369 MiB` across multi-run benchmarks), separate from the portable `.refactor.safetensors` bundle. Bounded by LRU `max_cache_gb` (default `16.0` GiB). Model identities in `verified_model_fingerprints.json` assume loaded model files on disk remain immutable; whenever replacing a model checkpoint/VAE/CLIP file or clearing working state, delete `ComfyUI/models/refcast/.cache/` (including `verified_model_fingerprints.json`) or call `SmartCache.clear_all()`.
  - *Performance Scope:* Same-session unchanged reruns rely on ComfyUI's built-in graph cache and tie competitor RefPacks in total wall time; wardrobe switches that edit the prompt still incur one positive Qwen3-VL forward pass unless that prompt+wardrobe combination is already cached.
- **Mix-and-Match Scene Director & Inspector:** Deterministic `<Character n>`, `<Outfit n>`, `<Location n>`, `<Item n>`, `<Style n>`, `<Motion n>`, `<Audio n>` compiler with **Structured H3 Passthrough** (`allow_structured_passthrough`), ambiguity-guarded **Auto Bind Wardrobe** (`auto_bind_wardrobe`), **Voice Timbre Lock** (`(S1) <d>...</d>`), **Pre-Flight Inspector** (`RefCastInspector`, zero CLIP/VAE calls), and **Anchor-Constrained Continuity** (`Anchor A <-> B <-> C`).
- **Explicit Stage Guard (`RefCastStageGuard`):** Opt-in stage-boundary cache/model cleanup (`comfy_auto` default vs `staged_low_vram`). Because `mm.unload_all_models()` is global inside ComfyUI, keep `comfy_auto` as default and use `staged_low_vram` **only at exclusive single-queue execution boundaries**; it **does not reduce peak DiT sampler VRAM** (`~23.8 GiB` during H3 sampling on RTX 3090). When inserting `RefCastStageGuard`, wire downstream `BasicGuider` / `SamplerCustomAdvanced` through its pass-through `conditioning` and `latent` outputs so ComfyUI schedules the guard before sampling.
- **Starter Workflows & `BasicGuider` CFG=1.0 Note:** `examples/01`, `02`, and `04` are complete queue-ready 8-step H3 Turbo graphs using `BasicGuider` (`CFG = 1.0`, positive conditioning only — `negative_prompt` is not applied unless replacing `BasicGuider` with `CFGGuider` at `CFG > 1.0`).
- **Voice Conditioning Disclosure:** Voice Timbre Lock provides reference-guided speaker conditioning verified in testing by acoustic MFCC/spectral similarity and Whisper ASR diagnostics; no biometric speaker-verification model is bundled.

## Starter Workflows & Asset Prerequisites
All starter workflows reside under `examples/` and use portable workspace-relative filenames (no machine-local paths or bundled copyrighted assets):
1. **`examples/01_RefCast_H3_Character_Wardrobe_Swap.json`**: Create an actor bundle via `RefCastActorBuilder` (saved under `ComfyUI/models/refcast/actors/`, e.g. `Elena_Vance_H2H.refactor.safetensors`, or select any `.refactor.safetensors` file you built) and choose `wardrobe_preset`.
2. **`examples/02_RefCast_H3_Anchor_PingPong_InfiniteHost.json`**: Place two user-owned start/end anchor images (e.g., `Anchor_A_Neutral.png` and `Anchor_B_LeanIn.png`, or your own PNGs) in `ComfyUI/input/`, select your actor `.refactor.safetensors` under `ComfyUI/models/refcast/actors/`, and select `minimax_h3_fl2va_pruned_int8_convrot.safetensors` + `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`.
3. **`examples/04_RefCast_Import_Legacy_Pack.json`**: Place any user-owned legacy `.safetensors` pack (`bexplains.refpack`, `bexplains.references`, or compatible `refmod` file) at `ComfyUI/models/refpacks/my_legacy_actor.safetensors` (or point `legacy_pack_path` in `RefCastActorLoader` to your own legacy file). Uses inline `RefCastStageGuard` (`comfy_auto` default) wired cleanly upstream of `BasicGuider` and `SamplerCustomAdvanced`.
4. **`examples/03_RefCast_LTX25_AudioIdentity_Bridge.json`**: Experimental CPU-contract skeleton only (`ltx25` adapter not validated on live GPU).

## Registered Nodes (9)
1. `RefCastActorBuilder` — Save `.refactor.safetensors` bundles with up to 3 named wardrobes, voice ref, location, style, item, and motion.
2. `RefCastActorLoader` — Load `.refactor.safetensors` (or import legacy RefPack/RefMod `.safetensors` safely), switch `wardrobe_preset`, and inspect bundle metadata.
3. `RefCastMergeBundles` — Deterministically combine multiple actor/prop/location bundles with collision-safe IDs and speaker disambiguation.
4. `RefCastInspector` — Pre-flight ordinal & prompt compiler preview (`<Picture i>`, `<Video k>`, `<Audio j>`, warnings) with zero CLIP/VAE execution.
5. `RefCastSceneDirector` — Build immutable `ReferencePlan`, compile prompts, configure keyframes/ping-pong anchors (`A <-> B <-> C`) and preprocessing policy.
6. `RefCastDurationHelper` — Snap durations cleanly to MiniMax H3 `17k+5` (or experimental LTX `8k+1`) latent grids.
7. `RefCastModelBridge` — Execute native MiniMax H3 (or experimental LTX-2.5) conditioning & AV latent construction backed by Dual-Circuit Smart Cache + JSON benchmark telemetry (`model` passed cleanly through output slot 5).
8. `RefCastStageGuard` — Explicit memory/cache boundary guard (`comfy_auto` vs `staged_low_vram`).
9. `RefCastFrameStitcher` — Extract `clean_last_frame` for shot-to-shot continuity or crop trailing LTX guide latents.

## Environment & Installation
- **Tested Python:** Python `3.11.9` and ComfyUI Embedded Python `3.13.11` (Windows).
- **Tested ComfyUI Revision:** Live RTX 3090 validation ran against ComfyUI `b53f77a74e21091cbdebfdf7b85fc80326932646` with MiniMax H3 native nodes; `requires-comfyui >=0.45.0` is an expected minimum range rather than an exhaustive multi-release test guarantee.
- **Dependencies:** Zero extra pip dependencies beyond stock ComfyUI (`torch`, `safetensors`, `Pillow`, `numpy`).
- **Install:** Place `ComfyUI-RefCast` inside `ComfyUI/custom_nodes/` and restart ComfyUI. Starter workflows in `examples/` (`01`, `02`, `04` complete queue-ready H3 graphs; `03` experimental LTX-2.5 skeleton).

## Acknowledgements & Clean-Room Format Compatibility
Inspired by the modular MiniMax H3 reference pack workflow pioneered by [`BExplains/ComfyUI-RefPacks`](https://github.com/BExplains/ComfyUI-RefPacks) and [`BExplains/ComfyUI-MiniMax-H3-RefPacks`](https://github.com/BExplains/ComfyUI-MiniMax-H3-RefPacks) (MIT); `ComfyUI-RefCast` is an independent, from-scratch clean-room MIT implementation sharing zero source code.
Architecturally, RefCast replaces model-bound pre-encoded latent packs with normalized 8-bit PNG + uncompressed PCM `.refactor.safetensors` actor containers (lossless for 8-bit RGB images and PCM audio), adds a local Dual-Circuit VAE + Qwen3-VL conditioning cache, supports combined `FL2VA` start/end keyframes + Voice Timbre Lock, and includes read-only legacy `.safetensors` (`bexplains_refpack` / `bexplains_references`) import for friction-free migration.

## License
MIT — see [`LICENSE`](./LICENSE).
