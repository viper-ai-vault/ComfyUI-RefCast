# ComfyUI-RefCast (MIT)

Pack a character's **face portrait, voice clip (WAV/MP3), default location, and up to 3 outfits** into **one portable `.refactor.safetensors` file** — so you can keep one AI actor consistent across multiple **MiniMax H3** shots without re-wiring cables every time.

Zero training, zero extra Python `pip` installs.

[![Watch Full Walkthrough on YouTube](https://img.youtube.com/vi/nkJWIeCpG4Q/maxresdefault.jpg)](https://youtu.be/nkJWIeCpG4Q)

---

## Quick Start (3 Steps)

### Step 1 — Install
Put the `ComfyUI-RefCast` folder inside `ComfyUI/custom_nodes/` and restart ComfyUI.  
All 9 `RefCast` nodes appear automatically (uses stock ComfyUI packages only: `torch`, `safetensors`, `Pillow`, `numpy`).

### Step 2 — Create Your Own Actor (`examples/00_RefCast_Create_Actor_CPU.json`)
You only need to do this **once per character**, and it runs in **under 1 second on CPU** (no GPU needed):
1. Open **`examples/00_RefCast_Create_Actor_CPU.json`** in ComfyUI.
2. All `Load Image` and `Load Audio` nodes are **already wired into `RefCast Actor Builder`**:
   - **Required:** Load a face portrait (`#2`) and at least Wardrobe 1 (`#3`) or a default Location (`#6`).
   - **Optional:** Select nodes `#4` (Wardrobe 2), `#5` (Wardrobe 3), or `#7` (Voice 5–7s WAV/MP3) and press **`Ctrl+B`** to un-bypass them.
3. Type a character name in `actor_name` (for example `My_Actor`), set `wardrobe_1_name`..`wardrobe_3_name` (keep `overwrite = false` so you never accidentally overwrite a finished actor), and click **Run**.
4. Your portable actor file is saved to:
   `ComfyUI/models/refcast/actors/My_Actor.refactor.safetensors`

### Step 3 — Generate Videos & Swap Outfits (`examples/01_RefCast_H3_Character_Wardrobe_Swap.json`)
1. Open **`examples/01_RefCast_H3_Character_Wardrobe_Swap.json`** and press **`R`** in ComfyUI so the dropdown picks up your new actor file.
2. In **`RefCast Actor Loader`** (green node), select your `actor_file` and choose a `wardrobe_preset`.
3. In **`RefCast Scene Director`** (amber node), write your shot prompt using simple tags:
   - `<Character 1>` — your actor's face portrait
   - `<Outfit 1>` — the selected `wardrobe_preset`
   - `<Location 1>` — your actor's default background (or `<Location 2>` if you plug in `extra_location_image`)
   - `(S1) <d>Your spoken dialogue here.</d>` — locked voice delivery for speaker 1
4. Click **Run** — switch `wardrobe_preset` anytime in 2 clicks without touching a single cable.

#### Put Your Actor in Any Scene (Without Rebuilding `.refactor`)
- **Prompt-only role or location change:** Use `<Character 1>` without `<Outfit 1>` / `<Location 1>`, and set `auto_bind_wardrobe = false` + `filter_unused_refs = true` in `RefCast Scene Director` — RefCast locks face & voice while letting MiniMax H3 place your actor in any new outfit or role from text alone.
- **On-the-fly image override:** Plug any new `Load Image` directly into `extra_location_image` (`<Location 2>`), `extra_item_image`, or `extra_style_image` on `RefCast Scene Director` — unused bundled references are pruned automatically.
- **Multi-actor / prop scenes:** Chain up to 4 actor or location bundles per `RefCastMergeBundles` node with automatic `(S1)/(S2)` speaker separation.

---

## Ready-to-Open Example Workflows (`examples/`)

| Workflow File | What It Does | Model / Mode |
|---|---|---|
| [`00_RefCast_Create_Actor_CPU.json`](./examples/00_RefCast_Create_Actor_CPU.json) | Build your own `.refactor.safetensors` actor from face, 1–3 outfits, background & voice | **CPU only (< 1s, no GPU/models needed)** |
| [`01_RefCast_H3_Character_Wardrobe_Swap.json`](./examples/01_RefCast_H3_Character_Wardrobe_Swap.json) | Load an actor file, switch outfits, preview on CPU, and render H3 video with Smart Cache | MiniMax H3 Ref2VA (8-step Turbo) |
| [`02_RefCast_H3_Anchor_PingPong_InfiniteHost.json`](./examples/02_RefCast_H3_Anchor_PingPong_InfiniteHost.json) | Start + end frame continuity (`Anchor A <-> B <-> C`) with `RefCast Frame Stitcher` | MiniMax H3 FL2VA (8-step Turbo) |
| [`04_RefCast_Import_Legacy_Pack.json`](./examples/04_RefCast_Import_Legacy_Pack.json) | Load existing `RefPack` / `RefMod` `.safetensors` packs safely without modifying source files | MiniMax H3 Ref2VA + `StageGuard` |
| [`03_RefCast_LTX25_AudioIdentity_Bridge.json`](./examples/03_RefCast_LTX25_AudioIdentity_Bridge.json) | Experimental LTX-2.5 wiring & frame-grid check (`8k+1`) | **CPU contract skeleton only** |

### Required Models for MiniMax H3 Workflows (`01`, `02`, `04`)
*(Not required for building or inspecting actors in `00`)*

| ComfyUI Node | Exact Folder inside `ComfyUI/models/` | Filename Used in Starter Workflows |
|---|---|---|
| `Load Diffusion Model` (Ref2VA, wf `01`/`04`) | `models/diffusion_models/` | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` |
| `Load Diffusion Model` (FL2VA, wf `02`) | `models/diffusion_models/` | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` |
| `Load LoRA` (Ref2V / FL2V) | `models/loras/` | `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` / `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` |
| `Load CLIP` (`type: minimax`) | `models/text_encoders/` | `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` |
| `Load VAE` (Video) | `models/vae/` | `minimax_h3_video_vae_int8_convrot.safetensors` |
| `Load VAE` (Audio) | `models/vae/` | `minimax_h3_audio_vae_fp32.safetensors` |

---

## Model Support Scope & Honest Engineering Notes

> **Model Support Scope (Read First)**
> - **MiniMax H3 (`minimax_h3` adapter):** **GPU-validated** on RTX 3090 (`Ref2VA` + `FL2VA`, 8-step turbo LoRA, 864x480 & 1344x768 @ 24 fps, `17k+5` frame grid).
> - **LTX-2.5 (`ltx25` adapter):** **EXPERIMENTAL / CPU-contract-tested only.** LTX-2.5 weights were not present on the validation workstation, no live GPU generation was run for LTX-2.5, and LTX-2.5 does *not* provide H3-equivalent semantic multi-concept Mix-and-Match conditioning (it enforces temporal `LTXVAddGuide` + single `LTXVReferenceAudio` boundaries).

### Architecture & Tradeoffs
- **Compact Portable Actor Containers (`.refactor.safetensors`):** Stores normalized 8-bit PNG images (lossless for 8-bit RGB sources; float32 ComfyUI tensors quantized to 8-bit sRGB) + uncompressed PCM audio with SHA-256 verification, embedded actor-name aliases, and multiple named wardrobe presets in a single file (`6.22–9.0 MiB` / `6.5–9.4 MB` depending on bundled outfits/plates, vs `47.19 MiB` across 5 pre-encoded `.safetensors` files).
- **Dual-Circuit Smart Cache (`ComfyUI/models/refcast/.cache/`):**
  - *Circuit 1 (`vae/`):* Native VAE latents keyed on media SHA-256, VAE weights/file identity, dtype, dimensions, and preprocessing policy. Survives prompt edits and seed sweeps.
  - *Circuit 2 (`encoder/`):* Lossless typed conditioning trees (`safetensors` + SHA-256 metadata, zero `pickle`) keyed on text-encoder/CLIP file identity + patches + compiled prompt + vision signature. Post-restart conditioning restoration measured **`0.688 s`** at `RefCastModelBridge` (`1.022 s` internal bridge wall time; `0.28 s` warm encoder cache hit) with **zero Qwen3-VL forward passes and zero VAE encodes** (vs `42.445 s` cold re-encode).
  - *Storage & Cache Maintenance:* `.cache/` stores disposable working latents and conditioning tensors (`~272–369 MiB` across multi-run benchmarks), bounded by LRU `max_cache_gb` (default `16.0` GiB). Whenever replacing a model checkpoint/VAE/CLIP file, clear `ComfyUI/models/refcast/.cache/`.
  - *Performance Scope:* Same-session unchanged reruns rely on ComfyUI's built-in graph cache; diffusion inside the sampler remains an honest hardware tie (`~143s` at 480p on RTX 3090).
- **Mix-and-Match Scene Director & Inspector:** Deterministic `<Character n>`, `<Outfit n>`, `<Location n>`, `<Item n>`, `<Style n>`, `<Motion n>`, `<Audio n>` compiler with **Auto Bind Wardrobe**, **Filter Unused Refs** (`filter_unused_refs`), **Voice Timbre Lock** (`(S1) <d>...</d>` + Echo Guard), **Pre-Flight Diagnostics** (`RefCastInspector` on pure CPU), and **Anchor Ping-Pong Continuity** (`Anchor A <-> B <-> C`).
- **Explicit Stage Guard (`RefCastStageGuard`):** Default `comfy_auto` works alongside standard ComfyUI `--lowvram` / block-swap. `staged_low_vram` unloads CLIP between encoding and sampling on single-queue runs (it does not shrink the peak DiT sampler allocation during denoising).
- **`BasicGuider` CFG=1.0 Note:** `examples/01`, `02`, and `04` use `BasicGuider` (`CFG = 1.0`, positive conditioning only — `negative_prompt` applies if switching to `CFGGuider` at `CFG > 1.0`).
- **Voice Conditioning Disclosure:** Voice Timbre Lock provides reference-guided speaker conditioning; no biometric speaker-verification model is bundled.

## Registered Nodes (9)
1. `RefCastActorBuilder` — Save `.refactor.safetensors` actor files on CPU with up to 3 named wardrobes, voice ref, location, style, item, and motion.
2. `RefCastActorLoader` — Load `.refactor.safetensors` (or import existing RefPack/RefMod `.safetensors` safely with 0-byte source mutation), switch `wardrobe_preset`, and preview assets.
3. `RefCastMergeBundles` — Combine multiple actors/props/locations with collision-safe IDs and `(S1)/(S2)` speaker labels.
4. `RefCastInspector` — Pre-flight ordinal, tag & prompt compiler preview on pure CPU.
5. `RefCastSceneDirector` — Build `ReferencePlan`, compile prompts, configure keyframes/ping-pong anchors (`A <-> B <-> C`), and filter unused refs.
6. `RefCastDurationHelper` — Snap seconds cleanly to MiniMax H3 `17k+5` (or experimental LTX `8k+1`) valid frame counts.
7. `RefCastModelBridge` — Execute native MiniMax H3 conditioning & AV latent assembly backed by Dual-Circuit Smart Cache + telemetry JSON.
8. `RefCastStageGuard` — Explicit boundary cache/model unload guard (`comfy_auto` vs `staged_low_vram`).
9. `RefCastFrameStitcher` — Extract `clean_last_frame` for shot-to-shot continuity or crop trailing LTX guide latents.

## Environment & Installation
- **Tested Python:** Python `3.11.9` and ComfyUI Embedded Python `3.13.11` (Windows).
- **Dependencies:** Zero extra `pip` packages beyond stock ComfyUI (`torch`, `safetensors`, `Pillow`, `numpy`).

## Acknowledgements & Clean-Room Format Compatibility
Conceptually inspired by [`BExplains/ComfyUI-RefPacks`](https://github.com/BExplains/ComfyUI-RefPacks) and [`BExplains/ComfyUI-MiniMax-H3-RefPacks`](https://github.com/BExplains/ComfyUI-MiniMax-H3-RefPacks) (MIT); `ComfyUI-RefCast` is an independent from-scratch clean-room MIT implementation sharing zero source code.

## License
MIT — see [`LICENSE`](./LICENSE).
