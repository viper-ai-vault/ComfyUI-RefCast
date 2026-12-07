# ComfyUI Native Contracts (`MiniMax H3` & `LTX-2.5`)

Verified Read-Only against standard ComfyUI layout:
- `ComfyUI/comfy_extras/nodes_minimax_h3.py`
- `ComfyUI/comfy/text_encoders/minimax.py`
- `ComfyUI/comfy/ldm/minimax/model.py`
- `ComfyUI/comfy_extras/nodes_lt.py`
- `ComfyUI/comfy_extras/nodes_lt_audio.py`

---

## 1. MiniMax H3 Contracts

### Temporal & Spatial Grids
- **Canvas multiple (`CANVAS_MULTIPLE`):** `32` pixels (`width % 32 == 0`, `height % 32 == 0`). Standard 16:9 native targets: `1344x768`, `1024x576`, `864x480` (`<= 768 * 1344` max area for ref video canvas).
- **Frame rate (`FPS`):** `24`.
- **Video frame grid (`align_frame_count`):** `n >= 5` snapped **upward** to `17k + 5` (`5, 22, 39, 56, 73, 90, 107, 124, 141, 158, 175, 192...`).
  - `124 frames` = `5.167s` @ 24fps (`k=7`)
  - `192 frames` = `8.000s` @ 24fps (`k=11`)
- **Video latent temporal tokens (`video_latent_t`):**
  `2` if `frame_count <= 5` else `((frame_count - 5) // 17) * 5 + 2` (for `192f`: `((192 - 5)//17)*5 + 2 = 57` latent frames).
- **Audio latent length (`AUDIO_LATENT_FPS = 40`):** `round((frame_count / 24) * 40)` (`320` for `192f`).
- **AV Latent Structure (`NestedTensor`):**
  - `samples = comfy.nested_tensor.NestedTensor((video, audio))`
  - `video`: `[B, 24, latent_t, height // 16, width // 16]`
  - `audio`: `[B, 32, 2, audio_t]`
  - Reference audio encoding (`_encode_ref_audio`): resamples to `getattr(audio_vae, "audio_sample_rate", 32000)`, calls `audio_vae.encode(waveform[:1].movedim(1, -1))` returning `[1, 32, 2, ref_audio_t]`.

### Qwen3-VL-32B Presentation (`comfy/text_encoders/minimax.py`)
- Truncated Qwen3-VL-32B (50 LM layers, `hidden_size = 5120`, no final layer norm).
- Special tokens (`MINIMAX_EXTRA_TOKENS`):
  `VISION_START = 151652`, `VISION_END = 151653`,
  `{"<d>": 151669, "</d>": 151670, "<|cutoff|>": 151671, "<|lyrics_start|>": 151672, "<|lyrics_end|>": 151673, "<|caption_start|>": 151674, "<|caption_end|>": 151675}`.
- `clip.tokenize(prompt, minimax_ref_items=ref_items)` emits 1-based tags per modality in fixed presentation order:
  - `image` -> `"<Picture i>: "` + `<vision>` (returns `"minimax_token_tags"` where vision tokens are tag `0` and text tokens tag `1`).
  - `audio` -> `"<Audio j>: "` (never enters Qwen vision encoder).
  - `video` -> `"<Video k>: "` + per-2-frame block `"<T.T seconds>"` + `<vision(minimax_video_block=True)>` (sampled at `2 fps`, `FPS // 2 = 12`).
- `clip.encode_from_tokens_scheduled(tokens)` returns standard ComfyUI conditioning list `[[cond_tensor, cond_dict]]`.

### Combined Keyframes + References Packing (`comfy/ldm/minimax/model.py`)
- `PackedLayout.__init__(..., keyframes=None, refs=None)` explicitly supports **both** `minimax_refs` AND `minimax_keyframes` in the **same conditioning dict**!
  - `refs` are packed after `text` (`cursor` advances by each ref block's `_ref_t_span`).
  - `keyframes` start at `cond_t = cursor + FRAME_RESCALE * kf["resolved_frame_index"]` (e.g. `frame 0` for `first_frame` and `frame_count - 1` for `last_frame`, plus optional `audio_latent`).
- **Critical template/prompt gotchas addressed natively:**
  1. `ref_image_size = "max"` uses `REF_IMAGE_SHORT_EDGE = 2048` instead of `"match"` blurring small actor portraits when target canvas is smaller or aspect-mismatched.
  2. When combining `first_frame` / `last_frame` vision items BEFORE `minimax_ref_items`, Qwen picture ordinals shift (`<Picture 1>`, `<Picture 2>` for anchors vs actor refs), OR keyframes can be attached cleanly via `minimax_keyframes` latents while keeping `<Picture 1..M>` unambiguous for refs unless visual VLM anchoring is requested.
  3. Reference audio must NOT repeat spoken words from the reference audio prompt unless desired — wrap active speaker lines in `<d>...</d>` with `(S1)/(S2)` timbre locks and `subject_definitions` anchors.

---

## 2. LTX-2 / LTX-2.5 Contracts (`nodes_lt.py`, `nodes_lt_audio.py`)

- **Frame Grid:** `8k + 1` frames (`9, 17, ..., 121, 129, ..., 193`), spatial multiple `32` (`latent [B, 128, ((length - 1)//8) + 1, H//32, W//32]`, `downscale_ratio_spacial = 32`).
- **Frame Guides (`LTXVAddGuide`):**
  - Encodes `image[:((N-1)//8)*8 + 1]` with center-crop bilinear scaling; handles causal first-frame asymmetry automatically (`append_keyframe` appends `keyframe_idxs` and `guide_attention_entries` to both `positive` & `negative`, keeping spatial `pixel_mask` / `strength`).
- **Audio Identity Reference (`LTXVReferenceAudio`):**
  - Resamples `reference_audio` to `getattr(audio_vae, "audio_sample_rate", 44100)`, encodes via `audio_vae.encode(waveform.movedim(1, -1))` `[b, c, t, f]`, reshapes `.permute(0, 2, 1, 3).reshape(b, t, c * f)` -> `{"tokens": ref_tokens}` on both `positive` & `negative` (`ref_audio`), optionally patching `post_cfg_function` with `identity_guidance_scale`.
- **Joint AV Latent (`LTXVConcatAVLatent` / `LTXVSeparateAVLatent`):**
  - Combines LTX video latent + `LTXVEmptyLatentAudio` via `comfy.nested_tensor.NestedTensor((video_samples, audio_samples))` with matching `noise_mask`.

---

## 3. Memory & Stage Isolation (`comfy.model_management`)
- Stock ComfyUI caches loaded weights inside VRAM (`loaded_models()`). Between heavy stages (`Qwen3-VL 32B` -> `MiniMax H3 DiT` -> `Video/Audio VAE decode`), leaving unused caches resident can trigger decoder throttling near 0 MB free VRAM.
- Safe cooperative stage guard calls `comfy.model_management.soft_empty_cache()` / `unload_all_models()` ONLY at explicit stage boundaries (NEVER blindly clearing AIMDO allocators mid-sampling step).
