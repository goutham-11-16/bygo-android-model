# WePocketModel (WePM 1.0, 2B) Architecture & Porting Audit

**Date:** 2026-12-16  
**Upstream Repository:** `https://github.com/Tencent/WePocketModel`  
**Upstream Commit:** `ea7ab2b080c32b3caf2d8b9de8b42a24123a9e66`  
**GGUF Bundle:** `tencent/WePocketModel1.0-2B-GGUF` (HF revision `dd02becf4693e72155bcf1a7274c3f08b3feedbe`)  
**MLX Reference:** `tencent/WePocketModel1.0-2B-MLX` (HF revision `e414eab36749b8a8592e6a5122d0f26a4585af9f`)  
**Pinned `llama.cpp` Commit:** `37b0f9c36ae910c5a445b3934e840084ebc9b132`

---

## 1. High-Level Architecture (`task_slots_v1`)

WePocketModel 1.0 (2B) is a unified multimodal model (`unimodel_architecture: "task_slots_v1"`) built on **Qwen3.5 (`Qwen3_5ForConditionalGeneration`)** with:
1. **Language Backbone:** Hybrid Gated DeltaNet (`linear_attention`) + Full Attention (`full_attention`) transformer (24 layers, `hidden_size=2048`, `vocab_size=248320`, tied word embeddings).
2. **Vision Encoder:** `Qwen3_5VisionModel` (24-layer ViT, `hidden_size=1024`, `out_hidden_size=2048`, `patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`).
3. **MGVB (Multi-Granularity Visual Bottleneck):** Compresses visual token sequences > 512 tokens into a fixed 512-token bank (8 global + 64 region + 440 fine tokens) conditioned on a text prompt query.
4. **Task Slots & Heads:**
   - **Generation (`generate`):** Slotless autoregressive decoding over `lm_head` (tied to `token_embd.weight`).
   - **Embedding (`embed`):** Appends a learned `embedding_slot` vector at the end of the sequence, reads the last hidden state `h_E`, projects via `unimodel.embedding_head.weight` (`2048 x 2048`), and L2-normalizes at Matryoshka (MRL) dimensions `[64, 128, 256, 512, 1024, 2048]`.
   - **Decision (`decision`):** Appends a learned `decision_slot` vector at the end of the sequence, reads `h_J`, projects via `unimodel.decision_head.output.weight` (`256 x 2048`, padded to multiple of 128 for `max_candidates=255`), slices `[:count]`, and applies `softmax` to produce `choice`, `score`, or `noul` (binary) probabilities.

Total source parameters: `2,232,948,032` (`1,881,825,088` in language GGUF + `351,122,944` in `multimodal-BF16.gguf`).

---

## 2. Language Backbone (`qwen3_5_text`)

From `config.json`:
- **Layers:** `24` (`num_hidden_layers: 24`)
- **Layer pattern (`full_attention_interval: 4`):** 3x `linear_attention` followed by 1x `full_attention`, repeated 6 times.
- **Hidden / MLP:** `hidden_size: 2048`, `intermediate_size: 6144`, `hidden_act: "silu"`, `rms_norm_eps: 1e-6`, `tie_word_embeddings: true`.
- **Full Attention:** `num_attention_heads: 8`, `num_key_value_heads: 2` (GQA 4:1), `head_dim: 256`, `attn_output_gate: true`, `attention_bias: false`.
- **Linear Attention (Gated DeltaNet):** `linear_conv_kernel_dim: 4`, `linear_key_head_dim: 128`, `linear_num_key_heads: 16`, `linear_num_value_heads: 16`, `linear_value_head_dim: 128`, `mamba_ssm_dtype: "float32"`.
- **RoPE / M-RoPE:** `rope_theta: 10000000`, `partial_rotary_factor: 0.25`, `mrope_interleaved: true`, `mrope_section: [11, 11, 10]`.
- **GGUF Position Layout (`bundle.json`):** `sequence,height,width,temporal; rope.section_order=zyxt` (note: Python `runtime.py` computes `[sequence, temporal, height, width]` and `gguf_runtime.py` permutes `[0, 2, 3, 1]` before calling `wepm_eval`).
- **Vocabulary:** `vocab_size: 248320`, `eos_token_id: 248046` (and `248044` in `text_config`), `pad_token_id: 248044`, `vision_start_token_id: 248053`, `vision_end_token_id: 248054`, `image_token_id: 248056`, `video_token_id: 248057`.

---

## 3. Vision Encoder (`Qwen3_5VisionModel`) & Image Preprocessing

### Image Preprocessing (`image_geometry.py` + `processor_config.json`)
1. Decode image and convert to `RGB`.
2. `prepare_model_image(max_long_edge=1500)`:
   - Downscale with `BICUBIC` if `max(w, h) > 1500` so `round(w * scale), round(h * scale)`.
   - Pad right/bottom with white (`255, 255, 255`) so aspect ratio satisfies `w >= ceil(h / 200)` and `h >= ceil(w / 200)`.
3. `Qwen2VLImageProcessorFast` (`processor_config.json`):
   - `patch_size: 16`, `temporal_patch_size: 2`, `merge_size: 2`.
   - `shortest_edge: 65536`, `longest_edge: 2250000` (pixel area bounds, smart-resize to multiples of `patch_size * merge_size = 32`).
   - `rescale_factor: 1/255` (`0.00392156862745098`), `image_mean: [0.5, 0.5, 0.5]`, `image_std: [0.5, 0.5, 0.5]` (maps `[0, 255]` -> `[-1.0, 1.0]`).
   - `data_format: channels_first`.

### Vision Encoder (`vision_config`)
- **Depth:** 24 ViT blocks, `hidden_size: 1024`, `intermediate_size: 4096`, `num_heads: 16` (`head_dim=64`), `hidden_act: "gelu_pytorch_tanh"`.
- **Patch Embed:** 3D conv (`in_channels=3`, `temporal_patch_size=2`, `patch_size=16`, `hidden_size=1024`).
- **Positional Embeddings:** `num_position_embeddings: 2304` (48x48 learned 2D grid with bilinear interpolation) + 2D vision RoPE.
- **Spatial Merger (Multimodal Projector):** `spatial_merge_size: 2` (2x2 spatial patch merge -> `1024 * 4 = 4096` -> MLP -> `out_hidden_size: 2048`).
- **Weights Location:** Stored in `multimodal-BF16.gguf` under `model.visual.*` (BF16).

---

## 4. MGVB (`MultiGranularityVisualBottleneck`, `mgvb.py` & `mgvb_utils.py`)

- **Parameters (`config.json`):** `adapter_dim=512`, `token_budget=512`, `global_tokens=8`, `region_tokens=64`, `num_global_heads=8` (`fine_tokens = 512 - 8 - 64 = 440`).
- **Bypass Rule:** If `native_visual_tokens = T * (H/2) * (W/2) <= 512`, MGVB is bypassed (`native` embeddings and `native_visual_positions` are used directly).
- **Compression (`native_visual_tokens > 512`):**
  1. **Text Query:** Mean + last non-special prompt token embedding (`[2 * 2048]`) projected via `query_proj` (`4096 -> 512`), or `null_query` if no non-special text tokens exist.
  2. **Input Adapter:** `input_proj(input_norm(native))` (`2048 -> 512`).
  3. **Global Branch (8 tokens):** Multi-head cross-attention (`8` heads, `head_dim=64`) with `global_queries + global_query_condition(query)`, `global_key`, `global_value`, averaged head attention weights on `native`, plus `_AdapterResidual` (`LayerNorm -> Linear(512, 1024) -> GELU -> Linear(1024, 2048)`).
  4. **Region Branch (64 tokens):** `partition_spatial_grid(T, H/2, W/2, 64)` with `halo=1`, segment-wise softmax attention scoring (`tanh(value + query + position) -> score`), weighted pool of `native` and `adapter`, plus `region_residual`.
  5. **Fine Branch (440 tokens):** `partition_spatial_grid(T, H/2, W/2, 440)` with `halo=0`, segment-wise softmax pooling, plus `fine_residual`.
  6. **Decoration:** Adds `granularity_embedding` (`0=global, 1=region, 2=fine`) and `output_position(normalized_pos_4d)`.
- **Weights Location:** Stored in `multimodal-BF16.gguf` under `unimodel.mgvb.*` (BF16).

---

## 5. Task Slots, Embedding Head, and Decision Head

- **Slot Token:** Uses `pad_token_id` (`248044`) appended at sequence end; its input embedding is replaced by:
  - `unimodel.slot_pooler.embedding_slot` (`[2048]`) for `embed`.
  - `unimodel.slot_pooler.decision_slot` (`[2048]`) for `decision`.
- **Embedding Head:**
  - Last hidden state `h_E` (`[2048]`) -> `F.linear(h_E, unimodel.embedding_head.weight)` (`[2048, 2048]`) -> slice `[:dim]` for `dim in {64, 128, 256, 512, 1024, 2048}` -> L2 normalize in FP32.
- **Decision Head (`systemone_visible_v1`, `direct`):**
  - Renders `DecisionInput` (`choice`, `score`, `noul`) into deterministic prompt text (`decision_protocol.py`).
  - Last hidden state `h_J` (`[2048]`) -> `F.linear(h_J, unimodel.decision_head.output.weight)` (`[256, 2048]`) -> slice `[:candidate_count]` -> `softmax` in FP32.
- **Weights Location:** Stored in `multimodal-BF16.gguf` (BF16).

---

## 6. Tokenizer & Chat Template

- **Tokenizer:** `tokenizer.json` (19.06 MB, BPE, `vocab_size=248320`, Qwen2/Qwen3.5 style).
- **Chat Template (`chat_template.jinja`):**
  - Uses `<|im_start|>role\n...<|im_end|>\n`.
  - Images render as `<|vision_start|><|image_pad|><|vision_end|>` (expanded to `min(native_visual_tokens, 512)` `<|image_pad|>` tokens).
  - Generation appends `<|im_start|>assistant\n` (`add_generation_prompt=True`); embedding and decision do not (`add_generation_prompt=False`).

---

## 7. GGUF vs MLX Comparison

| Aspect | `WePocketModel1.0-2B-GGUF` | `WePocketModel1.0-2B-MLX` |
| --- | --- | --- |
| Format | `wepm-gguf-release-v1` (`language-Q4_K_M.gguf` + `multimodal-BF16.gguf`) | `wepm-mlx-1` (2 BF16 safetensors shards + `task_modules.safetensors`) |
| Language Precision | Q4_K_M (Q4_K / Q6_K / F32, 1.27 GB) or BF16 (3.78 GB) | BF16 (`bfloat16`) |
| RMSNorm Weights | Standard `llama.cpp` GGUF | Baked `+1` (`norm_weights: "baked"`) |
| `conv1d` / `Conv3d` Layout | Standard GGUF / PyTorch NCHW-NCDHW | Transposed `[out, k, 1]` and `NDHWC` |
| Android Compatibility | **Primary baseline** (`llama.cpp` ARM64 + NEON) | Apple Silicon only (not directly loadable by `llama.cpp`) |

---

## 8. Existing Native C++ vs Python Gap

Tencent's `inference/native/wepm_gguf.cpp` (114 lines) only wraps `llama.cpp` for **language backbone evaluation** (`wepm_load`, `wepm_eval`, `wepm_free`). The following components currently rely on Python/PyTorch in `gguf_runtime.py` and **must be ported to native C++17** for Python-free Android inference:
1. Tokenizer (`tokenizer.json` BPE + chat template formatting).
2. `token_embd.weight` row lookup/dequantization from `language-Q4_K_M.gguf`.
3. Image decoding (`stb_image` / Android Bitmap), bicubic resize + aspect-ratio padding (`image_geometry.py`), and Qwen2VL normalization/patching.
4. `Qwen3_5VisionModel` + spatial merger (from `multimodal-BF16.gguf`).
5. `MultiGranularityVisualBottleneck` (MGVB) + spatial partitioning (`mgvb.py`, `mgvb_utils.py`).
6. M-RoPE 4D position index builder (`rope_utils.py`).
7. Embedding slot/head & L2 normalization; Decision protocol parser/renderer, slot/head, softmax, and JSON output.
8. Thread-safe JNI wrapper, cancellation, and streaming callback.
