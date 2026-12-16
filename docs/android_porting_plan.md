# WePocketModel (WePM 1.0, 2B) Native Android ARM64 Porting Plan

**Target Device:** OnePlus Nord CE 4 (Snapdragon 7 Gen 3, ARM64-v8a, Android 16)  
**Target Toolchain:** C++17, CMake 3.20+, Android NDK `28.2.13676358`, `android-29`+  
**Baseline Model:** `tencent/WePocketModel1.0-2B-GGUF` (rev `dd02becf4693e72155bcf1a7274c3f08b3feedbe`)  
**Pinned Backend:** `llama.cpp` commit `37b0f9c36ae910c5a445b3934e840084ebc9b132`

---

## Phase 0: Audit & Baseline Setup (In Progress)
1. Clone `Tencent/WePocketModel` (`ea7ab2b080c32b3caf2d8b9de8b42a24123a9e66`) and preserve unchanged.
2. Document full architecture in `docs/model_architecture_audit.md`.
3. Download official 2B GGUF bundle (`language-Q4_K_M.gguf`, `multimodal-BF16.gguf`, `tokenizer.json`, metadata, `runtime_sources/`) outside Git and verify SHA-256 checksums.
4. Run Linux reference inference (`infer_cpu.py`) across all 7 tasks and save inputs/outputs in `tests/reference/`.
5. Cross-compile `wepm_gguf` + `llama.cpp` for Android `arm64-v8a` (verified).

## Phase 1: Native C++17 Language & Task-Slot Core (Milestone 1)
1. **`native/common/`**: Error handling (`Status`), thread-safe cancellation token, memory-mapped GGUF reader (`gguf_open`, tensor lookup, BF16->F32 & Q4_K/Q6_K row dequantization via `ggml`), logging, JSON helpers.
2. **`native/tokenizer/`**: Native BPE tokenizer loading `tokenizer.json` (or `llama_vocab` from `language-Q4_K_M.gguf` — verify parity with `tokenizer.json`) + ChatML/Qwen3.5 template formatter (`<|im_start|>...<|im_end|>`).
3. **`native/gguf_backend/`**: Wrap pinned `llama.cpp` with `wepm_eval`-style 4D `[sequence, height, width, temporal]` M-RoPE evaluation, plus `token_embd.weight` row extraction.
4. **`native/language/`**: Autoregressive generation loop, streaming token callback, greedy/top-k/top-p sampling, cancellation, KV/recurrent cache reset.
5. **`native/embedding/` & `native/decision/`**:
   - Port `embedding_slot`, `embedding_head` matmul, MRL slicing, and FP32 L2 normalization.
   - Port `decision_protocol` (`choice`, `score`, `noul` JSON parser + deterministic prompt renderer), `decision_slot`, `decision_head` matmul, softmax, and structured JSON output.
6. **Milestone 1 Verification:** Native Linux C++ CLI + Android `arm64-v8a` binary running text generation, text embedding, and text decision against `tests/reference/`.

## Phase 2: Native C++17 Vision, Image Processor, & MGVB (Milestone 2)
1. **`native/image_processor/`**: Decode JPEG/PNG/WebP (`stb_image` / Android `ImageDecoder`), `prepare_model_image` (BICUBIC downscale `max_long_edge=1500` + aspect-ratio white padding), Qwen2VL smart resize & patchification (`patch=16, temporal=2, merge=2`), normalize `[-1, 1]`.
2. **`native/vision/` & `native/multimodal_projector/`**: Implement `Qwen3_5VisionModel` (24-layer ViT + 3D Conv patch embed + 2D interpolated pos embed + 2D RoPE + spatial merger) in `ggml` using `multimodal-BF16.gguf` (`model.visual.*`).
3. **`native/mgvb/`**: Port `partition_spatial_grid`, `cell_edges`, global multi-head cross-attention, region/fine segment pooling, residual adapters, and granularity/position decoration (`unimodel.mgvb.*`).
4. **Milestone 2 Verification:** Full multimodal VQA, OCR, image embedding, cross-modal retrieval, and multimodal decision verified against `tests/reference/`.

## Phase 3: JNI API, Optimization, & Device Benchmarking
1. **`native/jni/`**: Implement thread-safe JNI bindings (`nativeInitialize`, `nativeGenerate`, `nativeEmbedText`, `nativeEmbedImage`, `nativeDecision`, `nativeCancel`, `nativeGetStatus`, `nativeUnload`) with progress & streaming callbacks.
2. **ARM64 Optimization:** Enable `DOTPROD` / `FP16` / `I8MM` / `GGML_CPU_ALL_VARIANTS` for Snapdragon 7 Gen 3, tune thread count (big cores vs all cores), mmap, and KV cache.
3. **Device Testing & Packaging:** Run full automated test suite + thermal/memory/latency benchmarks on OnePlus Nord CE 4; finalize `packaging/` manifest and `docs/`.
