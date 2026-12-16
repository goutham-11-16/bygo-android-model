# `byGo Engine` Native C++17 Runtime Architecture (`native/`)

`byGo Engine` (Project: **byGo Android Model**, namespace `bygo` / `wepm`) eliminates Python/PyTorch completely and compiles to `libbygo_model.so` and `libwepm_jni.so` (plus `wepm_cli_test`, `wepm_session_test`, and `wepm_search_test` executables).

## Module Layout
- `native/common/`:
  - `wepm_status.h`: `ErrorCode`, `Status`, thread-safe `CancelToken`, `LogCallback`.
  - `wepm_gguf_io.{h,cpp}`: `mmap`-backed `GgufTensorStore` using `gguf_init_from_file` and `ggml_get_type_traits()->to_float` for on-demand row dequantization (`token_embd.weight`) and BF16->F32 loading.
  - `wepm_session.{h,cpp}`: Thread-safe `WePMSession` managing lifecycle (`UNINITIALIZED`, `LOADING`, `READY`, `BUSY`, `ERROR`), cancellation, and JSON responses.
- `native/gguf_backend/`: Wraps pinned `llama.cpp` (`37b0f9c36ae910c5a445b3934e840084ebc9b132`) with 4D `[sequence, height, width, temporal]` M-RoPE `eval()` and `lookup_embeddings()`.
- `native/tokenizer/`: `llama_vocab` BPE tokenization (`parse_special=true`) + Qwen3.5 ChatML template formatting.
- `native/language/`: Autoregressive greedy generation loop, TTFT/total timing, streaming callback, and `CancelToken` checks.
- `native/image_processor/`: `stb_image` decoding (JPEG/PNG/BMP/TGA), `prepare_model_image` (Keys bicubic `a=-0.5` downscale + aspect padding), Qwen2VL `smart_resize` (`factor=32`), `[-1, 1]` normalization, and `[N, 1536]` patchification.
- `native/vision/` & `native/multimodal_projector/`: 24-layer `Qwen3_5VisionModel` + `Qwen3_5VisionPatchMerger` executed on `ggml-cpu`.
- `native/mgvb/`: `MgvbEngine` (`partition_spatial_grid`, `cell_edges`, global cross-attention, region/fine segment pooling, residual adapters) and `prepare_multimodal_inputs` (4D M-RoPE index builder).
- `native/embedding/` & `native/decision/`: Learned E/J slot replacement, projection heads, MRL L2 normalization, and `choice`/`score`/`noul` softmax rendering.
- `native/jni/`: Android JNI bridge (`com.tencent.wepm.WePocketNative`).

## Android ARM64 Build Flags
Built with NDK `28.2.13676358`, `ANDROID_ABI=arm64-v8a`, `ANDROID_PLATFORM=android-29`, `GGML_OPENMP=OFF`, `GGML_BACKEND_DL=ON`, and `GGML_CPU_ALL_VARIANTS=ON` (auto-dispatches `armv8.0`, `armv8.2+dotprod`, `armv8.2+dotprod+fp16`, `armv8.6+i8mm`, `armv9.0+sve2`, `armv9.2` at runtime).
