# Model Conversion & Compatibility Notes

## 1. Official GGUF Baseline vs MLX
- **Primary Android Baseline:** `tencent/WePocketModel1.0-2B-GGUF` (rev `dd02becf4693e72155bcf1a7274c3f08b3feedbe`).
  - `language-Q4_K_M.gguf` (1.27 GB) uses `Q4_K` / `Q6_K` / `F32` quantized tensors compatible with `llama.cpp` commit `37b0f9c36ae910c5a445b3934e840084ebc9b132`.
  - `multimodal-BF16.gguf` (702 MB) keeps all 336 vision, merger, MGVB, slot, and task-head tensors in **BF16** (`auxiliary_precision: "BF16 unchanged"`).
- **Why MLX (`WePocketModel1.0-2B-MLX`) is NOT directly loadable:**
  - Stored as BF16 safetensors (`wepm-mlx-1`), NOT 4-bit GGUF.
  - RMSNorm gains are baked (`weight + 1.0`) rather than Qwen3.5's zero-centered `(weight - 1)` convention.
  - `linear_attn.conv1d.weight` is transposed `[out, kernel, 1]` and `patch_embed.proj.weight` is `NDHWC` instead of PyTorch `NCDHW`.

## 2. Precision Strategy on Android ARM64
- **Language backbone:** Remains `Q4_K_M` via `llama.cpp` mmap + NEON/dotprod/i8mm kernels.
- **Vision encoder (`VisionEncoder`):** 2D matrix weights remain **BF16** in `ggml_backend_buffer` (~600 MB RAM) and execute via `ggml-cpu` `vec_dot_bf16`; 1D biases and LayerNorm weights (< 200 KB) are converted to F32 on load.
- **MGVB & Task Heads:** Loaded as F32 (< 30 MB total) for exact numerical parity with the FP32 reference.
