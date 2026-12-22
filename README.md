# byGo Android Model (`byGo Engine`)

**Description:** A fully offline, native Android multimodal AI inference and semantic search engine powered by Tencent WePocketModel 1.0 (2B) — packed into a single `1.56 GiB` GGUF file with zero cloud APIs and zero Python.

**Model Weights (Hugging Face):** [goutham-11-16/bygo-2b-gguf](https://huggingface.co/goutham-11-16/bygo-2b-gguf) (`bygo-2b-q4km-q8v.gguf`, `1.56 GiB`)

**Keywords / Topics:** `android`, `android-ndk`, `arm64`, `cpp17`, `gguf`, `llama-cpp`, `multimodal`, `vqa`, `ocr`, `semantic-search`, `hybrid-search`, `cross-modal-retrieval`, `on-device-ai`, `wepocketmodel`, `qwen3-5`, `quantization`, `bygo`

---

**byGo Android Model** is an independently developed native C++17 / Android NDK (`arm64-v8a`) inference and offline semantic search engine (`byGo Engine`, namespace `bygo`, native library `libbygo_model.so`). It runs **without Python or PyTorch** in the Android runtime.

> **Attribution & Disclaimer:** `byGo Android Model` is an independently developed Android implementation powered by **Tencent WePocketModel 1.0 (2B)**. It is **not** an official Tencent product. See [NOTICE](NOTICE) and [docs/licensing.md](docs/licensing.md).

---

## Hardware & System Requirements

- **Minimum RAM:** **6 GB RAM** (4 GB RAM devices are **not** supported / not targeted)
- **CPU / ABI:** `arm64-v8a` (ARMv8.2+ with NEON / `dotprod` / `fp16` / `i8mm` recommended)
- **Android Version:** Android 10 (API 29) or higher
- **Storage:** `~1.6 GB` for the unified single-file model (`bygo-2b-q4km-q8v.gguf`), or `~1.9 GB` for the original split bundle

---

## How It Works (Architecture)

```mermaid
flowchart TD
    A["Android App (Jetpack Compose)"] -->|"JNI Bridge"| B["byGo Engine (Pure C++17, arm64-v8a NEON)"]
    B --> C["bygo-2b-q4km-q8v.gguf (Single File, 1.56 GiB, mmap)"]

    C --> D["Language Backbone (Q4_K_M, 24 layers, Q8_0 KV Cache)"]
    C --> E["Vision Encoder (Q8_0, Lazy-Loaded on Demand)"]
    C --> F["Task Slots & Heads (BF16/F32)"]

    E --> G["MGVB (Visual Token Budgeting)"]
    G --> H["Multimodal Projector / Spatial Merger"]
    H --> D

    D --> I["Chat / OCR / VQA (Streaming Markdown)"]
    F --> J["Embeddings (MRL 64-2048D) + Local Search"]
    F --> K["Decisions (Choice / Score / NOUL)"]
```

### Core Components

| Component | What It Does | Why It Matters |
| --- | --- | --- |
| **Language Backbone** (`qwen35` / `Q4_K_M`, ~1.2 GB) | Generates responses using hybrid linear + full attention with `Q8_0` KV cache, Flash Attention, and deduplicated repetition penalty (`1.08`). | Fast, coherent on-device answers without looping or excessive RAM. |
| **Vision Encoder** (`Q8_0`, ~377 MiB) | Encodes `16×16` image patches. **Lazy-loaded** — only enters RAM when an image is attached or search runs. | Keeps chat startup fast and saves `~435 MB` peak RAM. |
| **MGVB** (Multi-Granularity Visual Budgeting) | Compresses high-res images (e.g., `1280×1280` = 1,600 visual tokens) into a compact budget (8 global + 64 region + 440 fine = 512 tokens). | Prevents OOM kills and reduces prefill latency on mobile CPUs. |
| **Embedding Head** (`MRL 64..2048`) | Maps **both text and images** into a shared L2-normalized vector space. | Enables natural-language clue search across photos and documents. |
| **Decision Head** | Runs calibrated single-pass `choice`, `score`, and `noul` (binary) judgments directly on text or images. | Deterministic structured JSON without prompt-parsing fragility. |
| **Search & History Engine** | `IEmbeddingStore`, `LocalEmbeddingStore`, BM25 hybrid search, two-stage 10k-photo pre-filtering (EXIF, folder, color, dHash), and charging-time indexing. | Private, zero-cloud memory and clue-based image search. |

---

## Key Engineering Innovations

1. **Unified Single-File Model (`bygo-2b-q4km-q8v.gguf`, `1.56 GiB`):**
   - Merged `language-Q4_K_M.gguf` (`320` tensors) and `multimodal-Q8_0.gguf` (`336` tensors) into **one standard 656-tensor GGUF** (`0` overlap), down from `1.87 GiB` across two files (**−310 MiB**).
   - Uses `llama.cpp`'s native `partial` sibling-tensor loading (`ml.done_getting_tensors(true)`) and `mmap` with **zero unpacking** and **zero duplicate storage**.
2. **Selective `Q8_0` Vision Quantization (`scripts/quantize_multimodal.py`):**
   - Quantized only the 98 heavy 2D vision/merger linear matrices to `Q8_0` while keeping norms, biases, `pos_embed`, task slots, and decision/embedding heads in original BF16/F32.
   - Slashed vision weights from **`670 → 377 MiB` (−43.7%)**, cut peak RSS by **`~435 MB`**, sped up Image VQA, and kept text embeddings/decision outputs **bit-for-bit identical**.
3. **Automatic big.LITTLE CPU Topology Tuning (`DeviceProfile.kt`):**
   - Reads `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` at startup and pins threads strictly to performance cores (`threads=3` on Snapdragon 7 Gen 3 `SM7550`).
4. **Zero-Size Runtime Optimizations:**
   - **`Q8_0` KV cache** (`type_k`/`type_v`) cutting KV RAM in half.
   - **`n_batch = 512`** for fewer prefill passes on vision and long prompts.
   - **Deduplicated repetition penalty (`1.08`)** over the last 64 tokens and **reused embedding buffer** in the decode loop.
5. **Fast `256×256` Search Profile:**
   - Gallery indexing automatically uses `ImageProcessor::kSearchMaxPixels = 65536` (`256×256`) via a RAII guard (~4×+ fewer vision patches), while chat and OCR keep full resolution.

---

## Features & Supported Capabilities

| Capability | Status | Notes |
| --- | --- | --- |
| **Text Generation** (`generate`) | Supported & Verified | Streaming, cancellation, repetition penalty, `byGo` system prompt |
| **Image Understanding / VQA** | Supported & Verified | `Q8_0` or `BF16` vision + `ggml_flash_attn_ext` + spatial merger |
| **OCR** (`performOCR`) | Supported & Verified | On-device text extraction from images |
| **MGVB Visual Budgeting** | Supported & Verified | Dynamic token compression for high-resolution images |
| **MRL Embeddings** (`64..2048`) | Supported & Verified | Shared text & image vector space, L2-normalized |
| **Decision Heads** | Supported & Verified | `choice`, `score`, and `noul` structured JSON |
| **Semantic, Hybrid & Cross-Modal Search** | Supported & Verified | BM25 + cosine, persistent store, unified in-chat photo clue search |
| **Video Understanding** | **Unsupported** | Explicitly out of scope for mobile CPU (`video_token_id=248057` not ported) |

See [docs/capability_matrix.md](docs/capability_matrix.md) for the complete audit.

---

## Build & Model Preparation

### Prerequisites
- CMake 3.20+, Ninja, C++17 compiler
- Pinned `llama.cpp` at commit `37b0f9c36ae910c5a445b3934e840084ebc9b132` (with `ml.done_getting_tensors(true)` for single-file sibling GGUF loading)
- Android NDK `28.2.13676358` (for `arm64-v8a`)
- Official `tencent/WePocketModel1.0-2B-GGUF` bundle (`dd02becf4693e72155bcf1a7274c3f08b3feedbe`) stored outside Git (see [packaging/manifest.json](packaging/manifest.json))

### Linux (`x86_64`)
```bash
cmake -S native -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_ROOT=/path/to/llama.cpp
cmake --build build-linux --parallel 8
```

### Android (`arm64-v8a`)
```bash
cmake -S native -B build-android-arm64 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_ROOT=/path/to/llama.cpp
cmake --build build-android-arm64 --parallel 8
```

### Create the Single-File Quantized Model
```bash
# 1. Quantize vision tower (670 MiB BF16 -> 377 MiB Q8_0)
python3 scripts/quantize_multimodal.py \
  /path/to/WePocketModel1.0-2B-GGUF/multimodal-BF16.gguf \
  /path/to/out/multimodal-Q8_0.gguf --type Q8_0

# 2. Merge language + quantized multimodal into one GGUF (1.56 GiB)
python3 scripts/merge_gguf.py \
  /path/to/WePocketModel1.0-2B-GGUF/language-Q4_K_M.gguf \
  /path/to/out/multimodal-Q8_0.gguf \
  /path/to/out/bygo-2b-q4km-q8v.gguf
```

---

## Testing Instructions

```bash
# Core multimodal, embedding, decision, cancellation, & error tests
./build-linux/bin/wepm_cli_test /path/to/model_dir 4 tests/reference/sample_image.png

# Single-file session test (VQA, MGVB, embedding, decision, unload)
./build-linux/bin/wepm_session_test /path/to/single_file_dir tests/reference/sample_image.png tests/reference/large_image.png

# Semantic file search, BM25 hybrid, cross-modal retrieval, OCR, & index edge cases
./build-linux/bin/wepm_search_test /path/to/model_dir tests/reference/sample_image.png 8 /tmp
```

---

## Verified Benchmarks

### OnePlus Nord CE 4 (`CPH2613`, Snapdragon 7 Gen 3 / `SM7550`, Android 16, `arm64-v8a`)
- **Thread Pinning Sweep (`wepm_cli_test`):**
  - `threads=3` *(default)*: `ttft=3.310s`, `total=8.877s`
  - `threads=4`: `ttft=6.822s`, `total=10.302s`
  - `threads=6`: `ttft=26.074s`, `total=110.926s` (little-core barrier stalls)
- **On-Device App Chat (`threads=3`, Flash Attention):** `tokens=24 | ttft=1.33s | total=4.67s` (short prompt) / `tokens=26 | ttft=3.03s | total=6.83s`
- **Semantic & Cross-Modal Search (`wepm_search_test`):** `Recall@1=1.00`, `Precision@1=1.00`, `Recall@3=1.00`, warm query latency `0.674s – 1.081s`, `Text->Image=0.7746`, `Image->Text=0.9521`, index storage `~8.2 KB/image` at 2048-D (`~1 KB/image` at 256-D MRL).

### Linux `x86_64` — Multimodal Quantization & Single-File (`bygo-2b-q4km-q8v.gguf`)
- **`multimodal-BF16.gguf` (670 MiB):** peak RSS `3,482 MB`, `IMAGE_VQA` `4.637s / 8.436s`, `cross_modal_cos=0.7518`
- **`multimodal-Q8_0.gguf` (377 MiB):** peak RSS **`3,047 MB` (−435 MB)**, `IMAGE_VQA` **`4.599s / 8.211s`**, `cross_modal_cos=0.7557`
- **Single-File `wepm_session_test` (`Q8_0` KV cache, `n_batch=512`):** `MGVB_LARGE_VQA` `ttft=8.898s / total=10.143s` (`"The triangle is green and the text at the bottom reads \"MGVB512\"."`), `MULTIMODAL_DECISION` `square_circle=0.999938`, `MGVB_LARGE_EMBED` `dim=1024, norm=1.000000`.

See [docs/performance_report.md](docs/performance_report.md) for full details.

---

## Known Limitations
- **Minimum 6 GB RAM required:** 4 GB RAM devices are not supported and not targeted.
- **Video understanding** is not supported.
- **Active compute backend:** **CPU ARM64 NEON** today; Vulkan GPU detection and the pluggable `MobileCLIP-S0` / `SigLIP-Tiny` fast retriever interface are wired in for future hardware/model upgrades.
- **`stb_image`** decodes JPEG, PNG, BMP, TGA; HEIC/WebP decoding should be handled by Android `ImageDecoder` in the host app.
- **Untested devices:** Only tested on Linux `x86_64` and OnePlus Nord CE 4 (`CPH2613`, `SM7550`, Android 16).

---

## Licensing & Attribution

This repository contains independent native C++17 / Android NDK porting code and integrates upstream components under their respective licenses:

- **Tencent WePocketModel 1.0 (2B)** (`https://github.com/Tencent/WePocketModel`, commit `ea7ab2b080c32b3caf2d8b9de8b42a24123a9e66`) and **WePocketModel1.0-2B-GGUF** (`https://huggingface.co/tencent/WePocketModel1.0-2B-GGUF`): Governed by the **Tencent WePocketModel License** (`LICENSE` in the upstream repository and model bundle).
- **Qwen3.5 Runtime Components** (`rope_utils.py`): **Apache License 2.0** (Copyright 2025 NVIDIA CORPORATION; Copyright 2024 Alibaba PAI Team).
- **llama.cpp / ggml** (`37b0f9c36ae910c5a445b3934e840084ebc9b132`): **MIT License**.
- **Bundled Header-Only Libraries** (`nlohmann/json.hpp`, `stb_image.h`): **MIT License** / **Public Domain**.

See [NOTICE](NOTICE) and [docs/licensing.md](docs/licensing.md) for full details.
