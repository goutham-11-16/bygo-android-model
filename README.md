<div align="center">

# byGo Android Model (`byGo Engine`)

**Fully offline, pure C++17 multimodal AI & semantic search engine for Android.**  
*Chat · Vision (VQA) · OCR · MRL Embeddings · Structured Decisions · Clue-Based Photo Search*

**One single `1.56 GiB` GGUF file · Zero Python · Zero Cloud APIs · `arm64-v8a` NEON**

[![Model Weights](https://img.shields.io/badge/Hugging%20Face-bygo--2b--gguf-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/goutham-11-16/bygo-2b-gguf)
[![Platform](https://img.shields.io/badge/Android-ARM64--v8a%20%7C%20API%2029%2B-3DDC84?logo=android&logoColor=fff)](#hardware--system-requirements)
[![RAM](https://img.shields.io/badge/Min%20RAM-6%20GB-111111)](#hardware--system-requirements)
[![C++17](https://img.shields.io/badge/Core-C%2B%2B17%20%2B%20NDK%2028-00599C?logo=cplusplus&logoColor=fff)](#architecture)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

[**Download Weights**](https://huggingface.co/goutham-11-16/bygo-2b-gguf) · [**Architecture**](#architecture) · [**Benchmarks**](#benchmarks) · [**Quick Start**](#quick-start) · [**Ollama & OpenCode**](#desktop-ollama--opencode) · [**Limitations**](#known-limitations)

</div>

---

## Why byGo?

Most mobile AI apps either send private photos and documents to cloud APIs or wrap Python/PyTorch scripts that are slow, fragile, and impractical on phones.

**byGo Engine** (`libbygo_model.so`, namespace `bygo`) ports the complete **Tencent WePocketModel 1.0 (2B)** multimodal architecture into **pure native C++17 and Android NDK (`arm64-v8a`)**:

- **Everything in one file** — Language (`Q4_K_M`), quantized vision tower (`Q8_0`), MGVB visual token budgeter, MRL embeddings (`64–2048D`), and decision heads merged into **`bygo-2b-q4km-q8v.gguf` (`1.56 GiB` / `1,670 MB`)**, down **310 MiB** from the `1.87 GiB` split upstream bundle.
- **Zero Python, zero internet** — Direct `mmap` loading, native `llama.cpp` execution, ARM NEON dispatch (`dotprod`, `fp16`, `i8mm`), and 100% local indexing.
- **Hardware-aware mobile performance** — Automatic big.LITTLE CPU topology pinning, Flash Attention, `Q8_0` KV cache, lazy vision-encoder loading, and a fast `256×256` indexing profile.

> **Disclaimer & Attribution:** `byGo Android Model` is an independent native Android engine powered by **Tencent WePocketModel 1.0 (2B)**. It is **not** an official Tencent product. See [NOTICE](NOTICE) and [docs/licensing.md](docs/licensing.md).

---

## Capabilities at a Glance

| Capability | Status | Engine Details |
| --- | :---: | --- |
| **Text Generation & Chat** | ✅ Verified | `qwen35` hybrid linear + full attention (`Q4_K_M`), streaming tokens, cancellation, `Q8_0` KV cache, deduplicated repetition penalty (`1.08`) |
| **Image Understanding (VQA)** | ✅ Verified | Lazy-loaded `Q8_0` (or `BF16`) vision encoder, `ggml_flash_attn_ext`, spatial merger |
| **On-Device OCR** | ✅ Verified | Dedicated text extraction path over native multimodal embeddings |
| **MGVB Visual Budgeting** | ✅ Verified | Compresses high-res images (e.g., `1280×1280` = 1,600 tokens → 512 tokens: 8 global + 64 region + 440 fine) |
| **MRL Multimodal Embeddings** | ✅ Verified | Shared L2-normalized vector space for both text & images (`64..2048D`) |
| **Structured Decisions** | ✅ Verified | Single-pass calibrated `choice`, `score`, and `noul` (binary) JSON outputs |
| **Semantic & Hybrid Search** | ✅ Verified | `IEmbeddingStore`, `LocalEmbeddingStore`, BM25 + cosine fusion, cross-modal clue retrieval |
| **Video Understanding** | ❌ Unsupported | Explicitly out of scope for mobile CPU (`video_token_id=248057` not ported) |

Full audit: [docs/capability_matrix.md](docs/capability_matrix.md)

---

## Architecture

```mermaid
flowchart TD
    A["Host App (Android / Linux / JNI)"] -->|"libwepm_jni.so"| B["byGo Engine (libbygo_model.so · C++17 · ARM64 NEON)"]
    B --> C["bygo-2b-q4km-q8v.gguf (1.56 GiB · 656 tensors · mmap)"]

    C --> D["Language Backbone (Q4_K_M · Q8_0 KV Cache · FlashAttn)"]
    C --> E["Vision Encoder (Q8_0 · Lazy-Loaded on Demand)"]
    C --> F["Task Slots & Heads (BF16 / F32)"]

    E --> G["MGVB (Multi-Granularity Visual Budgeting)"]
    G --> H["Spatial Merger / Multimodal Projector"]
    H --> D

    D --> I["Streaming Chat · VQA · OCR"]
    F --> J["MRL Embeddings (64–2048D) · Local Hybrid Search"]
    F --> K["Decisions (Choice · Score · NOUL JSON)"]
```

### Engineering Highlights

| Optimization | What It Solves | Measured Impact |
| --- | --- | --- |
| **Single-File Unified GGUF** (`scripts/merge_gguf.py`) | Eliminates split-file management and duplicate storage via `llama.cpp` `partial` sibling-tensor loading | `1.87 GiB` (2 files) → **`1.56 GiB` (1 file)** (**−310 MiB**) |
| **Selective `Q8_0` Vision Quantization** (`scripts/quantize_multimodal.py`) | Quantizes only 98 heavy 2D vision/merger matrices; keeps norms, biases, `pos_embed`, slots & heads in BF16/F32 | Vision **`670 → 377 MiB` (−43.7%)**, peak RSS **`−435 MB`**, identical text/decision outputs |
| **Lazy Vision Loading** (`ensure_vision_loaded`) | Keeps the vision encoder out of RAM until an image is attached or search runs | Instant text-chat boot & lower baseline RAM |
| **big.LITTLE CPU Pinning** (`threads=3` default) | Prevents worker threads from spilling onto slow efficiency cores and stalling `ggml` barriers | Snapdragon 7 Gen 3 TTFT: `26.07s` (6t) → `6.82s` (4t) → **`1.33s–3.31s` (3t)** |
| **`Q8_0` KV Cache + `n_batch=512`** | Halves KV cache RAM and cuts prefill passes on long/multimodal prompts | Zero extra disk size (`+0 bytes`), faster `MGVB_LARGE_VQA` prefill |
| **Fast `256×256` Indexing Profile** | Switches `ImageProcessor::kSearchMaxPixels = 65536` via RAII guard during gallery indexing | **~4×+ fewer vision patches** while chat/OCR retain full resolution |

---

## Benchmarks

### Android ARM64 — OnePlus Nord CE 4 (`CPH2613`, Snapdragon 7 Gen 3 / `SM7550`, Android 16)

| Benchmark | Config | TTFT | Total | Result / Notes |
| --- | --- | ---: | ---: | --- |
| **Thread Sweep** (`wepm_cli_test`) | `threads=6` | `26.074s` | `110.926s` | Little-core barrier stalls |
| **Thread Sweep** (`wepm_cli_test`) | `threads=4` | `6.822s` | `10.302s` | 1 thread on A510 |
| **Thread Sweep** (`wepm_cli_test`) | **`threads=3` ★** | **`3.310s`** | **`8.877s`** | Optimal performance-cluster pinning |
| **Live App Chat** (24 tokens) | `threads=3`, FlashAttn | **`1.33s`** | **`4.67s`** | Short prompt |
| **Live App Chat** (26 tokens) | `threads=3`, FlashAttn | **`3.03s`** | **`6.83s`** | Standard prompt |
| **Cross-Modal Search** (`wepm_search_test`) | `2048-D`, warm | `0.674s` | `1.081s` | `Recall@1=1.00`, `Precision@1=1.00`, `Text→Image=0.7746`, `Image→Text=0.9521` |

### Linux `x86_64` — Multimodal Quantization & Single-File Verification

| Model Variant | Vision Size | Peak RSS | `IMAGE_VQA` (TTFT / Total) | `cross_modal_cos` | Text Embed & Decisions |
| --- | ---: | ---: | ---: | ---: | :---: |
| `multimodal-BF16.gguf` (upstream) | `670 MiB` | `3,482 MB` | `4.637s / 8.436s` | `0.7518` | Baseline |
| **`multimodal-Q8_0.gguf` ★** | **`377 MiB` (−43.7%)** | **`3,047 MB` (−435 MB)** | **`4.599s / 8.211s`** | **`0.7557`** | **Identical** |
| `multimodal-Q4_0.gguf` | `221 MiB` (−67.0%) | `2,895 MB` (−587 MB) | `5.250s / 9.450s` | `0.7862` | Identical |

- **Single-file `wepm_session_test` (`bygo-2b-q4km-q8v.gguf`, `Q8_0` KV cache, `n_batch=512`):**
  - `MGVB_LARGE_VQA`: `ttft=8.898s | total=10.143s` — *"The triangle is green and the text at the bottom reads \"MGVB512\"."*
  - `MGVB_LARGE_EMBED`: `dim=1024 | norm=1.000000`
  - `MULTIMODAL_DECISION`: `square_circle=0.999938 | triangle_star=0.000062`
- **OpenAI-Compatible Server (`build-server/bin/llama-server`, 4 threads):**
  - Prompt eval: **`47.4 tok/s`** · Decode: **`12.8 tok/s`** · Load time: **`2.28s`**

See [docs/performance_report.md](docs/performance_report.md) for thermal, battery, and full raw logs.

---

## Hardware & System Requirements

- **Minimum RAM:** **6 GB RAM** *(4 GB RAM devices are **not** supported or targeted)*
- **ABI / CPU:** `arm64-v8a` (ARMv8.2+ with NEON / `dotprod` / `fp16` / `i8mm` recommended)
- **Android Version:** Android 10 (API 29) or higher
- **Storage:** `~1.6 GB` for `bygo-2b-q4km-q8v.gguf` (`1,669,957,376` bytes)

---

## Quick Start

### 1. Download the Model Weights (Hugging Face)

```bash
hf download goutham-11-16/bygo-2b-gguf bygo-2b-q4km-q8v.gguf --local-dir ./models
```

| File | Size | SHA-256 |
| --- | ---: | --- |
| `bygo-2b-q4km-q8v.gguf` | `1,670.0 MB` (`1.56 GiB`) | `c9eb94efdc7cb68d0f7580f983c86e5109b2badf6c731d43af05f7f1e9744cc0` |
| `multimodal-Q8_0.gguf` | `395.6 MB` (`377.2 MiB`) | `f396312fc0e37548b53bd4ad3692511e349638f4ed87355dd98c5f8d63772eaf` |

### 2. Build the Native Engine

**Prerequisites:** CMake 3.20+, Ninja, C++17 compiler, Android NDK `28.2.13676358` (for Android), and pinned `llama.cpp` at commit `37b0f9c36ae910c5a445b3934e840084ebc9b132` with [patches/llama_cpp_sibling.patch](patches/llama_cpp_sibling.patch) applied (`git apply /path/to/patches/llama_cpp_sibling.patch`) for single-file sibling GGUF loading.

```bash
# Linux (x86_64)
cmake -S native -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_ROOT=/path/to/llama.cpp
cmake --build build-linux --parallel 8

# Android (arm64-v8a)
cmake -S native -B build-android-arm64 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_ROOT=/path/to/llama.cpp
cmake --build build-android-arm64 --parallel 8
```

### 3. Verify End-to-End

```bash
# Core multimodal, embedding, decision, cancellation & error suite
./build-linux/bin/wepm_cli_test ./models 4 tests/reference/sample_image.png

# Unified single-file session test (VQA, MGVB, embedding, decision, unload)
./build-linux/bin/wepm_session_test ./models tests/reference/sample_image.png tests/reference/large_image.png

# Semantic, BM25 hybrid, cross-modal retrieval, OCR & index edge cases
./build-linux/bin/wepm_search_test ./models tests/reference/sample_image.png 8 /tmp
```

### 4. Rebuild the Single-File Model Yourself

```bash
python3 scripts/quantize_multimodal.py \
  /path/to/WePocketModel1.0-2B-GGUF/multimodal-BF16.gguf \
  ./models/multimodal-Q8_0.gguf --type Q8_0

python3 scripts/merge_gguf.py \
  /path/to/WePocketModel1.0-2B-GGUF/language-Q4_K_M.gguf \
  ./models/multimodal-Q8_0.gguf \
  ./models/bygo-2b-q4km-q8v.gguf
```

---

## Desktop: Ollama & OpenCode

### Option A — Stock Ollama (`language-Q4_K_M.gguf`)
> Stock Ollama does not include the sibling-tensor `partial` patch, so use upstream `language-Q4_K_M.gguf` for text chat.

```bash
ollama create bygo -f packaging/ollama/Modelfile
ollama run bygo
```

### Option B — OpenAI-Compatible `llama-server` for OpenCode *(Single-File GGUF)*
```bash
# Configure OpenCode with packaging/opencode/opencode.json
./scripts/run_opencode_server.sh
```
*(Exposes `http://127.0.0.1:8080/v1` with model alias `bygo-2b`, Flash Attention, and `Q8_0` KV cache.)*

---

## Repository Layout

```text
native/                 # C++17 core (libbygo_model.so) + JNI bridge (libwepm_jni.so)
  common/               # WePMSession lifecycle, lazy vision loader, config & logging
  gguf_backend/         # llama.cpp backend (FlashAttn, Q8_0 KV, n_batch=512)
  image_processor/      # Smart resize + 256x256 fast search profile
  vision/               # Vision encoder (native BF16 / F16 / Q8_0 / Q4_0)
  mgvb/                 # Multi-Granularity Visual Budgeting & multimodal input
  multimodal_projector/ # Spatial merger
  embedding/            # MRL embedding slot & head (64–2048D)
  decision/             # Decision slot & head (choice / score / noul)
  search/               # Text chunker, IEmbeddingStore, BM25 hybrid & cross-modal search
  tokenizer/            # Chat template & byGo system prompt
  jni/                  # Stable JNI interface (com.tencent.wepm.WePocketNative)
scripts/                # quantize_multimodal.py, merge_gguf.py, run_opencode_server.sh
packaging/              # manifest.json, ollama/Modelfile, opencode/opencode.json
docs/                   # Architecture audit, capability matrix, performance & licensing docs
tests/reference/        # Sample images & reference inputs/outputs
```

---

## Known Limitations

- **Minimum 6 GB RAM required:** 4 GB RAM devices are not supported and not targeted.
- **Active compute backend:** **CPU ARM64 NEON** today; Vulkan GPU detection and the pluggable `MobileCLIP-S0` / `SigLIP-Tiny` two-stage retriever interface are planned for future releases.
- **Video understanding** is explicitly unsupported.
- **Image decoding:** `stb_image` supports JPEG, PNG, BMP, and TGA; HEIC/WebP should be decoded by Android `ImageDecoder` in the host app.
- **Tested hardware:** Verified on Linux `x86_64` and OnePlus Nord CE 4 (`CPH2613`, `SM7550`, Android 16).
- **Large galleries:** Warm cosine search stays `~0.7–1.1s` even at 10,000+ indexed vectors; unindexed pixel-by-pixel encoding on CPU should be done incrementally (e.g., charging-time background jobs).

---

## Documentation

- [docs/model_architecture_audit.md](docs/model_architecture_audit.md) — Architecture & tensor audit
- [docs/capability_matrix.md](docs/capability_matrix.md) — Official capability coverage matrix
- [docs/performance_report.md](docs/performance_report.md) — Full Linux & Android benchmarks
- [docs/jni_api.md](docs/jni_api.md) — JNI integration reference
- [docs/licensing.md](docs/licensing.md) & [NOTICE](NOTICE) — Attribution & third-party licenses

---

## Licensing & Attribution

- **Tencent WePocketModel 1.0 (2B)** ([GitHub](https://github.com/Tencent/WePocketModel), commit `ea7ab2b080c32b3caf2d8b9de8b42a24123a9e66`) and [**WePocketModel1.0-2B-GGUF**](https://huggingface.co/tencent/WePocketModel1.0-2B-GGUF) (revision `dd02becf4693e72155bcf1a7274c3f08b3feedbe`): **Apache License 2.0** (Copyright 2026 Tencent).
- **Qwen3.5 Runtime Components** (`rope_utils.py`): **Apache License 2.0** (Copyright 2025 NVIDIA CORPORATION; Copyright 2024 Alibaba PAI Team).
- **llama.cpp / ggml** (`37b0f9c36ae910c5a445b3934e840084ebc9b132`): **MIT License**.
- **Bundled Headers** (`nlohmann/json.hpp`, `stb_image.h`): **MIT License** / **Public Domain**.

<div align="center">
  <sub>Built independently for private, offline-first edge AI on Android.</sub>
</div>
