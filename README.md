# byGo Android Model (`byGo Engine`)

**Description:** A native Android multimodal AI inference and semantic file-search engine powered by Tencent WePocketModel 1.0 (2B).

**Keywords / Topics:** `android`, `android-ndk`, `arm64`, `cpp17`, `gguf`, `llama-cpp`, `multimodal`, `vqa`, `ocr`, `semantic-search`, `hybrid-search`, `cross-modal-retrieval`, `on-device-ai`, `wepocketmodel`, `qwen3-5`, `bygo`

---

**byGo Android Model** is an independently developed native C++17 / Android NDK (`arm64-v8a`) inference and offline semantic file-search engine (`byGo Engine`, namespace `bygo`, native library `libbygo_model.so`). It runs **without Python or PyTorch** in the Android runtime.

> **Attribution & Disclaimer:** `byGo Android Model` is an independently developed Android implementation powered by **Tencent WePocketModel 1.0 (2B)**. It is **not** an official Tencent product. See [NOTICE](NOTICE) and [docs/licensing.md](docs/licensing.md).

---

## Hardware & System Requirements

- **Minimum RAM:** **6 GB RAM** (4 GB RAM devices are **not** supported / not targeted; `Q4_K_M` language weights + `BF16` vision weights + runtime buffers require ~2.2+ GiB)
- **CPU / ABI:** `arm64-v8a` (ARMv8.2+ with NEON / `dotprod` / `fp16` / `i8mm` recommended)
- **Android Version:** Android 10 (API 29) or higher
- **Storage:** ~2.0 GB free space for the `WePocketModel1.0-2B-GGUF` bundle

---

## Features & Supported Capabilities

| Capability | Status | Notes |
| --- | --- | --- |
| **Text Generation** (`generate`) | Supported & Verified | Qwen3.5 hybrid linear+full attention (`Q4_K_M`), streaming & cancellation |
| **Image Understanding / VQA** | Supported & Verified | `Qwen3_5VisionModel` (`BF16`) + `ggml_flash_attn_ext` + spatial merger |
| **OCR** (`performOCR`) | Supported & Verified | On-device text extraction from images |
| **MGVB Visual Budgeting** | Supported & Verified | Compresses >512 visual tokens into 8 global + 64 region + 440 fine tokens |
| **MRL Embeddings** (`64..2048`) | Supported & Verified | Text & image embeddings, L2-normalized |
| **Decision Heads** | Supported & Verified | `choice`, `score`, and `noul` (binary) structured JSON |
| **Native Semantic & Hybrid Search** | Supported & Verified | Chunking, `IEmbeddingStore`, `LocalEmbeddingStore`, BM25 + cosine, cross-modal |
| **Video Understanding** | **Unsupported** | Explicitly out of scope for mobile CPU (`video_token_id=248057` not ported) |

See [docs/capability_matrix.md](docs/capability_matrix.md) for the complete audit.

---

## Architecture

- **Native Core (`libbygo_model.so`):** `native/common/`, `native/gguf_backend/`, `native/tokenizer/`, `native/language/`, `native/image_processor/`, `native/vision/`, `native/multimodal_projector/`, `native/mgvb/`, `native/embedding/`, `native/decision/`, `native/search/`.
- **JNI Bridge (`libwepm_jni.so`):** `native/jni/wepm_jni.cpp` (`com.tencent.wepm.WePocketNative`).
- **Backend:** Pinned `llama.cpp` (`37b0f9c36ae910c5a445b3934e840084ebc9b132`) with `GGML_CPU_ALL_VARIANTS=ON` for runtime ARMv8/ARMv9 (`dotprod`, `fp16`, `i8mm`) dispatch.

---

## Build Instructions

### Prerequisites
- CMake 3.20+, Ninja, C++17 compiler
- Pinned `llama.cpp` at commit `37b0f9c36ae910c5a445b3934e840084ebc9b132`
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

---

## Testing Instructions

```bash
# Core multimodal, embedding, decision, cancellation, & error tests
./build-linux/bin/wepm_cli_test /path/to/WePocketModel1.0-2B-GGUF 8 tests/reference/sample_image.png

# Semantic file search, BM25 hybrid, cross-modal retrieval, OCR, & index edge cases
./build-linux/bin/wepm_search_test /path/to/WePocketModel1.0-2B-GGUF tests/reference/sample_image.png 8 /tmp
```

On Android (`adb`, recommended `threads=4` for performance cores):
```bash
adb shell "cd /data/local/tmp/wepm/bin && LD_LIBRARY_PATH=. ./wepm_cli_test /data/local/tmp/wepm/model 4 /data/local/tmp/wepm/tests/sample_image.png"
```

---

## Verified Benchmarks (OnePlus Nord CE 4, Snapdragon 7 Gen 3, Android 16)

- **Text Generation:** TTFT `1.931s`, Total `3.412s`
- **Image VQA + OCR (`512x512`, 64 tokens):** TTFT `11.041s`, Total `24.481s`
- **Semantic & Cross-Modal Search (`wepm_search_test`):** `Recall@1=1.00`, `Precision@1=1.00`, `Recall@3=1.00`, `Text->Image=0.7746`, `Image->Text=0.9521`
- **Index Storage:** `65.86 KB` for 8 records (`2048`-dim F32)

See [docs/performance_report.md](docs/performance_report.md) for full details.

---

## Known Limitations
- **Minimum 6 GB RAM required:** 4 GB RAM devices are not supported and not targeted.
- **Video understanding** is not supported.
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
