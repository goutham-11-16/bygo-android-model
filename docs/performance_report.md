# WePocketModel (WePM 1.0, 2B) Performance Report

## 1. Bundle & Disk Footprint (`WePocketModel1.0-2B-GGUF`)
- `language-Q4_K_M.gguf`: `1,274,395,392` bytes (~1.19 GiB)
- `multimodal-BF16.gguf`: `702,270,528` bytes (~670 MiB)
- `tokenizer.json` + configs: `~20.0` MB
- **Total Required Bundle Disk Size:** `1,996,669,148` bytes (~1.86 GiB)

## 2. Linux x86_64 Native C++17 Measurements (8 threads, Q4_K_M + BF16)
Observed from `wepm_cli_test` and `wepm_session_test`:
- **Text Generation** (`"What is the capital of France?..."`, 8 tokens):
  - TTFT: `0.183s` – `0.474s`, Total: `0.763s` – `1.030s`
- **Image VQA + OCR (`512x512`, 256 native visual tokens, MGVB bypass, 64 output tokens):**
  - TTFT: `4.052s` (standard attn) / `5.400s` (FlashAttention)
  - Total: `9.378s` (standard attn) / `11.436s` (FlashAttention)
  - Cross-modal cosine similarity (`sample_image.png` vs text): `0.7518` – `0.7541`
- **Image VQA + OCR (`1280x1280`, 1600 native visual tokens -> MGVB 512 tokens, 19 output tokens):**
  - Prompt tokens: `535`, TTFT: `8.716s`, Total: `10.107s`

## 3. Android ARM64 On-Device Measurements (OnePlus Nord CE 4)
**Device:** `CPH2613` (`CPH2613IN`), SoC `SM7550` (Snapdragon 7 Gen 3, 8 cores: 4x Cortex-A510 + 4x Cortex-A715 with `asimddp`, `fp16`, `i8mm`, `bf16`), Android 16, `7238` MiB RAM (`free -m`).

Observed from `wepm_cli_test` (4 threads, `Q4_K_M` + `BF16` vision):
- **Text Generation** (`"What is the capital of France?..."`, 8 tokens):
  - TTFT: `7.059s`, Total: `8.021s` (~7.3 tok/s decode)
- **Image VQA + OCR (`512x512`, 64 output tokens):**
  - TTFT: `16.137s`, Total: `26.806s` (~5.91 tok/s decode)
  - Output: `"The image features a red square and a blue circle positioned side by side against a light gray background... \"WEPM 2026\" and \"ANDROID NDK.\""`
- **Text & Image Embeddings (`dim=2048`):**
  - `TEXT_EMBED` L2 norm: `1.000000`
  - `IMAGE_EMBED` cross-modal cosine similarity: `0.747396`
- **Decisions:**
  - `DECISION_CHOICE`: `[0.988163, 0.007232, 0.004605]`
  - `DECISION_SCORE`: `[0.017607, 0.153123, 0.829270]`
  - `DECISION_NOUL`: `0.975307`
- **Error & Cancellation Handling:**
  - `CANCEL_TEST`: `ok=1 finish=cancelled tokens=0`
  - `MISSING_FILE_TEST`: `ok=0 code=2`
  - `INVALID_IMAGE_TEST`: `ok=0 code=2`
- **Thermal & Battery (during full `wepm_cli_test` run):**
  - Battery: `58%` (`35.3°C`) -> `57%` (`38.2°C`, `+2.9°C`)
  - Thermal zone 0: `46.5°C` (`46546`) -> `60.4°C` (`60413`)

### Real-Device Findings & Optimization Notes
1. **Thread Pinning (`threads=3` optimal on Snapdragon 7 Gen 3):** Live `wepm_cli_test` sweeps on `SM7550` (`4x A510 + 3x A715 + 1x A715 Prime`) showed `threads=3` achieves `ttft=3.310s / total=8.877s`, compared to `threads=4` (`ttft=6.822s / total=10.302s`) and `threads=6` (`ttft=26.074s / total=110.926s` due to little-core barrier stalls). Defaulting to `3` threads keeps all workers on the Cortex-A715 performance cluster and leaves CPU headroom for Android UI.
2. **FlashAttention (`ggml_flash_attn_ext`):** Standard `O(N^2)` ViT attention on `1280x1280` (6400 patches) allocates ~2.62 GiB for `[6400, 6400, 16]` `kq` logits, triggering Android `lmkd` OOM kills on 8 GB devices. Switching `VisionEncoder` to `ggml_flash_attn_ext` eliminates this `2.62 GiB` allocation.
3. **Minimum 6 GB RAM Required:** 4 GB RAM devices are **not supported / not targeted**; `language-Q4_K_M.gguf` (1.19 GiB) + `multimodal-BF16.gguf` (670 MiB) + KV/activation buffers require ~2.2+ GiB resident/mapped memory.

## 4. Native Semantic & Cross-Modal File Search (`wepm_search_test`)
- **Linux x86_64 (8 threads):**
  - Indexing (`6` docs + `1` image = `8` records): `17.154s` (`0.47 rec/s`)
  - Retrieval: `Recall@1=1.00`, `Precision@1=1.00`, `Recall@3=1.00`, `avg_latency=435.5ms`
  - Cross-modal: `Text->Image=0.7733`, `Image->Text=0.9491`, `Image->Image=1.0000`
- **OnePlus Nord CE 4 (`CPH2613`, 4 threads):**
  - Index Storage (`8` records, 2048-dim): `67,436` bytes (`65.86 KB`)
  - Retrieval: `Recall@1=1.00`, `Precision@1=1.00`, `Recall@3=1.00` (warm query latency `674ms`–`1081ms`; first cold query `11.27s` due to mmap page-in)
  - Cross-modal: `Text->Image=0.7746`, `Image->Text=0.9521`, `Image->Image=1.0000`
  - `OCR`, `UPDATE_REMOVE`, `METADATA_FILTER`, and all 5 edge cases (`empty_query`, `invalid_emb`, `missing_idx`, `corrupt_idx`, `version_mismatch`) passed.
