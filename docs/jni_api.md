# JNI API Specification (`com.tencent.wepm.WePocketNative` / `byGo Engine`)

Implemented in `native/jni/wepm_jni.cpp` (`libwepm_jni.so` linking `libbygo_model.so`). All methods are thread-safe via `WePMSession::op_mutex_`.

> **Package Naming Note:** `com.tencent.wepm.WePocketNative` is currently retained for upstream compatibility; a future major release may migrate the public JNI package to `com.bygo.engine`.

## Methods
1. `int nativeInitialize(String modelDirectory, String configuration, Object progressCallback)`
   - `configuration` JSON (optional): `{"context_size": 4096, "threads": 4, "language_file": "language-Q4_K_M.gguf", "multimodal_file": "multimodal-BF16.gguf"}`.
   - `progressCallback`: optional object with `void onProgress(int percent, String message)`.
   - Returns `ErrorCode` (`0` = `Ok`).

2. `String nativeGenerate(String prompt, String imagePath, String generationConfig, Object tokenCallback)`
   - `imagePath`: empty/null for text-only generation; file path for VQA/OCR.
   - `generationConfig` JSON (optional): `{"max_new_tokens": 128}`.
   - `tokenCallback`: optional object with `void onToken(String piece, int tokenId)`.
   - Returns JSON: `{"ok": true, "text": "...", "token_ids": [...], "finish_reason": "eos|length|cancelled", "prompt_tokens": N, "seconds": ..., "ttft_seconds": ...}` or `{"ok": false, "error": "...", "code": ...}`.

3. `float[] nativeEmbedText(String text, int dimension)`
   - Supported `dimension`: `64, 128, 256, 512, 1024, 2048`. Returns L2-normalized `float[]` (empty array on error; inspect `nativeGetStatus()`).

4. `float[] nativeEmbedImage(String imagePath, int dimension)`
   - Supported `dimension`: `64, 128, 256, 512, 1024, 2048`. Returns L2-normalized `float[]`.

5. `String nativeDecision(String requestJson)`
   - Accepts SystemOne JSON (`state`, optional `image_paths`, `questions.q.{type, instructions, criteria}`).
   - Returns JSON: `{"ok": true, "answers": {"q": {"probabilities": {...} | "noul": p}}, "candidate_count": N}`.

6. `void nativeCancel()`
   - Signals active generation to stop cleanly at the next token boundary.

7. `String nativeGetStatus()`
   - Returns JSON: `{"state": "UNINITIALIZED|LOADING|READY|BUSY|ERROR", "state_code": 0..4, "error": "..."}`.

8. `void nativeUnload()`
   - Cancels active work, frees `llama_context`, `llama_model`, `VisionEncoder`, and mmap handles.
