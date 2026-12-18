#pragma once

#include "common/wepm_gguf_io.h"
#include "common/wepm_status.h"
#include "decision/decision_engine.h"
#include "embedding/embedding_engine.h"
#include "gguf_backend/gguf_backend.h"
#include "language/language_engine.h"
#include "mgvb/mgvb.h"
#include "search/embedding_store.h"
#include "search/hybrid_search.h"
#include "search/text_chunker.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision_encoder.h"

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace wepm {

enum class RuntimeState : int32_t {
    Uninitialized = 0,
    Loading = 1,
    Ready = 2,
    Busy = 3,
    Error = 4,
};

using ProgressCallback = std::function<void(int32_t percent, const std::string& message)>;

class WePMSession {
public:
    WePMSession() = default;
    ~WePMSession();

    WePMSession(const WePMSession&) = delete;
    WePMSession& operator=(const WePMSession&) = delete;

    Status initialize(const std::string& model_dir,
                      const std::string& config_json,
                      const ProgressCallback& progress_cb = nullptr);

    // Returns JSON string with text, token_ids, finish_reason, seconds, ttft_seconds, or error.
    std::string generate(const std::string& prompt,
                         const std::string& image_path,
                         const std::string& generation_config_json,
                         const TokenStreamCallback& token_cb = nullptr);

    // Returns float vector (empty on error; check last_error / status).
    Status embed_text(const std::string& text, int dim, std::vector<float>& out);
    Status embed_image(const std::string& image_path, int dim, std::vector<float>& out);

    // Parses SystemOne JSON request (choice/score/noul, optional local image paths)
    // and returns structured JSON response.
    std::string decision(const std::string& request_json);

    // Convenience OCR wrapper reusing generate()
    std::string perform_ocr(const std::string& image_path, int max_new_tokens = 256);

    // Document chunking & embedding
    Status embed_document(const std::string& text,
                          const ChunkConfig& chunk_cfg,
                          int dim,
                          std::vector<TextChunk>& chunks_out,
                          std::vector<std::vector<float>>& embeddings_out);

    // Semantic & Hybrid File Search over LocalEmbeddingStore
    Status index_document(const std::string& doc_id,
                          const std::string& text,
                          const std::string& metadata_json = "{}",
                          const ChunkConfig& chunk_cfg = {},
                          int dim = 2048);
    Status index_image(const std::string& doc_id,
                       const std::string& image_path,
                       const std::string& metadata_json = "{}",
                       int dim = 2048);
    Status update_document(const std::string& doc_id,
                           const std::string& text,
                           const std::string& metadata_json = "{}",
                           const ChunkConfig& chunk_cfg = {},
                           int dim = 2048);
    Status remove_document(const std::string& doc_id);

    std::string search_documents(const std::string& query_text,
                                 int top_k = 10,
                                 float min_similarity = -1.0f,
                                 const std::string& metadata_filter_json = "",
                                 float semantic_weight = 0.7f,
                                 float keyword_weight = 0.3f);
    std::string search_images(const std::string& query_text,
                              int top_k = 10,
                              float min_similarity = -1.0f,
                              const std::string& metadata_filter_json = "");
    std::string cross_modal_search(const std::string& query_text,
                                   const std::string& query_image_path,
                                   int target_modality /* -1=all, 0=text, 1=image */,
                                   int top_k = 10,
                                   float min_similarity = -1.0f,
                                   const std::string& metadata_filter_json = "");

    Status save_index(const std::string& path) const;
    Status load_index(const std::string& path);
    LocalEmbeddingStore& embedding_store() { return store_; }
    const LocalEmbeddingStore& embedding_store() const { return store_; }

    void cancel();
    std::string get_status_json() const;
    void unload();

    RuntimeState state() const { return state_.load(std::memory_order_acquire); }
    std::string last_error() const;

private:
    struct Modules {
        GgufBackend backend;
        GgufTensorStore mm_store;
        Tokenizer tokenizer;
        std::unique_ptr<LanguageEngine> language;
        std::unique_ptr<EmbeddingEngine> embedding;
        std::unique_ptr<DecisionEngine> decision;
        VisionEncoder vision;
        MgvbEngine mgvb;
        std::string mm_path;
        int threads = 4;
    };

    Status ensure_vision_loaded();

    std::atomic<RuntimeState> state_{RuntimeState::Uninitialized};
    mutable std::mutex op_mutex_;
    mutable std::mutex err_mutex_;
    std::string last_error_;
    CancelToken cancel_token_;
    std::unique_ptr<Modules> modules_;
    LocalEmbeddingStore store_{2048, "WePocketModel1.0-2B"};
};

}  // namespace wepm
