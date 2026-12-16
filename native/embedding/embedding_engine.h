#pragma once

#include "common/wepm_gguf_io.h"
#include "common/wepm_status.h"
#include "gguf_backend/gguf_backend.h"
#include "tokenizer/tokenizer.h"

#include <cstdint>
#include <string>
#include <vector>

namespace wepm {

class EmbeddingEngine {
public:
    EmbeddingEngine(GgufBackend& backend, const Tokenizer& tokenizer)
        : backend_(backend), tokenizer_(tokenizer) {}

    Status load(const GgufTensorStore& multimodal_store);

    Status embed_text(const std::string& text, int dim, std::vector<float>& out);

    Status embed_from_embeddings(std::vector<float>& embeddings,
                                 const std::vector<int32_t>& positions_zyxt,
                                 int32_t n_tokens,
                                 int dim,
                                 std::vector<float>& out);

    static bool is_supported_dim(int dim);
    const std::vector<float>& slot() const { return embedding_slot_; }

private:
    GgufBackend& backend_;
    const Tokenizer& tokenizer_;
    std::vector<float> embedding_slot_;
    std::vector<float> embedding_head_;  // [2048, 2048]
    int hidden_size_ = 0;
    int embedding_dim_ = 0;
};

}  // namespace wepm
