#include "embedding_engine.h"

#include <cmath>
#include <cstring>

namespace wepm {

bool EmbeddingEngine::is_supported_dim(int dim) {
    return dim == 64 || dim == 128 || dim == 256 || dim == 512 || dim == 1024 || dim == 2048;
}

Status EmbeddingEngine::load(const GgufTensorStore& multimodal_store) {
    std::vector<int64_t> slot_shape, head_shape;
    Status st = multimodal_store.read_tensor_f32("unimodel.slot_pooler.embedding_slot",
                                                 embedding_slot_, &slot_shape);
    if (!st.ok()) return st;

    st = multimodal_store.read_tensor_f32("unimodel.embedding_head.weight",
                                          embedding_head_, &head_shape);
    if (!st.ok()) return st;

    if (slot_shape.size() != 1 || head_shape.size() != 2 ||
        head_shape[1] != slot_shape[0]) {
        return Status::Error(ErrorCode::ModelLoadFailed, "Embedding slot/head shape mismatch");
    }
    hidden_size_ = static_cast<int>(slot_shape[0]);
    embedding_dim_ = static_cast<int>(head_shape[0]);
    return Status::Ok();
}

Status EmbeddingEngine::embed_text(const std::string& text, int dim, std::vector<float>& out) {
    if (text.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Text must not be empty");
    }
    if (!is_supported_dim(dim) || dim > embedding_dim_) {
        return Status::Error(ErrorCode::InvalidArgument, "Unsupported embedding dimension");
    }

    const std::string formatted = Tokenizer::format_user_prompt(text, /*add_generation_prompt=*/false);
    std::vector<int32_t> ids;
    Status st = tokenizer_.encode(formatted, ids, true);
    if (!st.ok()) return st;

    // Append slot token (pad_token_id)
    ids.push_back(Tokenizer::kPadTokenId);
    const int32_t n_tokens = static_cast<int32_t>(ids.size());

    std::vector<float> embeddings;
    st = backend_.lookup_embeddings(ids, embeddings);
    if (!st.ok()) return st;

    // Replace last token embedding with learned embedding_slot
    std::memcpy(embeddings.data() + static_cast<size_t>(n_tokens - 1) * hidden_size_,
                embedding_slot_.data(),
                sizeof(float) * static_cast<size_t>(hidden_size_));

    std::vector<int32_t> positions(static_cast<size_t>(4 * n_tokens));
    for (int axis = 0; axis < 4; ++axis) {
        for (int32_t i = 0; i < n_tokens; ++i) {
            positions[static_cast<size_t>(axis * n_tokens + i)] = i;
        }
    }

    return embed_from_embeddings(embeddings, positions, n_tokens, dim, out);
}

Status EmbeddingEngine::embed_from_embeddings(std::vector<float>& embeddings,
                                              const std::vector<int32_t>& positions_zyxt,
                                              int32_t n_tokens,
                                              int dim,
                                              std::vector<float>& out) {
    if (!is_supported_dim(dim) || dim > embedding_dim_) {
        return Status::Error(ErrorCode::InvalidArgument, "Unsupported embedding dimension");
    }
    if (n_tokens < 1) {
        return Status::Error(ErrorCode::InvalidArgument, "Empty token sequence");
    }

    std::vector<float> hidden;
    Status st = backend_.eval(embeddings.data(), positions_zyxt.data(), n_tokens,
                              /*reset=*/true, /*read_hidden=*/true, hidden);
    if (!st.ok()) return st;

    // Project h_E [hidden_size] -> projected [dim] using first `dim` rows of embedding_head_
    out.resize(static_cast<size_t>(dim));
    double norm_sq = 0.0;
    for (int r = 0; r < dim; ++r) {
        const float* w = embedding_head_.data() + static_cast<size_t>(r) * hidden_size_;
        double acc = 0.0;
        for (int c = 0; c < hidden_size_; ++c) {
            acc += static_cast<double>(hidden[static_cast<size_t>(c)]) * static_cast<double>(w[c]);
        }
        float val = static_cast<float>(acc);
        out[static_cast<size_t>(r)] = val;
        norm_sq += static_cast<double>(val) * static_cast<double>(val);
    }

    if (norm_sq <= 0.0 || !std::isfinite(norm_sq)) {
        return Status::Error(ErrorCode::InferenceFailed, "Zero or non-finite embedding norm");
    }
    const float inv_norm = static_cast<float>(1.0 / std::sqrt(norm_sq));
    for (int r = 0; r < dim; ++r) {
        out[static_cast<size_t>(r)] *= inv_norm;
    }
    return Status::Ok();
}

}  // namespace wepm
