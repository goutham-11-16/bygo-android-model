#pragma once

#include "common/wepm_gguf_io.h"
#include "common/wepm_status.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_vocab;

namespace wepm {

class GgufBackend {
public:
    GgufBackend() = default;
    ~GgufBackend();

    GgufBackend(const GgufBackend&) = delete;
    GgufBackend& operator=(const GgufBackend&) = delete;

    Status load(const std::string& language_gguf_path, int context_size, int threads,
                bool verbose = false);
    void unload();

    bool is_loaded() const { return model_ != nullptr && ctx_ != nullptr; }
    int width() const { return width_; }
    int vocabulary() const { return vocabulary_; }
    int context_size() const { return context_size_; }
    const llama_vocab* vocab() const;

    Status lookup_embeddings(const std::vector<int32_t>& token_ids,
                             std::vector<float>& embeddings_out) const;

    // positions_zyxt has shape [4, count] in section-major order:
    // [sequence, height, width, temporal]
    Status eval(const float* embeddings, const int32_t* positions_zyxt,
                int count, bool reset, bool read_hidden,
                std::vector<float>& output_out);

private:
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    GgufTensorStore tensor_store_;
    int width_ = 0;
    int vocabulary_ = 0;
    int context_size_ = 0;
    mutable std::mutex mutex_;
};

}  // namespace wepm
