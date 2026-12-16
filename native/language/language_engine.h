#pragma once

#include "common/wepm_status.h"
#include "gguf_backend/gguf_backend.h"
#include "tokenizer/tokenizer.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace wepm {

struct GenerationResult {
    std::string text;
    std::vector<int32_t> token_ids;
    std::string finish_reason;  // "eos", "length", "cancelled"
    int32_t prompt_tokens = 0;
    double seconds = 0.0;
    double ttft_seconds = 0.0;
};

using TokenStreamCallback = std::function<void(const std::string& piece, int32_t token_id)>;

class LanguageEngine {
public:
    LanguageEngine(GgufBackend& backend, const Tokenizer& tokenizer)
        : backend_(backend), tokenizer_(tokenizer) {}

    Status generate_text(const std::string& user_prompt, int max_new_tokens,
                         const TokenStreamCallback& stream_cb,
                         const CancelToken* cancel_token,
                         GenerationResult& out);

    Status generate_from_embeddings(const std::vector<float>& embeddings,
                                    const std::vector<int32_t>& positions_zyxt,
                                    int32_t n_tokens,
                                    int32_t rope_start,
                                    int max_new_tokens,
                                    const TokenStreamCallback& stream_cb,
                                    const CancelToken* cancel_token,
                                    GenerationResult& out);

private:
    GgufBackend& backend_;
    const Tokenizer& tokenizer_;
};

}  // namespace wepm
