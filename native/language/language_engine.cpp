#include "language_engine.h"

#include <algorithm>
#include <chrono>

namespace wepm {

Status LanguageEngine::generate_text(const std::string& user_prompt, int max_new_tokens,
                                     const TokenStreamCallback& stream_cb,
                                     const CancelToken* cancel_token,
                                     GenerationResult& out) {
    if (user_prompt.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Prompt must not be empty");
    }
    const std::string formatted = Tokenizer::format_chat_prompt(user_prompt, true);
    std::vector<int32_t> ids;
    Status st = tokenizer_.encode(formatted, ids, true);
    if (!st.ok()) return st;

    const int32_t n_tokens = static_cast<int32_t>(ids.size());
    std::vector<float> embeddings;
    st = backend_.lookup_embeddings(ids, embeddings);
    if (!st.ok()) return st;

    // Text-only positions: all 4 axes [sequence, height, width, temporal] = 0..n_tokens-1
    std::vector<int32_t> positions(static_cast<size_t>(4 * n_tokens));
    for (int axis = 0; axis < 4; ++axis) {
        for (int32_t i = 0; i < n_tokens; ++i) {
            positions[static_cast<size_t>(axis * n_tokens + i)] = i;
        }
    }

    return generate_from_embeddings(embeddings, positions, n_tokens, n_tokens,
                                    max_new_tokens, stream_cb, cancel_token, out);
}

Status LanguageEngine::generate_from_embeddings(const std::vector<float>& embeddings,
                                                const std::vector<int32_t>& positions_zyxt,
                                                int32_t n_tokens,
                                                int32_t rope_start,
                                                int max_new_tokens,
                                                const TokenStreamCallback& stream_cb,
                                                const CancelToken* cancel_token,
                                                GenerationResult& out) {
    if (max_new_tokens < 1 || max_new_tokens > 512) {
        return Status::Error(ErrorCode::InvalidArgument, "max_new_tokens must be in [1, 512]");
    }
    if (n_tokens + max_new_tokens > backend_.context_size()) {
        return Status::Error(ErrorCode::ContextExceeded, "Prompt + generation exceeds context_size");
    }

    const auto t0 = std::chrono::steady_clock::now();
    out = GenerationResult{};
    out.prompt_tokens = n_tokens;
    out.finish_reason = "length";

    std::vector<float> logits;
    std::vector<float> next_emb;
    Status st = backend_.eval(embeddings.data(), positions_zyxt.data(), n_tokens,
                              /*reset=*/true, /*read_hidden=*/false, logits);
    if (!st.ok()) return st;

    constexpr float kRepetitionPenalty = 1.08f;
    constexpr size_t kRepWindow = 64;

    for (int index = 0; index < max_new_tokens; ++index) {
        if (cancel_token && cancel_token->is_cancelled()) {
            out.finish_reason = "cancelled";
            break;
        }
        // Apply light repetition penalty once per unique recent token to prevent loops
        if (!out.token_ids.empty()) {
            const size_t start = out.token_ids.size() > kRepWindow
                ? out.token_ids.size() - kRepWindow
                : 0;
            for (size_t k = start; k < out.token_ids.size(); ++k) {
                const int32_t prev = out.token_ids[k];
                bool already_seen = false;
                for (size_t j = start; j < k; ++j) {
                    if (out.token_ids[j] == prev) {
                        already_seen = true;
                        break;
                    }
                }
                if (!already_seen && prev >= 0 && static_cast<size_t>(prev) < logits.size()) {
                    float& val = logits[static_cast<size_t>(prev)];
                    val = (val > 0.0f) ? (val / kRepetitionPenalty) : (val * kRepetitionPenalty);
                }
            }
        }
        auto max_it = std::max_element(logits.begin(), logits.end());
        int32_t token = static_cast<int32_t>(std::distance(logits.begin(), max_it));
        out.token_ids.push_back(token);

        if (index == 0) {
            out.ttft_seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
        }

        if (tokenizer_.is_stop_token(token)) {
            out.finish_reason = "eos";
            break;
        }

        if (stream_cb) {
            stream_cb(tokenizer_.decode_token(token), token);
        }

        if (index + 1 == max_new_tokens) {
            break;
        }

        next_emb.clear();
        st = backend_.lookup_embeddings({token}, next_emb);
        if (!st.ok()) return st;

        int32_t pos[4] = {
            n_tokens + index,
            rope_start + index,
            rope_start + index,
            rope_start + index,
        };
        st = backend_.eval(next_emb.data(), pos, 1, /*reset=*/false, /*read_hidden=*/false, logits);
        if (!st.ok()) return st;
    }

    out.text = tokenizer_.decode(out.token_ids, /*skip_special=*/true);
    out.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    return Status::Ok();
}

}  // namespace wepm
