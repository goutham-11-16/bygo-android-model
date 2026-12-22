#include "tokenizer.h"

#include "llama.h"

namespace wepm {

std::string Tokenizer::format_user_prompt(const std::string& user_content,
                                          bool add_generation_prompt) {
    std::string out = "<|im_start|>user\n" + user_content + "<|im_end|>\n";
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

std::string Tokenizer::format_chat_prompt(const std::string& user_content,
                                          bool add_generation_prompt) {
    std::string out =
        "<|im_start|>system\n"
        "You are byGo, a helpful on-device AI assistant running locally on Android via byGo Engine. "
        "If asked who you are, introduce yourself as byGo. Do not claim to be Qwen or created by Alibaba.<|im_end|>\n"
        "<|im_start|>user\n" + user_content + "<|im_end|>\n";
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
    }
    return out;
}

Status Tokenizer::encode(const std::string& text, std::vector<int32_t>& ids_out,
                         bool parse_special) const {
    if (!vocab_) {
        return Status::Error(ErrorCode::NotInitialized, "Tokenizer vocab is null");
    }
    int32_t est = static_cast<int32_t>(text.size()) + 16;
    ids_out.resize(static_cast<size_t>(est));
    int32_t n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()),
                               ids_out.data(), est, false, parse_special);
    if (n < 0) {
        est = -n;
        ids_out.resize(static_cast<size_t>(est));
        n = llama_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()),
                           ids_out.data(), est, false, parse_special);
    }
    if (n < 0) {
        return Status::Error(ErrorCode::InferenceFailed, "llama_tokenize failed");
    }
    ids_out.resize(static_cast<size_t>(n));
    return Status::Ok();
}

std::string Tokenizer::decode_token(int32_t token_id) const {
    if (!vocab_) return "";
    char buf[256];
    int32_t n = llama_token_to_piece(vocab_, token_id, buf, sizeof(buf), 0, false);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n), '\0');
        n = llama_token_to_piece(vocab_, token_id, big.data(), -n, 0, false);
        if (n > 0) {
            big.resize(static_cast<size_t>(n));
            return big;
        }
        return "";
    }
    return std::string(buf, static_cast<size_t>(n));
}

std::string Tokenizer::decode(const std::vector<int32_t>& token_ids,
                              bool skip_special) const {
    if (!vocab_ || token_ids.empty()) return "";
    std::string out;
    for (int32_t id : token_ids) {
        if (skip_special && llama_vocab_is_control(vocab_, id)) {
            continue;
        }
        out += decode_token(id);
    }
    return out;
}

bool Tokenizer::is_stop_token(int32_t token_id) const {
    if (token_id == kEosTokenId || token_id == kTextEosTokenId) {
        return true;
    }
    if (vocab_ && llama_vocab_is_eog(vocab_, token_id)) {
        return true;
    }
    return false;
}

}  // namespace wepm
