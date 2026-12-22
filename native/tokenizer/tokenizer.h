#pragma once

#include "common/wepm_status.h"

#include <cstdint>
#include <string>
#include <vector>

struct llama_vocab;

namespace wepm {

class Tokenizer {
public:
    static constexpr int32_t kEosTokenId = 248046;
    static constexpr int32_t kTextEosTokenId = 248044;
    static constexpr int32_t kPadTokenId = 248044;
    static constexpr int32_t kVisionStartTokenId = 248053;
    static constexpr int32_t kVisionEndTokenId = 248054;
    static constexpr int32_t kImageTokenId = 248056;
    static constexpr int32_t kVideoTokenId = 248057;

    explicit Tokenizer(const llama_vocab* vocab = nullptr) : vocab_(vocab) {}

    void set_vocab(const llama_vocab* vocab) { vocab_ = vocab; }

    static std::string format_user_prompt(const std::string& user_content,
                                          bool add_generation_prompt);
    static std::string format_chat_prompt(const std::string& user_content,
                                          bool add_generation_prompt);

    Status encode(const std::string& text, std::vector<int32_t>& ids_out,
                  bool parse_special = true) const;

    std::string decode_token(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& token_ids,
                       bool skip_special = true) const;

    bool is_stop_token(int32_t token_id) const;

private:
    const llama_vocab* vocab_ = nullptr;
};

}  // namespace wepm
