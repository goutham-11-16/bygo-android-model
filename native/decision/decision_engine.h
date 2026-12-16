#pragma once

#include "common/wepm_gguf_io.h"
#include "common/wepm_status.h"
#include "gguf_backend/gguf_backend.h"
#include "tokenizer/tokenizer.h"

#include <cstdint>
#include <string>
#include <vector>

namespace wepm {

enum class DecisionKind {
    Choice,
    Score,
    Noul,
};

struct DecisionCandidate {
    std::string id;
    std::string description;
};

struct DecisionRequest {
    DecisionKind kind = DecisionKind::Choice;
    std::string context;
    std::string instructions;
    std::vector<DecisionCandidate> candidates;
};

struct DecisionResult {
    std::vector<double> probabilities;
    double noul_probability = 0.0;
};

class DecisionEngine {
public:
    DecisionEngine(GgufBackend& backend, const Tokenizer& tokenizer)
        : backend_(backend), tokenizer_(tokenizer) {}

    Status load(const GgufTensorStore& multimodal_store);

    static std::string render_prompt(const DecisionRequest& req);
    const std::vector<float>& slot() const { return decision_slot_; }

    Status decide_text(const DecisionRequest& req, DecisionResult& out);

    Status decide_from_embeddings(const DecisionRequest& req,
                                  const std::vector<float>& embeddings,
                                  const std::vector<int32_t>& positions_zyxt,
                                  int32_t n_tokens,
                                  DecisionResult& out);

private:
    GgufBackend& backend_;
    const Tokenizer& tokenizer_;
    std::vector<float> decision_slot_;
    std::vector<float> decision_head_;  // [output_size, hidden_size]
    int hidden_size_ = 0;
    int output_size_ = 0;
};

}  // namespace wepm
