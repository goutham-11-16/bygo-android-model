#include "decision_engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

namespace wepm {

namespace {
std::string json_escape_string(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += "\"";
    return out;
}
}  // namespace

Status DecisionEngine::load(const GgufTensorStore& multimodal_store) {
    std::vector<int64_t> slot_shape, head_shape;
    Status st = multimodal_store.read_tensor_f32("unimodel.slot_pooler.decision_slot",
                                                 decision_slot_, &slot_shape);
    if (!st.ok()) return st;

    st = multimodal_store.read_tensor_f32("unimodel.decision_head.output.weight",
                                          decision_head_, &head_shape);
    if (!st.ok()) return st;

    if (slot_shape.size() != 1 || head_shape.size() != 2 ||
        head_shape[1] != slot_shape[0]) {
        return Status::Error(ErrorCode::ModelLoadFailed, "Decision slot/head shape mismatch");
    }
    hidden_size_ = static_cast<int>(slot_shape[0]);
    output_size_ = static_cast<int>(head_shape[0]);
    return Status::Ok();
}

std::string DecisionEngine::render_prompt(const DecisionRequest& req) {
    std::string kind_str = "choice";
    if (req.kind == DecisionKind::Score) kind_str = "score";
    else if (req.kind == DecisionKind::Noul) kind_str = "noul";

    std::ostringstream oss;
    oss << "Evaluate the candidates using the context and instructions.\n"
        << "Context:\n" << req.context << "\n"
        << "Decision type: " << kind_str << "\n"
        << "Instructions:\n" << req.instructions << "\n"
        << "Candidates:";

    if (req.kind == DecisionKind::Noul) {
        oss << "\n0: \"No / false\"\n1: \"Yes / true\"";
    } else {
        for (size_t i = 0; i < req.candidates.size(); ++i) {
            oss << "\n" << i << ": ";
            if (req.kind == DecisionKind::Choice) {
                oss << "id=" << json_escape_string(req.candidates[i].id)
                    << " description=";
            }
            oss << json_escape_string(req.candidates[i].description);
        }
    }
    return oss.str();
}

Status DecisionEngine::decide_text(const DecisionRequest& req, DecisionResult& out) {
    const size_t count = (req.kind == DecisionKind::Noul) ? 2 : req.candidates.size();
    if (count < 2 || static_cast<int>(count) > output_size_) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid candidate count");
    }
    const std::string rendered = render_prompt(req);
    const std::string formatted = Tokenizer::format_user_prompt(rendered, /*add_generation_prompt=*/false);

    std::vector<int32_t> ids;
    Status st = tokenizer_.encode(formatted, ids, true);
    if (!st.ok()) return st;

    ids.push_back(Tokenizer::kPadTokenId);
    const int32_t n_tokens = static_cast<int32_t>(ids.size());

    std::vector<float> embeddings;
    st = backend_.lookup_embeddings(ids, embeddings);
    if (!st.ok()) return st;

    std::memcpy(embeddings.data() + static_cast<size_t>(n_tokens - 1) * hidden_size_,
                decision_slot_.data(),
                sizeof(float) * static_cast<size_t>(hidden_size_));

    std::vector<int32_t> positions(static_cast<size_t>(4 * n_tokens));
    for (int axis = 0; axis < 4; ++axis) {
        for (int32_t i = 0; i < n_tokens; ++i) {
            positions[static_cast<size_t>(axis * n_tokens + i)] = i;
        }
    }

    return decide_from_embeddings(req, embeddings, positions, n_tokens, out);
}

Status DecisionEngine::decide_from_embeddings(const DecisionRequest& req,
                                              const std::vector<float>& embeddings,
                                              const std::vector<int32_t>& positions_zyxt,
                                              int32_t n_tokens,
                                              DecisionResult& out) {
    const size_t count = (req.kind == DecisionKind::Noul) ? 2 : req.candidates.size();
    if (count < 2 || static_cast<int>(count) > output_size_) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid candidate count");
    }

    std::vector<float> hidden;
    Status st = backend_.eval(embeddings.data(), positions_zyxt.data(), n_tokens,
                              /*reset=*/true, /*read_hidden=*/true, hidden);
    if (!st.ok()) return st;

    std::vector<double> logits(count);
    double max_logit = -1e300;
    for (size_t r = 0; r < count; ++r) {
        const float* w = decision_head_.data() + r * static_cast<size_t>(hidden_size_);
        double acc = 0.0;
        for (int c = 0; c < hidden_size_; ++c) {
            acc += static_cast<double>(hidden[static_cast<size_t>(c)]) * static_cast<double>(w[c]);
        }
        if (!std::isfinite(acc)) {
            return Status::Error(ErrorCode::InferenceFailed, "Non-finite decision logit");
        }
        logits[r] = acc;
        if (acc > max_logit) max_logit = acc;
    }

    out.probabilities.resize(count);
    double sum_exp = 0.0;
    for (size_t r = 0; r < count; ++r) {
        out.probabilities[r] = std::exp(logits[r] - max_logit);
        sum_exp += out.probabilities[r];
    }
    for (size_t r = 0; r < count; ++r) {
        out.probabilities[r] /= sum_exp;
    }
    if (req.kind == DecisionKind::Noul) {
        out.noul_probability = out.probabilities[1];
    }
    return Status::Ok();
}

}  // namespace wepm
