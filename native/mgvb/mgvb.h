#pragma once

#include "common/wepm_gguf_io.h"
#include "common/wepm_status.h"

#include <array>
#include <cstdint>
#include <vector>

namespace wepm {

struct MgvbOutput {
    std::vector<float> embeddings;            // [compact_tokens, 2048]
    std::vector<std::array<int32_t, 3>> positions;  // [compact_tokens] (t, h, w)
};

class MgvbEngine {
public:
    static constexpr int kHiddenSize = 2048;
    static constexpr int kAdapterDim = 512;
    static constexpr int kTokenBudget = 512;
    static constexpr int kGlobalTokens = 8;
    static constexpr int kRegionTokens = 64;
    static constexpr int kFineTokens = kTokenBudget - kGlobalTokens - kRegionTokens;  // 440
    static constexpr int kNumGlobalHeads = 8;

    Status load(const GgufTensorStore& multimodal_store);

    // Compresses native visual features [native_tokens, 2048] for one image.
    // query_embedding may be empty (uses null_query) or length 2 * 2048 = 4096.
    Status compress(const std::vector<float>& native_features,
                    const std::array<int32_t, 3>& grid_thw,
                    const std::vector<float>& query_embedding,
                    MgvbOutput& out) const;

    static std::vector<std::array<int32_t, 3>> native_visual_positions(
        const std::array<int32_t, 3>& grid_thw, int spatial_merge_size = 2);

private:
    struct AdapterResidual {
        std::vector<float> norm_w;  // [512]
        std::vector<float> norm_b;  // [512]
        std::vector<float> fc1_w;   // [1024, 512]
        std::vector<float> fc2_w;   // [2048, 1024]

        void forward(const float* in, int count, float* out) const;
    };

    std::vector<float> input_norm_w_;            // [2048]
    std::vector<float> input_proj_w_;            // [512, 2048]
    std::vector<float> query_proj_w_;            // [512, 4096]
    std::vector<float> null_query_;              // [512]

    std::vector<float> global_queries_;          // [8, 512]
    std::vector<float> global_key_w_;            // [512, 512]
    std::vector<float> global_value_w_;          // [512, 512]
    std::vector<float> global_query_cond_w_;     // [512, 512]
    AdapterResidual global_residual_;

    std::vector<float> region_value_w_;          // [512, 512]
    std::vector<float> region_query_w_;          // [512, 512]
    std::vector<float> region_pos_w_;            // [512, 4]
    std::vector<float> region_score_w_;          // [1, 512]
    AdapterResidual region_residual_;

    std::vector<float> fine_value_w_;            // [512, 512]
    std::vector<float> fine_query_w_;            // [512, 512]
    std::vector<float> fine_pos_w_;              // [512, 4]
    std::vector<float> fine_score_w_;            // [1, 512]
    AdapterResidual fine_residual_;

    std::vector<float> granularity_emb_;         // [3, 2048]
    std::vector<float> output_pos_w_;            // [2048, 4]
    bool loaded_ = false;
};

}  // namespace wepm
