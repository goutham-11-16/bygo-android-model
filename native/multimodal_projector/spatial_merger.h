#pragma once

#include "common/wepm_status.h"

struct ggml_context;
struct ggml_tensor;

namespace wepm {

struct SpatialMergerWeights {
    ggml_tensor* norm_w = nullptr;      // [1024] F32
    ggml_tensor* norm_b = nullptr;      // [1024] F32
    ggml_tensor* fc1_w = nullptr;       // [4096, 4096] BF16
    ggml_tensor* fc1_b = nullptr;       // [4096] F32
    ggml_tensor* fc2_w = nullptr;       // [2048, 4096] BF16
    ggml_tensor* fc2_b = nullptr;       // [2048] F32
};

// Appends Qwen3_5VisionPatchMerger (use_postshuffle_norm=False) ops to ggml_ctx.
// Input x has shape [1024, seq_len] (ggml ne[0]=1024, ne[1]=seq_len).
// Returns tensor of shape [2048, seq_len / 4].
ggml_tensor* build_spatial_merger_graph(ggml_context* ctx,
                                        ggml_tensor* x,
                                        const SpatialMergerWeights& w);

}  // namespace wepm
