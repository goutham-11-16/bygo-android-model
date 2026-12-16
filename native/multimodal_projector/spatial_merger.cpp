#include "spatial_merger.h"

#include "ggml.h"

namespace wepm {

ggml_tensor* build_spatial_merger_graph(ggml_context* ctx,
                                        ggml_tensor* x,
                                        const SpatialMergerWeights& w) {
    // 1. Pre-merge LayerNorm over 1024 channels
    ggml_tensor* cur = ggml_norm(ctx, x, 1e-6f);
    cur = ggml_mul(ctx, cur, w.norm_w);
    cur = ggml_add(ctx, cur, w.norm_b);

    // 2. Reshape [1024, seq_len] -> [4096, seq_len / 4]
    const int64_t merged_tokens = x->ne[1] / 4;
    cur = ggml_reshape_2d(ctx, cur, 4096, merged_tokens);

    // 3. Linear 4096 -> 4096 + GELU(erf)
    cur = ggml_mul_mat(ctx, w.fc1_w, cur);
    cur = ggml_add(ctx, cur, w.fc1_b);
    cur = ggml_gelu_erf(ctx, cur);

    // 4. Linear 4096 -> 2048
    cur = ggml_mul_mat(ctx, w.fc2_w, cur);
    cur = ggml_add(ctx, cur, w.fc2_b);
    return cur;
}

}  // namespace wepm
