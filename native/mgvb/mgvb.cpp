#include "mgvb.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>

namespace wepm {

namespace {

struct SpatialCell {
    int temporal;
    int top;
    int left;
    int bottom;
    int right;

    int area() const { return (bottom - top) * (right - left); }
    int height() const { return bottom - top; }
    int width() const { return right - left; }

    bool operator<(const SpatialCell& o) const {
        return std::tie(temporal, top, left, bottom, right) <
               std::tie(o.temporal, o.top, o.left, o.bottom, o.right);
    }
};

std::vector<SpatialCell> partition_spatial_grid(int temporal, int height, int width, int cell_count) {
    std::vector<SpatialCell> cells;
    cells.reserve(static_cast<size_t>(cell_count));
    for (int t = 0; t < temporal; ++t) {
        cells.push_back({t, 0, 0, height, width});
    }
    while (static_cast<int>(cells.size()) < cell_count) {
        int best_idx = -1;
        std::tuple<int, int, int> best_key{-1, -1, std::numeric_limits<int>::min()};
        for (int i = 0; i < static_cast<int>(cells.size()); ++i) {
            if (cells[static_cast<size_t>(i)].area() > 1) {
                std::tuple<int, int, int> key{
                    cells[static_cast<size_t>(i)].area(),
                    std::max(cells[static_cast<size_t>(i)].height(),
                             cells[static_cast<size_t>(i)].width()),
                    -i
                };
                if (key > best_key) {
                    best_key = key;
                    best_idx = i;
                }
            }
        }
        SpatialCell c = cells[static_cast<size_t>(best_idx)];
        cells.erase(cells.begin() + best_idx);
        if (c.width() >= c.height() && c.width() > 1) {
            int mid = c.left + c.width() / 2;
            cells.push_back({c.temporal, c.top, c.left, c.bottom, mid});
            cells.push_back({c.temporal, c.top, mid, c.bottom, c.right});
        } else {
            int mid = c.top + c.height() / 2;
            cells.push_back({c.temporal, c.top, c.left, mid, c.right});
            cells.push_back({c.temporal, mid, c.left, c.bottom, c.right});
        }
    }
    std::sort(cells.begin(), cells.end());
    return cells;
}

void cell_edges(const std::vector<SpatialCell>& cells, int height, int width, int halo,
                std::vector<int>& token_indices, std::vector<int>& cell_ids) {
    token_indices.clear();
    cell_ids.clear();
    for (int cid = 0; cid < static_cast<int>(cells.size()); ++cid) {
        const auto& c = cells[static_cast<size_t>(cid)];
        int top = std::max(0, c.top - halo);
        int left = std::max(0, c.left - halo);
        int bottom = std::min(height, c.bottom + halo);
        int right = std::min(width, c.right + halo);
        int base = c.temporal * height * width;
        for (int row = top; row < bottom; ++row) {
            int start = base + row * width + left;
            int cnt = right - left;
            for (int k = 0; k < cnt; ++k) {
                token_indices.push_back(start + k);
                cell_ids.push_back(cid);
            }
        }
    }
}

void linear_no_bias(const float* x, int n_rows, int in_dim,
                    const float* w, int out_dim, float* out) {
    for (int r = 0; r < n_rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * in_dim;
        float* orow = out + static_cast<size_t>(r) * out_dim;
        for (int o = 0; o < out_dim; ++o) {
            const float* wr = w + static_cast<size_t>(o) * in_dim;
            float acc = 0.0f;
            for (int i = 0; i < in_dim; ++i) {
                acc += xr[i] * wr[i];
            }
            orow[o] = acc;
        }
    }
}

inline float gelu_erf(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

void layer_norm(const float* x, int dim, const float* w, const float* b, float eps, float* out) {
    double mean = 0.0;
    for (int i = 0; i < dim; ++i) mean += x[i];
    mean /= dim;
    double var = 0.0;
    for (int i = 0; i < dim; ++i) {
        double d = x[i] - mean;
        var += d * d;
    }
    var /= dim;
    float inv_std = static_cast<float>(1.0 / std::sqrt(var + eps));
    for (int i = 0; i < dim; ++i) {
        out[i] = ((x[i] - static_cast<float>(mean)) * inv_std) * w[i] + b[i];
    }
}

}  // namespace

void MgvbEngine::AdapterResidual::forward(const float* in, int count, float* out) const {
    std::vector<float> norm_buf(kAdapterDim);
    std::vector<float> hidden(kAdapterDim * 2);
    for (int r = 0; r < count; ++r) {
        layer_norm(in + static_cast<size_t>(r) * kAdapterDim, kAdapterDim,
                   norm_w.data(), norm_b.data(), 1e-5f, norm_buf.data());
        linear_no_bias(norm_buf.data(), 1, kAdapterDim, fc1_w.data(), kAdapterDim * 2, hidden.data());
        for (int i = 0; i < kAdapterDim * 2; ++i) {
            hidden[static_cast<size_t>(i)] = gelu_erf(hidden[static_cast<size_t>(i)]);
        }
        linear_no_bias(hidden.data(), 1, kAdapterDim * 2, fc2_w.data(), kHiddenSize,
                       out + static_cast<size_t>(r) * kHiddenSize);
    }
}

Status MgvbEngine::load(const GgufTensorStore& store) {
    auto rd = [&](const char* name, std::vector<float>& dst) -> Status {
        return store.read_tensor_f32(name, dst);
    };
    Status st;
    if (!(st = rd("unimodel.mgvb.input_norm.weight", input_norm_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.input_proj.weight", input_proj_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.query_proj.weight", query_proj_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.null_query", null_query_)).ok()) return st;

    if (!(st = rd("unimodel.mgvb.global_queries", global_queries_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.global_key.weight", global_key_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.global_value.weight", global_value_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.global_query_condition.weight", global_query_cond_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.global_residual.norm.weight", global_residual_.norm_w)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.global_residual.norm.bias", global_residual_.norm_b)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.global_residual.fc1.weight", global_residual_.fc1_w)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.global_residual.fc2.weight", global_residual_.fc2_w)).ok()) return st;

    if (!(st = rd("unimodel.mgvb.region_value.weight", region_value_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.region_query.weight", region_query_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.region_position.weight", region_pos_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.region_score.weight", region_score_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.region_residual.norm.weight", region_residual_.norm_w)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.region_residual.norm.bias", region_residual_.norm_b)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.region_residual.fc1.weight", region_residual_.fc1_w)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.region_residual.fc2.weight", region_residual_.fc2_w)).ok()) return st;

    if (!(st = rd("unimodel.mgvb.fine_value.weight", fine_value_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.fine_query.weight", fine_query_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.fine_position.weight", fine_pos_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.fine_score.weight", fine_score_w_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.fine_residual.norm.weight", fine_residual_.norm_w)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.fine_residual.norm.bias", fine_residual_.norm_b)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.fine_residual.fc1.weight", fine_residual_.fc1_w)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.fine_residual.fc2.weight", fine_residual_.fc2_w)).ok()) return st;

    if (!(st = rd("unimodel.mgvb.granularity_embedding.weight", granularity_emb_)).ok()) return st;
    if (!(st = rd("unimodel.mgvb.output_position.weight", output_pos_w_)).ok()) return st;

    loaded_ = true;
    return Status::Ok();
}

std::vector<std::array<int32_t, 3>> MgvbEngine::native_visual_positions(
    const std::array<int32_t, 3>& grid_thw, int spatial_merge_size) {
    const int t = grid_thw[0];
    const int h = grid_thw[1] / spatial_merge_size;
    const int w = grid_thw[2] / spatial_merge_size;
    std::vector<std::array<int32_t, 3>> pos;
    pos.reserve(static_cast<size_t>(t * h * w));
    for (int ft = 0; ft < t; ++ft) {
        for (int fh = 0; fh < h; ++fh) {
            for (int fw = 0; fw < w; ++fw) {
                pos.push_back({ft, fh, fw});
            }
        }
    }
    return pos;
}

Status MgvbEngine::compress(const std::vector<float>& native_features,
                            const std::array<int32_t, 3>& grid_thw,
                            const std::vector<float>& query_embedding,
                            MgvbOutput& out) const {
    if (!loaded_) {
        return Status::Error(ErrorCode::NotInitialized, "MgvbEngine not loaded");
    }
    const int temporal = grid_thw[0];
    const int height = grid_thw[1] / 2;
    const int width = grid_thw[2] / 2;
    const int expected = temporal * height * width;
    if (static_cast<int>(native_features.size()) != expected * kHiddenSize) {
        return Status::Error(ErrorCode::InvalidArgument, "MGVB native feature size mismatch");
    }

    auto native_pos = native_visual_positions(grid_thw, 2);
    if (expected <= kTokenBudget) {
        out.embeddings = native_features;
        out.positions = std::move(native_pos);
        return Status::Ok();
    }

    // 1. RMSNorm + input_proj
    std::vector<float> normed(static_cast<size_t>(expected) * kHiddenSize);
    for (int r = 0; r < expected; ++r) {
        const float* src = native_features.data() + static_cast<size_t>(r) * kHiddenSize;
        float* dst = normed.data() + static_cast<size_t>(r) * kHiddenSize;
        double sq = 0.0;
        for (int i = 0; i < kHiddenSize; ++i) sq += src[i] * src[i];
        float inv = static_cast<float>(1.0 / std::sqrt(sq / kHiddenSize + 1e-6));
        for (int i = 0; i < kHiddenSize; ++i) dst[i] = src[i] * inv * input_norm_w_[static_cast<size_t>(i)];
    }
    std::vector<float> adapter(static_cast<size_t>(expected) * kAdapterDim);
    linear_no_bias(normed.data(), expected, kHiddenSize, input_proj_w_.data(), kAdapterDim, adapter.data());

    // 2. Query
    std::vector<float> query(kAdapterDim);
    if (query_embedding.empty()) {
        query = null_query_;
    } else {
        linear_no_bias(query_embedding.data(), 1, kHiddenSize * 2,
                       query_proj_w_.data(), kAdapterDim, query.data());
    }

    // 3. Normalized coordinates [expected, 4]
    std::vector<float> norm_coords(static_cast<size_t>(expected) * 4);
    const float denom_t = static_cast<float>(std::max(temporal - 1, 1));
    const float denom_h = static_cast<float>(std::max(height - 1, 1));
    const float denom_w = static_cast<float>(std::max(width - 1, 1));
    const float area = 1.0f / static_cast<float>(std::max(height * width, 1));
    for (int i = 0; i < expected; ++i) {
        norm_coords[static_cast<size_t>(i) * 4 + 0] = native_pos[static_cast<size_t>(i)][0] / denom_t;
        norm_coords[static_cast<size_t>(i) * 4 + 1] = native_pos[static_cast<size_t>(i)][1] / denom_h;
        norm_coords[static_cast<size_t>(i) * 4 + 2] = native_pos[static_cast<size_t>(i)][2] / denom_w;
        norm_coords[static_cast<size_t>(i) * 4 + 3] = area;
    }

    // 4. Global branch (8 tokens)
    std::vector<float> q_cond(kAdapterDim);
    linear_no_bias(query.data(), 1, kAdapterDim, global_query_cond_w_.data(), kAdapterDim, q_cond.data());
    std::vector<float> cond_queries = global_queries_;
    for (int g = 0; g < kGlobalTokens; ++g) {
        for (int d = 0; d < kAdapterDim; ++d) {
            cond_queries[static_cast<size_t>(g) * kAdapterDim + d] += q_cond[static_cast<size_t>(d)];
        }
    }
    std::vector<float> g_keys(static_cast<size_t>(expected) * kAdapterDim);
    std::vector<float> g_vals(static_cast<size_t>(expected) * kAdapterDim);
    linear_no_bias(adapter.data(), expected, kAdapterDim, global_key_w_.data(), kAdapterDim, g_keys.data());
    linear_no_bias(adapter.data(), expected, kAdapterDim, global_value_w_.data(), kAdapterDim, g_vals.data());

    constexpr int kHeadDim = kAdapterDim / kNumGlobalHeads;  // 64
    const float g_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    std::vector<float> g_adapter(kGlobalTokens * kAdapterDim, 0.0f);
    std::vector<float> g_native(kGlobalTokens * kHiddenSize, 0.0f);
    std::vector<float> logits(static_cast<size_t>(expected));

    for (int g = 0; g < kGlobalTokens; ++g) {
        std::vector<float> avg_w(static_cast<size_t>(expected), 0.0f);
        for (int h = 0; h < kNumGlobalHeads; ++h) {
            const float* qh = cond_queries.data() + g * kAdapterDim + h * kHeadDim;
            float max_l = -1e30f;
            for (int n = 0; n < expected; ++n) {
                const float* kh = g_keys.data() + static_cast<size_t>(n) * kAdapterDim + h * kHeadDim;
                float dot = 0.0f;
                for (int d = 0; d < kHeadDim; ++d) dot += qh[d] * kh[d];
                logits[static_cast<size_t>(n)] = dot * g_scale;
                if (logits[static_cast<size_t>(n)] > max_l) max_l = logits[static_cast<size_t>(n)];
            }
            double sum_e = 0.0;
            for (int n = 0; n < expected; ++n) {
                logits[static_cast<size_t>(n)] = std::exp(logits[static_cast<size_t>(n)] - max_l);
                sum_e += logits[static_cast<size_t>(n)];
            }
            float* ga_dst = g_adapter.data() + g * kAdapterDim + h * kHeadDim;
            for (int n = 0; n < expected; ++n) {
                float w = static_cast<float>(logits[static_cast<size_t>(n)] / sum_e);
                avg_w[static_cast<size_t>(n)] += w / kNumGlobalHeads;
                const float* vh = g_vals.data() + static_cast<size_t>(n) * kAdapterDim + h * kHeadDim;
                for (int d = 0; d < kHeadDim; ++d) ga_dst[d] += w * vh[d];
            }
        }
        float* gn_dst = g_native.data() + g * kHiddenSize;
        for (int n = 0; n < expected; ++n) {
            float w = avg_w[static_cast<size_t>(n)];
            const float* nat = native_features.data() + static_cast<size_t>(n) * kHiddenSize;
            for (int d = 0; d < kHiddenSize; ++d) gn_dst[d] += w * nat[d];
        }
    }
    std::vector<float> g_res(kGlobalTokens * kHiddenSize);
    global_residual_.forward(g_adapter.data(), kGlobalTokens, g_res.data());
    for (size_t i = 0; i < g_native.size(); ++i) g_native[i] += g_res[i];

    // Helper for segment pooling (Region & Fine)
    auto run_segment_branch = [&](int cell_count, int halo,
                                  const std::vector<float>& val_w,
                                  const std::vector<float>& qry_w,
                                  const std::vector<float>& pos_w,
                                  const std::vector<float>& scr_w,
                                  const AdapterResidual& residual,
                                  std::vector<SpatialCell>& cells_out,
                                  std::vector<float>& tokens_out) {
        cells_out = partition_spatial_grid(temporal, height, width, cell_count);
        std::vector<int> tok_idx, seg_ids;
        cell_edges(cells_out, height, width, halo, tok_idx, seg_ids);

        std::vector<float> q_proj(kAdapterDim);
        linear_no_bias(query.data(), 1, kAdapterDim, qry_w.data(), kAdapterDim, q_proj.data());

        const int E = static_cast<int>(tok_idx.size());
        std::vector<float> edge_scores(static_cast<size_t>(E));
        std::vector<float> max_per_seg(static_cast<size_t>(cell_count), -1e30f);
        std::vector<float> sum_per_seg(static_cast<size_t>(cell_count), 0.0f);

        std::vector<float> v_edge(kAdapterDim), p_edge(kAdapterDim);
        for (int e = 0; e < E; ++e) {
            int ti = tok_idx[static_cast<size_t>(e)];
            int si = seg_ids[static_cast<size_t>(e)];
            linear_no_bias(adapter.data() + static_cast<size_t>(ti) * kAdapterDim, 1, kAdapterDim,
                           val_w.data(), kAdapterDim, v_edge.data());
            linear_no_bias(norm_coords.data() + static_cast<size_t>(ti) * 4, 1, 4,
                           pos_w.data(), kAdapterDim, p_edge.data());
            float score = 0.0f;
            for (int d = 0; d < kAdapterDim; ++d) {
                float h = std::tanh(v_edge[static_cast<size_t>(d)] +
                                    q_proj[static_cast<size_t>(d)] +
                                    p_edge[static_cast<size_t>(d)]);
                score += h * scr_w[static_cast<size_t>(d)];
            }
            edge_scores[static_cast<size_t>(e)] = score;
            if (score > max_per_seg[static_cast<size_t>(si)]) {
                max_per_seg[static_cast<size_t>(si)] = score;
            }
        }

        for (int e = 0; e < E; ++e) {
            int si = seg_ids[static_cast<size_t>(e)];
            float w = std::exp(edge_scores[static_cast<size_t>(e)] - max_per_seg[static_cast<size_t>(si)]);
            edge_scores[static_cast<size_t>(e)] = w;
            sum_per_seg[static_cast<size_t>(si)] += w;
        }

        tokens_out.assign(static_cast<size_t>(cell_count) * kHiddenSize, 0.0f);
        std::vector<float> pooled_adapter(static_cast<size_t>(cell_count) * kAdapterDim, 0.0f);
        for (int e = 0; e < E; ++e) {
            int ti = tok_idx[static_cast<size_t>(e)];
            int si = seg_ids[static_cast<size_t>(e)];
            float w = edge_scores[static_cast<size_t>(e)] / sum_per_seg[static_cast<size_t>(si)];
            float* pn = tokens_out.data() + static_cast<size_t>(si) * kHiddenSize;
            const float* sn = native_features.data() + static_cast<size_t>(ti) * kHiddenSize;
            for (int d = 0; d < kHiddenSize; ++d) pn[d] += w * sn[d];

            float* pa = pooled_adapter.data() + static_cast<size_t>(si) * kAdapterDim;
            const float* sa = adapter.data() + static_cast<size_t>(ti) * kAdapterDim;
            for (int d = 0; d < kAdapterDim; ++d) pa[d] += w * sa[d];
        }

        std::vector<float> res_out(static_cast<size_t>(cell_count) * kHiddenSize);
        residual.forward(pooled_adapter.data(), cell_count, res_out.data());
        for (size_t i = 0; i < tokens_out.size(); ++i) tokens_out[i] += res_out[i];
    };

    std::vector<SpatialCell> region_cells, fine_cells;
    std::vector<float> r_tokens, f_tokens;
    run_segment_branch(kRegionTokens, 1, region_value_w_, region_query_w_, region_pos_w_,
                       region_score_w_, region_residual_, region_cells, r_tokens);
    run_segment_branch(kFineTokens, 0, fine_value_w_, fine_query_w_, fine_pos_w_,
                       fine_score_w_, fine_residual_, fine_cells, f_tokens);

    // 5. Build positions & decorate
    out.positions.clear();
    out.positions.reserve(kTokenBudget);
    std::array<int32_t, 3> center{(temporal - 1) / 2, (height - 1) / 2, (width - 1) / 2};
    for (int g = 0; g < kGlobalTokens; ++g) out.positions.push_back(center);
    for (const auto& c : region_cells) {
        out.positions.push_back({c.temporal, (c.top + c.bottom - 1) / 2, (c.left + c.right - 1) / 2});
    }
    for (const auto& c : fine_cells) {
        out.positions.push_back({c.temporal, (c.top + c.bottom - 1) / 2, (c.left + c.right - 1) / 2});
    }

    auto decorate = [&](std::vector<float>& toks, int offset_pos, int count, int gran_id) {
        const float* g_emb = granularity_emb_.data() + static_cast<size_t>(gran_id) * kHiddenSize;
        std::vector<float> pos_feat(4, 0.0f);
        std::vector<float> pos_emb(kHiddenSize);
        for (int i = 0; i < count; ++i) {
            const auto& p = out.positions[static_cast<size_t>(offset_pos + i)];
            pos_feat[0] = p[0] / denom_t;
            pos_feat[1] = p[1] / denom_h;
            pos_feat[2] = p[2] / denom_w;
            pos_feat[3] = 0.0f;
            linear_no_bias(pos_feat.data(), 1, 4, output_pos_w_.data(), kHiddenSize, pos_emb.data());
            float* dst = toks.data() + static_cast<size_t>(i) * kHiddenSize;
            for (int d = 0; d < kHiddenSize; ++d) {
                dst[d] += g_emb[d] + pos_emb[static_cast<size_t>(d)];
            }
        }
    };

    decorate(g_native, 0, kGlobalTokens, 0);
    decorate(r_tokens, kGlobalTokens, kRegionTokens, 1);
    decorate(f_tokens, kGlobalTokens + kRegionTokens, kFineTokens, 2);

    out.embeddings.resize(kTokenBudget * kHiddenSize);
    std::memcpy(out.embeddings.data(), g_native.data(), g_native.size() * sizeof(float));
    std::memcpy(out.embeddings.data() + g_native.size(), r_tokens.data(), r_tokens.size() * sizeof(float));
    std::memcpy(out.embeddings.data() + g_native.size() + r_tokens.size(), f_tokens.data(), f_tokens.size() * sizeof(float));
    return Status::Ok();
}

}  // namespace wepm
