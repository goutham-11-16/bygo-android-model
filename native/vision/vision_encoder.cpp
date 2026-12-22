#include "vision_encoder.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace wepm {

VisionEncoder::~VisionEncoder() {
    unload();
}

void VisionEncoder::unload() {
    if (weights_buf_) {
        ggml_backend_buffer_free(weights_buf_);
        weights_buf_ = nullptr;
    }
    if (weights_ctx_) {
        ggml_free(weights_ctx_);
        weights_ctx_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    pos_embed_table_.clear();
    blocks_.clear();
}

Status VisionEncoder::load(const std::string& multimodal_gguf_path, int threads) {
    unload();
    threads_ = std::max(1, threads);

    // Mmap multimodal-BF16.gguf
    int fd = ::open(multimodal_gguf_path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::Error(ErrorCode::IoError, "Failed to open multimodal GGUF: " + multimodal_gguf_path);
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return Status::Error(ErrorCode::IoError, "Failed to stat multimodal GGUF");
    }
    const size_t mmap_size = static_cast<size_t>(st.st_size);
    void* mmap_addr = mmap(nullptr, mmap_size, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (mmap_addr == MAP_FAILED) {
        return Status::Error(ErrorCode::IoError, "Failed to mmap multimodal GGUF");
    }

    ggml_context* meta_ctx = nullptr;
    gguf_init_params params{true, &meta_ctx};
    gguf_context* gguf_ctx = gguf_init_from_file(multimodal_gguf_path.c_str(), params);
    if (!gguf_ctx || !meta_ctx) {
        if (gguf_ctx) gguf_free(gguf_ctx);
        if (meta_ctx) ggml_free(meta_ctx);
        munmap(mmap_addr, mmap_size);
        return Status::Error(ErrorCode::ModelLoadFailed, "Invalid multimodal GGUF header");
    }
    const size_t data_offset = gguf_get_data_offset(gguf_ctx);

    ggml_backend_load_all();
    backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_) {
        gguf_free(gguf_ctx);
        ggml_free(meta_ctx);
        munmap(mmap_addr, mmap_size);
        return Status::Error(ErrorCode::ModelLoadFailed, "Failed to initialize ggml CPU backend");
    }

    // Create weights context: 294 tensors + padding
    const size_t n_tensors = 300;
    ggml_init_params w_params{ggml_tensor_overhead() * n_tensors, nullptr, true};
    weights_ctx_ = ggml_init(w_params);
    if (!weights_ctx_) {
        gguf_free(gguf_ctx);
        ggml_free(meta_ctx);
        munmap(mmap_addr, mmap_size);
        unload();
        return Status::Error(ErrorCode::OutOfMemory, "Failed to init vision weights context");
    }

    struct CopyItem {
        ggml_tensor* dst = nullptr;
        const void* src = nullptr;
        ggml_type src_type = GGML_TYPE_BF16;
        int64_t nelem = 0;
        bool convert_f32 = false;
    };
    std::vector<CopyItem> copy_list;

    auto add_tensor = [&](const std::string& name, bool keep_native_weight) -> ggml_tensor* {
        const int64_t tid = gguf_find_tensor(gguf_ctx, name.c_str());
        const ggml_tensor* src_t = ggml_get_tensor(meta_ctx, name.c_str());
        if (tid < 0 || !src_t) return nullptr;
        const size_t off = data_offset + gguf_get_tensor_offset(gguf_ctx, tid);
        const void* src_ptr = static_cast<const uint8_t*>(mmap_addr) + off;
        const bool is_native_supported =
            src_t->type == GGML_TYPE_BF16 || src_t->type == GGML_TYPE_F16 ||
            src_t->type == GGML_TYPE_Q8_0 || src_t->type == GGML_TYPE_Q4_0;
        const ggml_type dst_type = (keep_native_weight && is_native_supported)
                                       ? src_t->type
                                       : GGML_TYPE_F32;
        ggml_tensor* dst = ggml_new_tensor(weights_ctx_, dst_type, ggml_n_dims(src_t), src_t->ne);
        ggml_set_name(dst, name.c_str());
        copy_list.push_back({dst, src_ptr, src_t->type, ggml_nelements(src_t),
                             dst_type == GGML_TYPE_F32 && src_t->type != GGML_TYPE_F32});
        return dst;
    };

    patch_w_ = add_tensor("model.visual.patch_embed.proj.weight", true);
    patch_b_ = add_tensor("model.visual.patch_embed.proj.bias", false);

    blocks_.resize(kDepth);
    for (int i = 0; i < kDepth; ++i) {
        const std::string p = "model.visual.blocks." + std::to_string(i) + ".";
        blocks_[i].norm1_w = add_tensor(p + "norm1.weight", false);
        blocks_[i].norm1_b = add_tensor(p + "norm1.bias", false);
        blocks_[i].qkv_w   = add_tensor(p + "attn.qkv.weight", true);
        blocks_[i].qkv_b   = add_tensor(p + "attn.qkv.bias", false);
        blocks_[i].proj_w  = add_tensor(p + "attn.proj.weight", true);
        blocks_[i].proj_b  = add_tensor(p + "attn.proj.bias", false);
        blocks_[i].norm2_w = add_tensor(p + "norm2.weight", false);
        blocks_[i].norm2_b = add_tensor(p + "norm2.bias", false);
        blocks_[i].fc1_w   = add_tensor(p + "mlp.linear_fc1.weight", true);
        blocks_[i].fc1_b   = add_tensor(p + "mlp.linear_fc1.bias", false);
        blocks_[i].fc2_w   = add_tensor(p + "mlp.linear_fc2.weight", true);
        blocks_[i].fc2_b   = add_tensor(p + "mlp.linear_fc2.bias", false);
    }

    merger_.norm_w = add_tensor("model.visual.merger.norm.weight", false);
    merger_.norm_b = add_tensor("model.visual.merger.norm.bias", false);
    merger_.fc1_w  = add_tensor("model.visual.merger.linear_fc1.weight", true);
    merger_.fc1_b  = add_tensor("model.visual.merger.linear_fc1.bias", false);
    merger_.fc2_w  = add_tensor("model.visual.merger.linear_fc2.weight", true);
    merger_.fc2_b  = add_tensor("model.visual.merger.linear_fc2.bias", false);

    // Load pos_embed.weight [2304, 1024] into CPU F32 vector
    {
        const int64_t tid = gguf_find_tensor(gguf_ctx, "model.visual.pos_embed.weight");
        const ggml_tensor* pe_t = ggml_get_tensor(meta_ctx, "model.visual.pos_embed.weight");
        if (tid < 0 || !pe_t) {
            gguf_free(gguf_ctx);
            ggml_free(meta_ctx);
            munmap(mmap_addr, mmap_size);
            unload();
            return Status::Error(ErrorCode::ModelLoadFailed, "Missing model.visual.pos_embed.weight");
        }
        const size_t off = data_offset + gguf_get_tensor_offset(gguf_ctx, tid);
        const void* src_ptr = static_cast<const uint8_t*>(mmap_addr) + off;
        const int64_t nelem = ggml_nelements(pe_t);
        pos_embed_table_.resize(static_cast<size_t>(nelem));
        if (pe_t->type == GGML_TYPE_F32) {
            std::memcpy(pos_embed_table_.data(), src_ptr, static_cast<size_t>(nelem) * sizeof(float));
        } else {
            ggml_get_type_traits(pe_t->type)->to_float(src_ptr, pos_embed_table_.data(), nelem);
        }
    }

    for (const auto& item : copy_list) {
        if (!item.dst) {
            gguf_free(gguf_ctx);
            ggml_free(meta_ctx);
            munmap(mmap_addr, mmap_size);
            unload();
            return Status::Error(ErrorCode::ModelLoadFailed, "Missing vision tensor in multimodal GGUF");
        }
    }

    weights_buf_ = ggml_backend_alloc_ctx_tensors(weights_ctx_, backend_);
    if (!weights_buf_) {
        gguf_free(gguf_ctx);
        ggml_free(meta_ctx);
        munmap(mmap_addr, mmap_size);
        unload();
        return Status::Error(ErrorCode::OutOfMemory, "Failed to allocate vision weights buffer");
    }

    std::vector<float> tmp_f32;
    for (const auto& item : copy_list) {
        if (item.convert_f32) {
            tmp_f32.resize(static_cast<size_t>(item.nelem));
            ggml_get_type_traits(item.src_type)->to_float(item.src, tmp_f32.data(), item.nelem);
            ggml_backend_tensor_set(item.dst, tmp_f32.data(), 0,
                                    static_cast<size_t>(item.nelem) * sizeof(float));
        } else {
            ggml_backend_tensor_set(item.dst, item.src, 0, ggml_nbytes(item.dst));
        }
    }

    gguf_free(gguf_ctx);
    ggml_free(meta_ctx);
    munmap(mmap_addr, mmap_size);
    return Status::Ok();
}

std::vector<float> VisionEncoder::compute_pos_embed(const std::array<int32_t, 3>& grid_thw) const {
    const int t = grid_thw[0];
    const int h = grid_thw[1];
    const int w = grid_thw[2];
    const int hw = h * w;

    std::vector<float> h_idxs(static_cast<size_t>(h));
    std::vector<float> w_idxs(static_cast<size_t>(w));
    for (int i = 0; i < h; ++i) {
        h_idxs[static_cast<size_t>(i)] = (h > 1)
            ? static_cast<float>(i) * (kNumGridPerSide - 1) / static_cast<float>(h - 1)
            : 0.0f;
    }
    for (int j = 0; j < w; ++j) {
        w_idxs[static_cast<size_t>(j)] = (w > 1)
            ? static_cast<float>(j) * (kNumGridPerSide - 1) / static_cast<float>(w - 1)
            : 0.0f;
    }

    std::vector<float> grid_embed(static_cast<size_t>(hw) * kHiddenSize, 0.0f);
    for (int r = 0; r < h; ++r) {
        const int r0 = static_cast<int>(h_idxs[static_cast<size_t>(r)]);
        const int r1 = std::min(r0 + 1, kNumGridPerSide - 1);
        const float dr = h_idxs[static_cast<size_t>(r)] - static_cast<float>(r0);
        for (int c = 0; c < w; ++c) {
            const int c0 = static_cast<int>(w_idxs[static_cast<size_t>(c)]);
            const int c1 = std::min(c0 + 1, kNumGridPerSide - 1);
            const float dc = w_idxs[static_cast<size_t>(c)] - static_cast<float>(c0);

            const int i00 = r0 * kNumGridPerSide + c0;
            const int i01 = r0 * kNumGridPerSide + c1;
            const int i10 = r1 * kNumGridPerSide + c0;
            const int i11 = r1 * kNumGridPerSide + c1;

            const float w00 = (1.0f - dr) * (1.0f - dc);
            const float w01 = (1.0f - dr) * dc;
            const float w10 = dr * (1.0f - dc);
            const float w11 = dr * dc;

            const float* e00 = pos_embed_table_.data() + static_cast<size_t>(i00) * kHiddenSize;
            const float* e01 = pos_embed_table_.data() + static_cast<size_t>(i01) * kHiddenSize;
            const float* e10 = pos_embed_table_.data() + static_cast<size_t>(i10) * kHiddenSize;
            const float* e11 = pos_embed_table_.data() + static_cast<size_t>(i11) * kHiddenSize;
            float* dst = grid_embed.data() + static_cast<size_t>(r * w + c) * kHiddenSize;

            for (int d = 0; d < kHiddenSize; ++d) {
                dst[d] = w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
            }
        }
    }

    // Permute to match (t, h // merge, merge, w // merge, merge) -> (t, h // merge, w // merge, merge, merge)
    const int mh = h / kSpatialMergeSize;
    const int mw = w / kSpatialMergeSize;
    std::vector<float> out(static_cast<size_t>(t) * hw * kHiddenSize);
    size_t dst_idx = 0;
    for (int ft = 0; ft < t; ++ft) {
        (void)ft;
        for (int bh = 0; bh < mh; ++bh) {
            for (int bw = 0; bw < mw; ++bw) {
                for (int ih = 0; ih < kSpatialMergeSize; ++ih) {
                    for (int iw = 0; iw < kSpatialMergeSize; ++iw) {
                        const int r = bh * kSpatialMergeSize + ih;
                        const int c = bw * kSpatialMergeSize + iw;
                        std::memcpy(out.data() + dst_idx * kHiddenSize,
                                    grid_embed.data() + static_cast<size_t>(r * w + c) * kHiddenSize,
                                    sizeof(float) * kHiddenSize);
                        ++dst_idx;
                    }
                }
            }
        }
    }
    return out;
}

void VisionEncoder::compute_rotary_cos_sin(const std::array<int32_t, 3>& grid_thw,
                                           std::vector<float>& cos_out,
                                           std::vector<float>& sin_out) const {
    const int t = grid_thw[0];
    const int h = grid_thw[1];
    const int w = grid_thw[2];
    const int seq_len = t * h * w;
    const int max_hw = std::max(h, w);
    constexpr int rope_dim = kHeadDim / 2;       // 32
    constexpr int half_rope = rope_dim / 2;      // 16

    std::vector<float> inv_freq(half_rope);
    for (int i = 0; i < half_rope; ++i) {
        inv_freq[static_cast<size_t>(i)] =
            1.0f / std::pow(10000.0f, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
    }

    cos_out.resize(static_cast<size_t>(seq_len) * kHeadDim);
    sin_out.resize(static_cast<size_t>(seq_len) * kHeadDim);

    const int mh = h / kSpatialMergeSize;
    const int mw = w / kSpatialMergeSize;
    size_t idx = 0;
    for (int ft = 0; ft < t; ++ft) {
        (void)ft;
        for (int bh = 0; bh < mh; ++bh) {
            for (int bw = 0; bw < mw; ++bw) {
                for (int ih = 0; ih < kSpatialMergeSize; ++ih) {
                    for (int iw = 0; iw < kSpatialMergeSize; ++iw) {
                        const int row = bh * kSpatialMergeSize + ih;
                        const int col = bw * kSpatialMergeSize + iw;
                        (void)max_hw;
                        float* cdst = cos_out.data() + idx * kHeadDim;
                        float* sdst = sin_out.data() + idx * kHeadDim;
                        for (int d = 0; d < half_rope; ++d) {
                            const float ar = static_cast<float>(row) * inv_freq[static_cast<size_t>(d)];
                            const float ac = static_cast<float>(col) * inv_freq[static_cast<size_t>(d)];
                            const float cr = std::cos(ar), sr = std::sin(ar);
                            const float cc = std::cos(ac), sc = std::sin(ac);
                            cdst[d] = cr;
                            cdst[half_rope + d] = cc;
                            cdst[rope_dim + d] = cr;
                            cdst[rope_dim + half_rope + d] = cc;
                            sdst[d] = sr;
                            sdst[half_rope + d] = sc;
                            sdst[rope_dim + d] = sr;
                            sdst[rope_dim + half_rope + d] = sc;
                        }
                        ++idx;
                    }
                }
            }
        }
    }
}

Status VisionEncoder::encode(const ProcessedImage& image, std::vector<float>& out_features) {
    if (!is_loaded()) {
        return Status::Error(ErrorCode::NotInitialized, "VisionEncoder not loaded");
    }
    const int seq_len = image.num_patches();
    if (seq_len < 4 || seq_len % 4 != 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid vision patch count");
    }

    const std::vector<float> pos_emb = compute_pos_embed(image.grid_thw);
    std::vector<float> cos_vec, sin_vec;
    compute_rotary_cos_sin(image.grid_thw, cos_vec, sin_vec);

    // Build compute graph
    const size_t max_nodes = 4096;
    const size_t buf_size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    std::vector<uint8_t> graph_mem(buf_size);
    ggml_init_params g_params{buf_size, graph_mem.data(), true};
    ggml_context* ctx = ggml_init(g_params);
    if (!ctx) {
        return Status::Error(ErrorCode::OutOfMemory, "Failed to init vision graph context");
    }

    ggml_tensor* pixels_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1536, seq_len);
    ggml_set_input(pixels_in);
    ggml_tensor* pos_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHiddenSize, seq_len);
    ggml_set_input(pos_in);
    ggml_tensor* cos_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kHeadDim, 1, seq_len);
    ggml_set_input(cos_in);
    ggml_tensor* sin_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kHeadDim, 1, seq_len);
    ggml_set_input(sin_in);

    // Patch embed + pos embed
    ggml_tensor* h = ggml_add(ctx, ggml_mul_mat(ctx, patch_w_, pixels_in), patch_b_);
    h = ggml_add(ctx, h, pos_in);

    constexpr float kAttnScale = 0.125f;  // 1 / sqrt(64)

    for (int i = 0; i < kDepth; ++i) {
        const auto& b = blocks_[static_cast<size_t>(i)];

        // norm1
        ggml_tensor* n1 = ggml_norm(ctx, h, 1e-6f);
        n1 = ggml_add(ctx, ggml_mul(ctx, n1, b.norm1_w), b.norm1_b);

        // qkv: [3072, seq_len] -> [64, 16, 3, seq_len]
        ggml_tensor* qkv = ggml_add(ctx, ggml_mul_mat(ctx, b.qkv_w, n1), b.qkv_b);
        ggml_tensor* qkv_4d = ggml_reshape_4d(ctx, qkv, kHeadDim, kNumHeads, 3, seq_len);

        // Extract q, k, v each [64, 16, seq_len] with stride across dim2=3
        const size_t slice_stride = static_cast<size_t>(kHeadDim) * kNumHeads * sizeof(float);
        ggml_tensor* q = ggml_cont(ctx, ggml_view_3d(ctx, qkv_4d, kHeadDim, kNumHeads, seq_len,
                                                     qkv_4d->nb[1], qkv_4d->nb[3], 0));
        ggml_tensor* k = ggml_cont(ctx, ggml_view_3d(ctx, qkv_4d, kHeadDim, kNumHeads, seq_len,
                                                     qkv_4d->nb[1], qkv_4d->nb[3], slice_stride));
        ggml_tensor* v = ggml_cont(ctx, ggml_view_3d(ctx, qkv_4d, kHeadDim, kNumHeads, seq_len,
                                                     qkv_4d->nb[1], qkv_4d->nb[3], 2 * slice_stride));

        // Apply 2D Vision RoPE to q and k
        auto apply_rope = [&](ggml_tensor* t) -> ggml_tensor* {
            ggml_tensor* lo = ggml_view_3d(ctx, t, kHeadDim / 2, kNumHeads, seq_len,
                                           t->nb[1], t->nb[2], 0);
            ggml_tensor* hi = ggml_view_3d(ctx, t, kHeadDim / 2, kNumHeads, seq_len,
                                           t->nb[1], t->nb[2], (kHeadDim / 2) * sizeof(float));
            ggml_tensor* rot = ggml_concat(ctx, ggml_neg(ctx, hi), lo, 0);
            return ggml_add(ctx, ggml_mul(ctx, t, cos_in), ggml_mul(ctx, rot, sin_in));
        };

        ggml_tensor* q_emb = apply_rope(q);
        ggml_tensor* k_emb = apply_rope(k);

        // Attention via tiled FlashAttention (O(seq_len) memory): [64, seq_len, 16]
        ggml_tensor* q_perm = ggml_cont(ctx, ggml_permute(ctx, q_emb, 0, 2, 1, 3));
        ggml_tensor* k_perm = ggml_cont(ctx, ggml_permute(ctx, k_emb, 0, 2, 1, 3));
        ggml_tensor* v_perm = ggml_cont(ctx, ggml_permute(ctx, v, 0, 2, 1, 3));

        // ggml_flash_attn_ext outputs [64, 16, seq_len, 1] directly
        ggml_tensor* attn_out = ggml_flash_attn_ext(ctx, q_perm, k_perm, v_perm,
                                                    nullptr, kAttnScale, 0.0f, 0.0f);
        ggml_tensor* attn_flat = ggml_reshape_2d(ctx, attn_out, kHiddenSize, seq_len);

        ggml_tensor* attn_proj = ggml_add(ctx, ggml_mul_mat(ctx, b.proj_w, attn_flat), b.proj_b);
        h = ggml_add(ctx, h, attn_proj);

        // MLP
        ggml_tensor* n2 = ggml_norm(ctx, h, 1e-6f);
        n2 = ggml_add(ctx, ggml_mul(ctx, n2, b.norm2_w), b.norm2_b);
        ggml_tensor* fc1 = ggml_gelu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, b.fc1_w, n2), b.fc1_b));
        ggml_tensor* fc2 = ggml_add(ctx, ggml_mul_mat(ctx, b.fc2_w, fc1), b.fc2_b);
        h = ggml_add(ctx, h, fc2);
    }

    ggml_tensor* merged = build_spatial_merger_graph(ctx, h, merger_);
    ggml_set_output(merged);

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, max_nodes, false);
    ggml_build_forward_expand(gf, merged);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    if (!ggml_gallocr_alloc_graph(allocr, gf)) {
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return Status::Error(ErrorCode::OutOfMemory, "Failed to allocate vision compute graph");
    }

    ggml_backend_tensor_set(pixels_in, image.pixel_values.data(), 0,
                            image.pixel_values.size() * sizeof(float));
    ggml_backend_tensor_set(pos_in, pos_emb.data(), 0, pos_emb.size() * sizeof(float));
    ggml_backend_tensor_set(cos_in, cos_vec.data(), 0, cos_vec.size() * sizeof(float));
    ggml_backend_tensor_set(sin_in, sin_vec.data(), 0, sin_vec.size() * sizeof(float));

    {
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_));
        auto set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
        if (set_n_threads) {
            set_n_threads(backend_, threads_);
        }
    }

    if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
        ggml_gallocr_free(allocr);
        ggml_free(ctx);
        return Status::Error(ErrorCode::InferenceFailed, "Vision ggml_backend_graph_compute failed");
    }

    const int64_t out_nelem = ggml_nelements(merged);
    out_features.resize(static_cast<size_t>(out_nelem));
    ggml_backend_tensor_get(merged, out_features.data(), 0,
                            static_cast<size_t>(out_nelem) * sizeof(float));

    ggml_gallocr_free(allocr);
    ggml_free(ctx);
    return Status::Ok();
}

}  // namespace wepm
