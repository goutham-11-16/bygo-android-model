#pragma once

#include "common/wepm_status.h"
#include "image_processor/image_processor.h"
#include "multimodal_projector/spatial_merger.h"

#include <cstdint>
#include <string>
#include <vector>

struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_context;
struct ggml_tensor;

namespace wepm {

struct VisionBlockWeights {
    ggml_tensor* norm1_w = nullptr;
    ggml_tensor* norm1_b = nullptr;
    ggml_tensor* qkv_w = nullptr;
    ggml_tensor* qkv_b = nullptr;
    ggml_tensor* proj_w = nullptr;
    ggml_tensor* proj_b = nullptr;
    ggml_tensor* norm2_w = nullptr;
    ggml_tensor* norm2_b = nullptr;
    ggml_tensor* fc1_w = nullptr;
    ggml_tensor* fc1_b = nullptr;
    ggml_tensor* fc2_w = nullptr;
    ggml_tensor* fc2_b = nullptr;
};

class VisionEncoder {
public:
    static constexpr int kDepth = 24;
    static constexpr int kHiddenSize = 1024;
    static constexpr int kIntermediateSize = 4096;
    static constexpr int kNumHeads = 16;
    static constexpr int kHeadDim = 64;
    static constexpr int kOutHiddenSize = 2048;
    static constexpr int kSpatialMergeSize = 2;
    static constexpr int kNumPosEmbeds = 2304;  // 48 x 48
    static constexpr int kNumGridPerSide = 48;

    VisionEncoder() = default;
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    Status load(const std::string& multimodal_gguf_path, int threads);
    void unload();

    bool is_loaded() const { return backend_ != nullptr; }

    // Encodes a single ProcessedImage into [native_visual_tokens, 2048] FP32 features.
    Status encode(const ProcessedImage& image, std::vector<float>& out_features);

private:
    std::vector<float> compute_pos_embed(const std::array<int32_t, 3>& grid_thw) const;
    void compute_rotary_cos_sin(const std::array<int32_t, 3>& grid_thw,
                                std::vector<float>& cos_out,
                                std::vector<float>& sin_out) const;

    ggml_backend* backend_ = nullptr;
    ggml_context* weights_ctx_ = nullptr;
    ggml_backend_buffer* weights_buf_ = nullptr;

    ggml_tensor* patch_w_ = nullptr;
    ggml_tensor* patch_b_ = nullptr;
    std::vector<float> pos_embed_table_;  // [2304, 1024] F32 on CPU
    std::vector<VisionBlockWeights> blocks_;
    SpatialMergerWeights merger_;
    int threads_ = 4;
};

}  // namespace wepm
