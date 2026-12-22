#include "image_processor.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#include "stb_image.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

namespace wepm {

namespace {

inline float cubic_weight(float x) {
    // Keys bicubic with a = -0.5 (matches PIL Image.Resampling.BICUBIC)
    constexpr float a = -0.5f;
    x = std::fabs(x);
    if (x < 1.0f) {
        return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    }
    if (x < 2.0f) {
        return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    }
    return 0.0f;
}

std::vector<uint8_t> resize_bicubic_rgb(const uint8_t* src, int src_w, int src_h,
                                        int dst_w, int dst_h) {
    if (src_w == dst_w && src_h == dst_h) {
        return std::vector<uint8_t>(src, src + static_cast<size_t>(src_w) * src_h * 3);
    }

    // Separable horizontal pass -> float buffer [src_h, dst_w, 3]
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float support_x = (scale_x > 1.0f) ? 2.0f * scale_x : 2.0f;
    const float inv_scale_x = (scale_x > 1.0f) ? 1.0f / scale_x : 1.0f;

    for (int dx = 0; dx < dst_w; ++dx) {
        const float cx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
        const int x0 = static_cast<int>(std::floor(cx - support_x)) + 1;
        const int x1 = static_cast<int>(std::floor(cx + support_x));

        std::vector<float> weights(static_cast<size_t>(x1 - x0 + 1));
        float wsum = 0.0f;
        for (int sx = x0; sx <= x1; ++sx) {
            float w = cubic_weight((static_cast<float>(sx) - cx) * inv_scale_x);
            weights[static_cast<size_t>(sx - x0)] = w;
            wsum += w;
        }
        if (wsum != 0.0f) {
            for (float& w : weights) w /= wsum;
        }

        for (int y = 0; y < src_h; ++y) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            const uint8_t* row = src + static_cast<size_t>(y) * src_w * 3;
            for (int sx = x0; sx <= x1; ++sx) {
                const int csx = std::clamp(sx, 0, src_w - 1);
                const float w = weights[static_cast<size_t>(sx - x0)];
                r += w * static_cast<float>(row[csx * 3 + 0]);
                g += w * static_cast<float>(row[csx * 3 + 1]);
                b += w * static_cast<float>(row[csx * 3 + 2]);
            }
            float* out_px = tmp.data() + (static_cast<size_t>(y) * dst_w + dx) * 3;
            out_px[0] = r;
            out_px[1] = g;
            out_px[2] = b;
        }
    }

    // Vertical pass -> uint8 [dst_h, dst_w, 3]
    std::vector<uint8_t> dst(static_cast<size_t>(dst_h) * dst_w * 3);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float support_y = (scale_y > 1.0f) ? 2.0f * scale_y : 2.0f;
    const float inv_scale_y = (scale_y > 1.0f) ? 1.0f / scale_y : 1.0f;

    for (int dy = 0; dy < dst_h; ++dy) {
        const float cy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        const int y0 = static_cast<int>(std::floor(cy - support_y)) + 1;
        const int y1 = static_cast<int>(std::floor(cy + support_y));

        std::vector<float> weights(static_cast<size_t>(y1 - y0 + 1));
        float wsum = 0.0f;
        for (int sy = y0; sy <= y1; ++sy) {
            float w = cubic_weight((static_cast<float>(sy) - cy) * inv_scale_y);
            weights[static_cast<size_t>(sy - y0)] = w;
            wsum += w;
        }
        if (wsum != 0.0f) {
            for (float& w : weights) w /= wsum;
        }

        uint8_t* out_row = dst.data() + static_cast<size_t>(dy) * dst_w * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int sy = y0; sy <= y1; ++sy) {
                const int csy = std::clamp(sy, 0, src_h - 1);
                const float w = weights[static_cast<size_t>(sy - y0)];
                const float* in_px = tmp.data() + (static_cast<size_t>(csy) * dst_w + dx) * 3;
                r += w * in_px[0];
                g += w * in_px[1];
                b += w * in_px[2];
            }
            out_row[dx * 3 + 0] = static_cast<uint8_t>(std::clamp(std::lround(r), 0L, 255L));
            out_row[dx * 3 + 1] = static_cast<uint8_t>(std::clamp(std::lround(g), 0L, 255L));
            out_row[dx * 3 + 2] = static_cast<uint8_t>(std::clamp(std::lround(b), 0L, 255L));
        }
    }
    return dst;
}

std::pair<int, int> smart_resize_dims(int height, int width, int factor,
                                      int min_pixels, int max_pixels) {
    int h_bar = static_cast<int>(std::llround(static_cast<double>(height) / factor)) * factor;
    int w_bar = static_cast<int>(std::llround(static_cast<double>(width) / factor)) * factor;
    if (h_bar == 0) h_bar = factor;
    if (w_bar == 0) w_bar = factor;
    const double area = static_cast<double>(height) * static_cast<double>(width);
    if (static_cast<double>(h_bar) * w_bar > max_pixels) {
        const double beta = std::sqrt(area / max_pixels);
        h_bar = std::max(factor, static_cast<int>(std::floor(height / beta / factor)) * factor);
        w_bar = std::max(factor, static_cast<int>(std::floor(width / beta / factor)) * factor);
    } else if (static_cast<double>(h_bar) * w_bar < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / area);
        h_bar = static_cast<int>(std::ceil(height * beta / factor)) * factor;
        w_bar = static_cast<int>(std::ceil(width * beta / factor)) * factor;
    }
    return {h_bar, w_bar};
}

}  // namespace

Status ImageProcessor::process_file(const std::string& path, ProcessedImage& out) {
    int w = 0, h = 0, ch = 0;
    uint8_t* data = stbi_load(path.c_str(), &w, &h, &ch, 3);
    if (!data) {
        return Status::Error(ErrorCode::IoError,
                             std::string("Failed to decode image file: ") + path +
                             " (" + (stbi_failure_reason() ? stbi_failure_reason() : "unknown") + ")");
    }
    Status st = process_rgb(data, w, h, out);
    stbi_image_free(data);
    return st;
}

namespace {
std::atomic<int> g_max_pixels{ImageProcessor::kMaxPixels};
}  // namespace

void ImageProcessor::set_max_pixels(int max_pixels) {
    g_max_pixels.store(std::max(kMinPixels, max_pixels));
}

int ImageProcessor::max_pixels() {
    return g_max_pixels.load();
}

Status ImageProcessor::process_bytes(const uint8_t* data, size_t size, ProcessedImage& out) {
    if (!data || size == 0) {
        return Status::Error(ErrorCode::InvalidArgument, "Empty image bytes");
    }
    int w = 0, h = 0, ch = 0;
    uint8_t* rgb = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &ch, 3);
    if (!rgb) {
        return Status::Error(ErrorCode::InvalidArgument,
                             std::string("Failed to decode image bytes: ") +
                             (stbi_failure_reason() ? stbi_failure_reason() : "unknown"));
    }
    Status st = process_rgb(rgb, w, h, out);
    stbi_image_free(rgb);
    return st;
}

Status ImageProcessor::process_rgb(const uint8_t* rgb, int width, int height, ProcessedImage& out) {
    if (!rgb || width < 1 || height < 1) {
        return Status::Error(ErrorCode::InvalidArgument, "Image dimensions must be positive");
    }

    // 1. prepare_model_image(max_long_edge=1500)
    const int long_edge = std::max(width, height);
    const double scale = (long_edge > kMaxLongEdge)
                             ? static_cast<double>(kMaxLongEdge) / static_cast<double>(long_edge)
                             : 1.0;
    const int res_w = std::max(1, static_cast<int>(std::llround(width * scale)));
    const int res_h = std::max(1, static_cast<int>(std::llround(height * scale)));

    std::vector<uint8_t> prepared = resize_bicubic_rgb(rgb, width, height, res_w, res_h);

    const int pad_w = std::max(res_w, static_cast<int>(std::ceil(res_h / 200.0)));
    const int pad_h = std::max(res_h, static_cast<int>(std::ceil(res_w / 200.0)));
    if (pad_w != res_w || pad_h != res_h) {
        std::vector<uint8_t> padded(static_cast<size_t>(pad_w) * pad_h * 3, 255);
        for (int y = 0; y < res_h; ++y) {
            std::memcpy(padded.data() + static_cast<size_t>(y) * pad_w * 3,
                        prepared.data() + static_cast<size_t>(y) * res_w * 3,
                        static_cast<size_t>(res_w) * 3);
        }
        prepared = std::move(padded);
    }

    // 2. Qwen2VL smart_resize (factor = patch_size * merge_size = 32)
    const int factor = kPatchSize * kMergeSize;
    const int active_max_pixels = g_max_pixels.load();
    auto [smart_h, smart_w] = smart_resize_dims(pad_h, pad_w, factor, kMinPixels, active_max_pixels);
    std::vector<uint8_t> final_rgb = resize_bicubic_rgb(prepared.data(), pad_w, pad_h, smart_w, smart_h);

    const int grid_t = 1;
    const int grid_h = smart_h / kPatchSize;
    const int grid_w = smart_w / kPatchSize;
    const int merged_h = grid_h / kMergeSize;
    const int merged_w = grid_w / kMergeSize;
    const int num_patches = grid_t * grid_h * grid_w;
    constexpr int kPatchDim = 3 * kTemporalPatchSize * kPatchSize * kPatchSize;  // 1536

    out.grid_thw = {grid_t, grid_h, grid_w};
    out.pixel_values.resize(static_cast<size_t>(num_patches) * kPatchDim);

    // Rescale [0, 255] -> [-1.0, 1.0] and reorder into
    // [grid_t, merged_h, merged_w, merge_h, merge_w, C=3, temporal=2, patch_h=16, patch_w=16]
    size_t patch_idx = 0;
    for (int mh = 0; mh < merged_h; ++mh) {
        for (int mw = 0; mw < merged_w; ++mw) {
            for (int ih = 0; ih < kMergeSize; ++ih) {
                for (int iw = 0; iw < kMergeSize; ++iw) {
                    const int ph = mh * kMergeSize + ih;
                    const int pw = mw * kMergeSize + iw;
                    const int y0 = ph * kPatchSize;
                    const int x0 = pw * kPatchSize;
                    float* dst = out.pixel_values.data() + patch_idx * kPatchDim;

                    for (int c = 0; c < 3; ++c) {
                        for (int tp = 0; tp < kTemporalPatchSize; ++tp) {
                            for (int py = 0; py < kPatchSize; ++py) {
                                const uint8_t* row = final_rgb.data() +
                                    (static_cast<size_t>(y0 + py) * smart_w + x0) * 3;
                                for (int px = 0; px < kPatchSize; ++px) {
                                    const float val = (static_cast<float>(row[px * 3 + c]) / 255.0f - 0.5f) * 2.0f;
                                    *dst++ = val;
                                }
                            }
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }
    return Status::Ok();
}

}  // namespace wepm
