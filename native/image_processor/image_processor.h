#pragma once

#include "common/wepm_status.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace wepm {

struct ProcessedImage {
    std::vector<float> pixel_values;  // [num_patches, 1536]
    std::array<int32_t, 3> grid_thw{};  // {t, h, w} in 16x16 patch units
    int32_t num_patches() const { return grid_thw[0] * grid_thw[1] * grid_thw[2]; }
    int32_t native_visual_tokens() const {
        return grid_thw[0] * (grid_thw[1] / 2) * (grid_thw[2] / 2);
    }
};

class ImageProcessor {
public:
    static constexpr int kPatchSize = 16;
    static constexpr int kTemporalPatchSize = 2;
    static constexpr int kMergeSize = 2;
    static constexpr int kMinPixels = 65536;
    static constexpr int kMaxPixels = 2250000;
    static constexpr int kSearchMaxPixels = 65536;  // Fast 256x256 search profile (~4x-25x fewer patches)
    static constexpr int kMaxLongEdge = 1500;

    static void set_max_pixels(int max_pixels);
    static int max_pixels();

    static Status process_file(const std::string& path, ProcessedImage& out);
    static Status process_bytes(const uint8_t* data, size_t size, ProcessedImage& out);
    static Status process_rgb(const uint8_t* rgb, int width, int height, ProcessedImage& out);
};

}  // namespace wepm
