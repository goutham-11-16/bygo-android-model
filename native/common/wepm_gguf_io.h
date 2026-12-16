#pragma once

#include "wepm_status.h"
#include <cstdint>
#include <string>
#include <vector>

struct gguf_context;
struct ggml_context;

namespace wepm {

class GgufTensorStore {
public:
    GgufTensorStore() = default;
    ~GgufTensorStore();

    GgufTensorStore(const GgufTensorStore&) = delete;
    GgufTensorStore& operator=(const GgufTensorStore&) = delete;

    Status open(const std::string& path);
    void close();

    bool has_tensor(const std::string& name) const;
    Status tensor_shape(const std::string& name, std::vector<int64_t>& shape_out) const;
    Status read_tensor_f32(const std::string& name, std::vector<float>& out,
                           std::vector<int64_t>* shape_out = nullptr) const;
    Status read_rows_f32(const std::string& name, const std::vector<int32_t>& row_indices,
                         std::vector<float>& out, int64_t* row_width_out = nullptr) const;

private:
    gguf_context* gguf_ctx_ = nullptr;
    ggml_context* ggml_ctx_ = nullptr;
    void* mmap_addr_ = nullptr;
    size_t mmap_size_ = 0;
    size_t data_offset_ = 0;
};

}  // namespace wepm
