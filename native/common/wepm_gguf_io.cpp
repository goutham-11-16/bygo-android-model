#include "wepm_gguf_io.h"

#include "ggml.h"
#include "gguf.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace wepm {

GgufTensorStore::~GgufTensorStore() {
    close();
}

void GgufTensorStore::close() {
    if (mmap_addr_ && mmap_addr_ != MAP_FAILED) {
        munmap(mmap_addr_, mmap_size_);
    }
    mmap_addr_ = nullptr;
    mmap_size_ = 0;
    data_offset_ = 0;
    if (ggml_ctx_) {
        ggml_free(ggml_ctx_);
        ggml_ctx_ = nullptr;
    }
    if (gguf_ctx_) {
        gguf_free(gguf_ctx_);
        gguf_ctx_ = nullptr;
    }
}

Status GgufTensorStore::open(const std::string& path) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::Error(ErrorCode::IoError, "Failed to open GGUF file: " + path);
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return Status::Error(ErrorCode::IoError, "Failed to stat GGUF file: " + path);
    }
    mmap_size_ = static_cast<size_t>(st.st_size);
    mmap_addr_ = mmap(nullptr, mmap_size_, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (mmap_addr_ == MAP_FAILED) {
        mmap_addr_ = nullptr;
        mmap_size_ = 0;
        return Status::Error(ErrorCode::IoError, "Failed to mmap GGUF file: " + path);
    }

    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = &ggml_ctx_;
    gguf_ctx_ = gguf_init_from_file(path.c_str(), params);
    if (!gguf_ctx_ || !ggml_ctx_) {
        close();
        return Status::Error(ErrorCode::ModelLoadFailed, "Invalid GGUF header: " + path);
    }
    data_offset_ = gguf_get_data_offset(gguf_ctx_);
    return Status::Ok();
}

bool GgufTensorStore::has_tensor(const std::string& name) const {
    return gguf_ctx_ && gguf_find_tensor(gguf_ctx_, name.c_str()) >= 0;
}

Status GgufTensorStore::tensor_shape(const std::string& name, std::vector<int64_t>& shape_out) const {
    if (!gguf_ctx_ || !ggml_ctx_) {
        return Status::Error(ErrorCode::NotInitialized, "GgufTensorStore not opened");
    }
    const ggml_tensor* t = ggml_get_tensor(ggml_ctx_, name.c_str());
    if (!t) {
        return Status::Error(ErrorCode::InvalidArgument, "Tensor not found: " + name);
    }
    int n_dims = ggml_n_dims(t);
    shape_out.resize(n_dims);
    for (int i = 0; i < n_dims; ++i) {
        shape_out[i] = t->ne[n_dims - 1 - i];  // row-major shape
    }
    return Status::Ok();
}

Status GgufTensorStore::read_tensor_f32(const std::string& name, std::vector<float>& out,
                                        std::vector<int64_t>* shape_out) const {
    if (!gguf_ctx_ || !ggml_ctx_ || !mmap_addr_) {
        return Status::Error(ErrorCode::NotInitialized, "GgufTensorStore not opened");
    }
    const int64_t tid = gguf_find_tensor(gguf_ctx_, name.c_str());
    const ggml_tensor* t = ggml_get_tensor(ggml_ctx_, name.c_str());
    if (tid < 0 || !t) {
        return Status::Error(ErrorCode::InvalidArgument, "Tensor not found: " + name);
    }
    const size_t offset = data_offset_ + gguf_get_tensor_offset(gguf_ctx_, tid);
    const size_t nbytes = ggml_nbytes(t);
    if (offset + nbytes > mmap_size_) {
        return Status::Error(ErrorCode::IoError, "Tensor out of file bounds: " + name);
    }
    const void* src = static_cast<const uint8_t*>(mmap_addr_) + offset;
    const int64_t nelem = ggml_nelements(t);
    out.resize(static_cast<size_t>(nelem));

    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), src, nbytes);
    } else {
        const ggml_type_traits* traits = ggml_get_type_traits(t->type);
        if (!traits || !traits->to_float) {
            return Status::Error(ErrorCode::Unsupported, "Unsupported ggml_type for to_float: " + name);
        }
        traits->to_float(src, out.data(), nelem);
    }

    if (shape_out) {
        int n_dims = ggml_n_dims(t);
        shape_out->resize(n_dims);
        for (int i = 0; i < n_dims; ++i) {
            (*shape_out)[i] = t->ne[n_dims - 1 - i];
        }
    }
    return Status::Ok();
}

Status GgufTensorStore::read_rows_f32(const std::string& name, const std::vector<int32_t>& row_indices,
                                      std::vector<float>& out, int64_t* row_width_out) const {
    if (!gguf_ctx_ || !ggml_ctx_ || !mmap_addr_) {
        return Status::Error(ErrorCode::NotInitialized, "GgufTensorStore not opened");
    }
    const int64_t tid = gguf_find_tensor(gguf_ctx_, name.c_str());
    const ggml_tensor* t = ggml_get_tensor(ggml_ctx_, name.c_str());
    if (tid < 0 || !t) {
        return Status::Error(ErrorCode::InvalidArgument, "Tensor not found: " + name);
    }
    const int64_t width = t->ne[0];
    const int64_t nrows = t->ne[1];
    const size_t row_bytes = ggml_row_size(t->type, width);
    const size_t base_offset = data_offset_ + gguf_get_tensor_offset(gguf_ctx_, tid);
    if (base_offset + static_cast<size_t>(nrows) * row_bytes > mmap_size_) {
        return Status::Error(ErrorCode::IoError, "Tensor rows out of file bounds: " + name);
    }

    const ggml_type_traits* traits = ggml_get_type_traits(t->type);
    if (t->type != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
        return Status::Error(ErrorCode::Unsupported, "Unsupported ggml_type for row dequant: " + name);
    }

    out.resize(row_indices.size() * static_cast<size_t>(width));
    const uint8_t* base_ptr = static_cast<const uint8_t*>(mmap_addr_) + base_offset;
    for (size_t i = 0; i < row_indices.size(); ++i) {
        int32_t idx = row_indices[i];
        if (idx < 0 || idx >= nrows) {
            return Status::Error(ErrorCode::InvalidArgument, "Row index out of vocabulary range");
        }
        const void* row_src = base_ptr + static_cast<size_t>(idx) * row_bytes;
        float* row_dst = out.data() + i * static_cast<size_t>(width);
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(row_dst, row_src, row_bytes);
        } else {
            traits->to_float(row_src, row_dst, width);
        }
    }
    if (row_width_out) {
        *row_width_out = width;
    }
    return Status::Ok();
}

}  // namespace wepm
