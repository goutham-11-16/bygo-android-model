#include "gguf_backend.h"

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace wepm {

namespace {
void log_cpu_quiet(ggml_log_level level, const char* message, void*) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(message, stderr);
    }
}
}  // namespace

GgufBackend::~GgufBackend() {
    unload();
}

void GgufBackend::unload() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    tensor_store_.close();
    width_ = 0;
    vocabulary_ = 0;
    context_size_ = 0;
}

Status GgufBackend::load(const std::string& language_gguf_path, int context_size, int threads,
                         bool verbose) {
    unload();
    if (context_size < 128 || threads < 1) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid context_size or threads");
    }

    Status st = tensor_store_.open(language_gguf_path);
    if (!st.ok()) {
        return st;
    }

    llama_log_set(verbose ? nullptr : log_cpu_quiet, nullptr);
    llama_backend_init();

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = false;

    model_ = llama_model_load_from_file(language_gguf_path.c_str(), mp);
    if (!model_) {
        tensor_store_.close();
        return Status::Error(ErrorCode::ModelLoadFailed,
                             "Failed to load GGUF language weights: " + language_gguf_path);
    }

    width_ = llama_model_n_embd(model_);
    vocabulary_ = llama_vocab_n_tokens(llama_model_get_vocab(model_));
    context_size_ = context_size;

    auto cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(context_size);
    cp.n_batch = static_cast<uint32_t>(std::min(context_size, 512));
    cp.n_ubatch = cp.n_batch;
    cp.n_seq_max = 1;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.no_perf = true;

    ctx_ = llama_init_from_model(model_, cp);
    if (!ctx_) {
        unload();
        return Status::Error(ErrorCode::ModelLoadFailed, "Failed to create CPU GGUF context");
    }

    return Status::Ok();
}

const llama_vocab* GgufBackend::vocab() const {
    return model_ ? llama_model_get_vocab(model_) : nullptr;
}

Status GgufBackend::lookup_embeddings(const std::vector<int32_t>& token_ids,
                                      std::vector<float>& embeddings_out) const {
    if (!is_loaded()) {
        return Status::Error(ErrorCode::NotInitialized, "GgufBackend not loaded");
    }
    int64_t row_w = 0;
    Status st = tensor_store_.read_rows_f32("token_embd.weight", token_ids, embeddings_out, &row_w);
    if (!st.ok()) {
        return st;
    }
    if (row_w != width_) {
        return Status::Error(ErrorCode::ModelLoadFailed, "token_embd.weight width mismatch");
    }
    return Status::Ok();
}

Status GgufBackend::eval(const float* embeddings, const int32_t* positions_zyxt,
                         int count, bool reset, bool read_hidden,
                         std::vector<float>& output_out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_loaded()) {
        return Status::Error(ErrorCode::NotInitialized, "GgufBackend not loaded");
    }
    if (!embeddings || !positions_zyxt || count < 1) {
        return Status::Error(ErrorCode::InvalidArgument, "Invalid GGUF evaluation input");
    }
    if (positions_zyxt[count - 1] >= context_size_) {
        return Status::Error(ErrorCode::ContextExceeded, "GGUF context budget exceeded");
    }

    if (reset) {
        llama_memory_clear(llama_get_memory(ctx_), true);
    }
    llama_set_causal_attn(ctx_, true);
    llama_set_embeddings(ctx_, read_hidden);

    for (int offset = 0; offset < count; offset += 256) {
        const int size = std::min(256, count - offset);
        std::vector<llama_pos> pos(static_cast<size_t>(4 * size));
        std::vector<int32_t> seq_counts(static_cast<size_t>(size), 1);
        std::vector<llama_seq_id> seq_values(static_cast<size_t>(size), 0);
        std::vector<llama_seq_id*> seqs(static_cast<size_t>(size));
        std::vector<int8_t> outputs(static_cast<size_t>(size), read_hidden ? 1 : 0);
        outputs.back() = 1;

        for (int i = 0; i < size; ++i) {
            seqs[i] = &seq_values[i];
            for (int axis = 0; axis < 4; ++axis) {
                pos[static_cast<size_t>(axis * size + i)] =
                    positions_zyxt[static_cast<size_t>(axis * count + offset + i)];
            }
        }

        llama_batch batch{};
        batch.n_tokens = size;
        batch.embd = const_cast<float*>(embeddings + static_cast<size_t>(offset) * width_);
        batch.pos = pos.data();
        batch.n_seq_id = seq_counts.data();
        batch.seq_id = seqs.data();
        batch.logits = outputs.data();

        if (llama_decode(ctx_, batch) != 0) {
            return Status::Error(ErrorCode::InferenceFailed, "llama_decode failed");
        }
    }

    const float* data = read_hidden ? llama_get_embeddings_ith(ctx_, -1)
                                    : llama_get_logits_ith(ctx_, -1);
    if (!data) {
        return Status::Error(ErrorCode::InferenceFailed,
                             "GGUF model did not return the requested output");
    }

    const int out_len = read_hidden ? width_ : vocabulary_;
    output_out.resize(static_cast<size_t>(out_len));
    std::memcpy(output_out.data(), data, sizeof(float) * static_cast<size_t>(out_len));

    for (float v : output_out) {
        if (!std::isfinite(v)) {
            return Status::Error(ErrorCode::InferenceFailed, "Non-finite GGUF output");
        }
    }
    return Status::Ok();
}

}  // namespace wepm
