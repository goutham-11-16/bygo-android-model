#include "embedding_store.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace wepm {

namespace {
constexpr char kMagic[8] = {'W', 'E', 'P', 'M', 'I', 'D', 'X', '1'};

uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void write_u32(std::ostream& os, uint32_t v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void write_u64(std::ostream& os, uint64_t v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
void write_str(std::ostream& os, const std::string& s) {
    uint32_t len = static_cast<uint32_t>(s.size());
    write_u32(os, len);
    if (len) os.write(s.data(), len);
}

bool read_u32(std::istream& is, uint32_t& v) {
    return static_cast<bool>(is.read(reinterpret_cast<char*>(&v), sizeof(v)));
}
bool read_u64(std::istream& is, uint64_t& v) {
    return static_cast<bool>(is.read(reinterpret_cast<char*>(&v), sizeof(v)));
}
bool read_str(std::istream& is, std::string& s, uint32_t max_len = 64 * 1024 * 1024) {
    uint32_t len = 0;
    if (!read_u32(is, len) || len > max_len) return false;
    s.resize(len);
    if (len && !is.read(s.data(), len)) return false;
    return true;
}
}  // namespace

LocalEmbeddingStore::LocalEmbeddingStore(int dimension, std::string model_version)
    : dimension_(dimension), model_version_(std::move(model_version)) {}

Status LocalEmbeddingStore::validate_embedding(const std::vector<float>& emb, int expected_dim) {
    if (static_cast<int>(emb.size()) != expected_dim) {
        return Status::Error(ErrorCode::InvalidArgument, "Embedding dimension mismatch");
    }
    double norm_sq = 0.0;
    for (float v : emb) {
        if (!std::isfinite(v)) {
            return Status::Error(ErrorCode::InvalidArgument, "Embedding contains NaN or Inf");
        }
        norm_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    if (norm_sq <= 1e-12) {
        return Status::Error(ErrorCode::InvalidArgument, "Embedding has zero norm");
    }
    return Status::Ok();
}

Status LocalEmbeddingStore::upsert(const EmbeddingRecord& record) {
    if (record.id.empty() || record.doc_id.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Record id and doc_id must be nonempty");
    }
    Status st = validate_embedding(record.embedding, dimension_);
    if (!st.ok()) return st;

    std::lock_guard<std::mutex> lock(mutex_);
    records_[record.id] = record;
    return Status::Ok();
}

Status LocalEmbeddingStore::remove_by_id(const std::string& id) {
    std::lock_guard<std::mutex> lock(mutex_);
    records_.erase(id);
    return Status::Ok();
}

Status LocalEmbeddingStore::remove_by_doc_id(const std::string& doc_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = records_.begin(); it != records_.end();) {
        if (it->second.doc_id == doc_id) {
            it = records_.erase(it);
        } else {
            ++it;
        }
    }
    return Status::Ok();
}

Status LocalEmbeddingStore::get(const std::string& id, EmbeddingRecord& out) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = records_.find(id);
    if (it == records_.end()) {
        return Status::Error(ErrorCode::InvalidArgument, "Record not found: " + id);
    }
    out = it->second;
    return Status::Ok();
}

std::vector<EmbeddingRecord> LocalEmbeddingStore::all_records() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<EmbeddingRecord> out;
    out.reserve(records_.size());
    for (const auto& [_, rec] : records_) {
        out.push_back(rec);
    }
    return out;
}

size_t LocalEmbeddingStore::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return records_.size();
}

void LocalEmbeddingStore::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    records_.clear();
}

Status LocalEmbeddingStore::save(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::ostringstream payload(std::ios::binary);
    write_str(payload, model_version_);
    write_u32(payload, static_cast<uint32_t>(dimension_));
    write_u64(payload, static_cast<uint64_t>(records_.size()));

    for (const auto& [_, r] : records_) {
        write_str(payload, r.id);
        write_str(payload, r.doc_id);
        write_u32(payload, static_cast<uint32_t>(r.modality));
        write_str(payload, r.content);
        write_str(payload, r.metadata_json);
        payload.write(reinterpret_cast<const char*>(r.embedding.data()),
                      static_cast<std::streamsize>(r.embedding.size() * sizeof(float)));
    }

    const std::string bytes = payload.str();
    const uint64_t checksum = fnv1a_64(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());

    const std::string tmp_path = path + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::Error(ErrorCode::IoError, "Failed to open index file for writing: " + path);
    }
    ofs.write(kMagic, sizeof(kMagic));
    write_u32(ofs, kFormatVersion);
    write_u64(ofs, checksum);
    write_u64(ofs, static_cast<uint64_t>(bytes.size()));
    ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ofs.flush();
    if (!ofs) {
        return Status::Error(ErrorCode::IoError, "Failed to write index file: " + path);
    }
    ofs.close();
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        return Status::Error(ErrorCode::IoError, "Failed to finalize index file: " + path);
    }
    return Status::Ok();
}

Status LocalEmbeddingStore::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::Error(ErrorCode::IoError, "Index file not found: " + path);
    }
    char magic[8]{};
    if (!ifs.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) {
        return Status::Error(ErrorCode::ModelLoadFailed, "Corrupt index: bad magic header");
    }
    uint32_t fmt_ver = 0;
    uint64_t expected_crc = 0;
    uint64_t payload_size = 0;
    if (!read_u32(ifs, fmt_ver) || fmt_ver != kFormatVersion ||
        !read_u64(ifs, expected_crc) || !read_u64(ifs, payload_size) ||
        payload_size > 1024ULL * 1024 * 1024) {
        return Status::Error(ErrorCode::ModelLoadFailed, "Corrupt index: invalid header");
    }

    std::string bytes(static_cast<size_t>(payload_size), '\0');
    if (payload_size && !ifs.read(bytes.data(), static_cast<std::streamsize>(payload_size))) {
        return Status::Error(ErrorCode::ModelLoadFailed, "Corrupt index: truncated payload");
    }
    const uint64_t actual_crc = fnv1a_64(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    if (actual_crc != expected_crc) {
        return Status::Error(ErrorCode::ModelLoadFailed, "Corrupt index: checksum mismatch");
    }

    std::istringstream is(bytes, std::ios::binary);
    std::string file_ver;
    uint32_t file_dim = 0;
    uint64_t count = 0;
    if (!read_str(is, file_ver) || !read_u32(is, file_dim) || !read_u64(is, count)) {
        return Status::Error(ErrorCode::ModelLoadFailed, "Corrupt index: invalid metadata");
    }
    if (file_ver != model_version_) {
        return Status::Error(ErrorCode::ModelLoadFailed,
                             "Model version mismatch: index=" + file_ver + " expected=" + model_version_);
    }
    if (static_cast<int>(file_dim) != dimension_) {
        return Status::Error(ErrorCode::ModelLoadFailed, "Embedding dimension mismatch in index");
    }

    std::unordered_map<std::string, EmbeddingRecord> loaded;
    loaded.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        EmbeddingRecord r;
        uint32_t mod = 0;
        if (!read_str(is, r.id) || !read_str(is, r.doc_id) || !read_u32(is, mod) ||
            !read_str(is, r.content) || !read_str(is, r.metadata_json)) {
            return Status::Error(ErrorCode::ModelLoadFailed, "Corrupt index: truncated record");
        }
        r.modality = static_cast<Modality>(mod);
        r.embedding.resize(static_cast<size_t>(file_dim));
        if (!is.read(reinterpret_cast<char*>(r.embedding.data()),
                     static_cast<std::streamsize>(file_dim * sizeof(float)))) {
            return Status::Error(ErrorCode::ModelLoadFailed, "Corrupt index: truncated embedding");
        }
        Status vst = validate_embedding(r.embedding, dimension_);
        if (!vst.ok()) return vst;
        loaded[r.id] = std::move(r);
    }

    std::lock_guard<std::mutex> lock(mutex_);
    records_ = std::move(loaded);
    return Status::Ok();
}

}  // namespace wepm
