#pragma once

#include "common/wepm_status.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace wepm {

enum class Modality : int32_t {
    Text = 0,
    Image = 1,
};

struct EmbeddingRecord {
    std::string id;
    std::string doc_id;
    Modality modality = Modality::Text;
    std::string content;
    std::string metadata_json = "{}";
    std::vector<float> embedding;
};

// Reusable database-independent storage interface.
// Android apps can implement this over Room/SQLite/ObjectBox or use LocalEmbeddingStore.
class IEmbeddingStore {
public:
    virtual ~IEmbeddingStore() = default;

    virtual Status upsert(const EmbeddingRecord& record) = 0;
    virtual Status remove_by_id(const std::string& id) = 0;
    virtual Status remove_by_doc_id(const std::string& doc_id) = 0;
    virtual Status get(const std::string& id, EmbeddingRecord& out) const = 0;
    virtual std::vector<EmbeddingRecord> all_records() const = 0;
    virtual int dimension() const = 0;
    virtual std::string model_version() const = 0;
    virtual size_t size() const = 0;
    virtual void clear() = 0;
};

// Simple persistent local binary index with FNV-1a integrity checksum & version checks.
class LocalEmbeddingStore : public IEmbeddingStore {
public:
    static constexpr uint32_t kFormatVersion = 1;

    explicit LocalEmbeddingStore(int dimension = 2048,
                                 std::string model_version = "WePocketModel1.0-2B");

    Status upsert(const EmbeddingRecord& record) override;
    Status remove_by_id(const std::string& id) override;
    Status remove_by_doc_id(const std::string& doc_id) override;
    Status get(const std::string& id, EmbeddingRecord& out) const override;
    std::vector<EmbeddingRecord> all_records() const override;
    int dimension() const override { return dimension_; }
    std::string model_version() const override { return model_version_; }
    size_t size() const override;
    void clear() override;

    Status save(const std::string& path) const;
    Status load(const std::string& path);

    static Status validate_embedding(const std::vector<float>& emb, int expected_dim);

private:
    int dimension_ = 2048;
    std::string model_version_;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, EmbeddingRecord> records_;
};

}  // namespace wepm
