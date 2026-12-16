#pragma once

#include "common/wepm_status.h"
#include "search/embedding_store.h"

#include <string>
#include <vector>

namespace wepm {

struct SearchQuery {
    std::string text_query;
    std::vector<float> query_embedding;
    int top_k = 10;
    float min_similarity = -1.0f;
    bool filter_modality = false;
    Modality modality = Modality::Text;
    std::string metadata_filter_json;
    bool deduplicate_by_doc = true;
    float semantic_weight = 0.7f;
    float keyword_weight = 0.3f;
};

struct SearchHit {
    std::string id;
    std::string doc_id;
    Modality modality = Modality::Text;
    std::string content;
    std::string metadata_json;
    float score = 0.0f;
    float semantic_score = 0.0f;
    float keyword_score = 0.0f;
};

class HybridSearchEngine {
public:
    static Status search(const IEmbeddingStore& store,
                         const SearchQuery& query,
                         std::vector<SearchHit>& hits_out);

    static float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b);
};

}  // namespace wepm
