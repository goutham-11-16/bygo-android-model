#include "hybrid_search.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>

namespace wepm {

using json = nlohmann::json;

namespace {

std::vector<std::string> tokenize_keywords(const std::string& text) {
    std::vector<std::string> tokens;
    std::string cur;
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            cur.push_back(static_cast<char>(std::tolower(c)));
        } else if (!cur.empty()) {
            tokens.push_back(std::move(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) tokens.push_back(std::move(cur));
    return tokens;
}

bool matches_metadata_filter(const std::string& record_meta_json, const json& filter) {
    if (filter.is_null() || !filter.is_object() || filter.empty()) return true;
    json rec;
    try {
        rec = record_meta_json.empty() ? json::object() : json::parse(record_meta_json);
    } catch (...) {
        return false;
    }
    if (!rec.is_object()) return false;
    for (auto it = filter.begin(); it != filter.end(); ++it) {
        if (!rec.contains(it.key()) || rec[it.key()] != it.value()) {
            return false;
        }
    }
    return true;
}

}  // namespace

float HybridSearchEngine::cosine_similarity(const std::vector<float>& a,
                                            const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    return (denom > 1e-12) ? static_cast<float>(dot / denom) : 0.0f;
}

Status HybridSearchEngine::search(const IEmbeddingStore& store,
                                  const SearchQuery& query,
                                  std::vector<SearchHit>& hits_out) {
    hits_out.clear();
    if (query.top_k < 1) {
        return Status::Error(ErrorCode::InvalidArgument, "top_k must be >= 1");
    }
    const bool has_emb = !query.query_embedding.empty();
    const bool has_kw = !query.text_query.empty() && query.keyword_weight > 0.0f;
    if (!has_emb && query.text_query.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Query must not be empty");
    }
    if (has_emb) {
        Status vst = LocalEmbeddingStore::validate_embedding(query.query_embedding, store.dimension());
        if (!vst.ok()) return vst;
    }

    json filter_json = json::object();
    if (!query.metadata_filter_json.empty()) {
        try {
            filter_json = json::parse(query.metadata_filter_json);
        } catch (const std::exception& ex) {
            return Status::Error(ErrorCode::InvalidArgument,
                                 std::string("Invalid metadata_filter_json: ") + ex.what());
        }
    }

    auto records = store.all_records();
    if (records.empty()) {
        return Status::Ok();
    }

    // BM25 preparation if keyword search is active
    std::vector<std::string> q_terms;
    std::unordered_map<std::string, int> df;
    double avgdl = 0.0;
    std::vector<std::vector<std::string>> doc_terms;

    if (has_kw) {
        q_terms = tokenize_keywords(query.text_query);
        doc_terms.resize(records.size());
        for (size_t i = 0; i < records.size(); ++i) {
            doc_terms[i] = tokenize_keywords(records[i].content);
            avgdl += static_cast<double>(doc_terms[i].size());
            std::unordered_map<std::string, bool> seen;
            for (const auto& t : doc_terms[i]) {
                if (!seen[t]) {
                    df[t]++;
                    seen[t] = true;
                }
            }
        }
        avgdl = std::max(1.0, avgdl / static_cast<double>(records.size()));
    }

    const double N = static_cast<double>(records.size());
    constexpr double k1 = 1.5;
    constexpr double b_param = 0.75;

    std::vector<SearchHit> candidates;
    float max_bm25 = 0.0f;

    for (size_t i = 0; i < records.size(); ++i) {
        const auto& rec = records[i];
        if (query.filter_modality && rec.modality != query.modality) continue;
        if (!matches_metadata_filter(rec.metadata_json, filter_json)) continue;

        float sem = has_emb ? cosine_similarity(query.query_embedding, rec.embedding) : 0.0f;
        if (has_emb && sem < query.min_similarity) continue;

        float kw = 0.0f;
        if (has_kw && !q_terms.empty()) {
            std::unordered_map<std::string, int> tf;
            for (const auto& t : doc_terms[i]) tf[t]++;
            const double dl = static_cast<double>(doc_terms[i].size());
            double bm25 = 0.0;
            for (const auto& qt : q_terms) {
                int f = tf[qt];
                if (f <= 0) continue;
                int n_qi = df[qt];
                double idf = std::log((N - n_qi + 0.5) / (n_qi + 0.5) + 1.0);
                double num = f * (k1 + 1.0);
                double den = f + k1 * (1.0 - b_param + b_param * (dl / avgdl));
                bm25 += idf * (num / den);
            }
            kw = static_cast<float>(bm25);
            if (kw > max_bm25) max_bm25 = kw;
        }

        SearchHit hit;
        hit.id = rec.id;
        hit.doc_id = rec.doc_id;
        hit.modality = rec.modality;
        hit.content = rec.content;
        hit.metadata_json = rec.metadata_json;
        hit.semantic_score = sem;
        hit.keyword_score = kw;
        candidates.push_back(std::move(hit));
    }

    // Normalize BM25 to [0, 1] and compute combined score
    for (auto& h : candidates) {
        if (max_bm25 > 0.0f) {
            h.keyword_score /= max_bm25;
        }
        if (has_emb && has_kw) {
            h.score = query.semantic_weight * h.semantic_score +
                      query.keyword_weight * h.keyword_score;
        } else if (has_emb) {
            h.score = h.semantic_score;
        } else {
            h.score = h.keyword_score;
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const SearchHit& a, const SearchHit& b) {
        return a.score > b.score;
    });

    if (query.deduplicate_by_doc) {
        std::unordered_map<std::string, bool> seen_docs;
        for (auto& h : candidates) {
            if (seen_docs[h.doc_id]) continue;
            seen_docs[h.doc_id] = true;
            hits_out.push_back(std::move(h));
            if (static_cast<int>(hits_out.size()) >= query.top_k) break;
        }
    } else {
        if (static_cast<int>(candidates.size()) > query.top_k) {
            candidates.resize(static_cast<size_t>(query.top_k));
        }
        hits_out = std::move(candidates);
    }
    return Status::Ok();
}

}  // namespace wepm
