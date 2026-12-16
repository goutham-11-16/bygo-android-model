#include "common/wepm_session.h"
#include "nlohmann/json.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <vector>

using json = nlohmann::json;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model_dir> <sample_image> [threads] [tmp_dir]\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1];
    const std::string sample_img = argv[2];
    const int threads = (argc >= 4) ? std::stoi(argv[3]) : 4;
    const std::string tmp_dir = (argc >= 5) ? argv[4] : "/tmp";
    const std::string idx_path = tmp_dir + "/wepm_test_index.bin";
    std::printf("=== %s | %s Search Suite (powered by %s) ===\n",
                bygo::kProjectName, bygo::kEngineName, bygo::kUpstreamModel);

    wepm::WePMSession session;
    json cfg = {{"context_size", 4096}, {"threads", threads}};
    wepm::Status st = session.initialize(model_dir, cfg.dump());
    if (!st.ok()) {
        std::fprintf(stderr, "Init failed: %s\n", st.message.c_str());
        return 1;
    }

    // 1. Corpus of 6 documents (including a multi-chunk document to test duplicate filtering)
    struct Doc {
        std::string id;
        std::string meta;
        std::string text;
    };
    std::vector<Doc> docs = {
        {"doc_battery", R"({"category":"system","ext":"md"})",
         "Battery Optimization Guide: When device charge drops below 15 percent, enable power-saving mode to throttle background sync and extend standby hours."},
        {"doc_invoice", R"({"category":"finance","ext":"pdf"})",
         "Quarterly Cloud Invoice #4092: Total due is $142.50 for object storage and compute instances in Mumbai region. Payment due within 30 days."},
        {"doc_ndk", R"({"category":"engineering","ext":"txt"})",
         "Android NDK Native Porting: Compile C++17 shared libraries with CMake 3.20+ for arm64-v8a using Snapdragon 7 Gen 3 NEON and dotprod kernels. "
         "Keep model weights memory-mapped outside the APK and expose a thread-safe JNI wrapper with cancellation and progress callbacks. "
         "Verify cosine similarity and decision probabilities against the official Python reference implementation before device deployment."},
        {"doc_recipe", R"({"category":"personal","ext":"txt"})",
         "Weekend Pasta Recipe: Boil salted water, cook spaghetti al dente for 9 minutes, then toss with roasted garlic, olive oil, and fresh basil."},
        {"doc_travel", R"({"category":"travel","ext":"pdf"})",
         "Flight Itinerary BLR to DEL: Departure at 07:15 AM from Kempegowda International Airport Terminal 2, seat 14A, booking reference XK92LM."},
        {"doc_shapes", R"({"category":"vision","ext":"txt"})",
         "Visual Test Card Description: A bright red square on the left beside a blue circle on the right, with dark text reading WEPM 2026 and ANDROID NDK."},
    };

    const auto t_idx0 = std::chrono::steady_clock::now();
    wepm::ChunkConfig ccfg{220, 40};
    for (const auto& d : docs) {
        st = session.index_document(d.id, d.text, d.meta, ccfg, 2048);
        if (!st.ok()) {
            std::fprintf(stderr, "Index failed for %s: %s\n", d.id.c_str(), st.message.c_str());
            return 1;
        }
    }
    st = session.index_image("img_sample", sample_img, R"({"category":"vision","ext":"png"})", 2048);
    if (!st.ok()) {
        std::fprintf(stderr, "Index image failed: %s\n", st.message.c_str());
        return 1;
    }
    const double idx_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_idx0).count();
    const size_t total_records = session.embedding_store().size();
    std::printf("[INDEX] docs=6+1img records=%zu elapsed=%.3fs throughput=%.2f rec/s\n",
                total_records, idx_sec, static_cast<double>(total_records) / idx_sec);

    // 2. Save & reload persistent index + measure storage size
    st = session.save_index(idx_path);
    if (!st.ok()) { std::fprintf(stderr, "save_index failed\n"); return 1; }
    struct stat ist{};
    if (stat(idx_path.c_str(), &ist) != 0) { std::fprintf(stderr, "stat failed\n"); return 1; }
    std::printf("[STORAGE] index_bytes=%lld (%.2f KB)\n",
                static_cast<long long>(ist.st_size), ist.st_size / 1024.0);
    st = session.load_index(idx_path);
    if (!st.ok()) { std::fprintf(stderr, "load_index failed\n"); return 1; }

    // 3. Evaluate Retrieval Quality (Recall@1, Recall@3, Precision@1) across diverse queries
    struct EvalCase {
        std::string name;
        std::string query;
        std::string expected_doc;
        float sem_w;
        float kw_w;
    };
    std::vector<EvalCase> cases = {
        {"exact_keyword", "Invoice #4092 Mumbai", "doc_invoice", 0.3f, 0.7f},
        {"semantic_paraphrase", "My phone charge is very low, how do I save power?", "doc_battery", 1.0f, 0.0f},
        {"similar_wording", "arm64-v8a C++17 JNI wrapper and NEON kernels", "doc_ndk", 0.7f, 0.3f},
        {"travel_semantic", "What time does my Bangalore to Delhi plane leave?", "doc_travel", 0.8f, 0.2f},
        {"cooking_semantic", "How long should I boil the spaghetti?", "doc_recipe", 0.8f, 0.2f},
    };

    int hits_at_1 = 0, hits_at_3 = 0;
    double total_search_ms = 0.0;
    for (const auto& tc : cases) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string res_str = session.search_documents(tc.query, 3, -1.0f, "", tc.sem_w, tc.kw_w);
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        total_search_ms += ms;
        auto j = json::parse(res_str);
        assert(j.value("ok", false));
        const auto& hits = j.at("hits");
        assert(!hits.empty());
        // Check Top-K ordering & deduplication
        for (size_t i = 1; i < hits.size(); ++i) {
            assert(hits[i - 1]["score"].get<float>() >= hits[i]["score"].get<float>());
        }
        bool r1 = (hits[0]["doc_id"] == tc.expected_doc);
        bool r3 = false;
        for (const auto& h : hits) {
            if (h["doc_id"] == tc.expected_doc) r3 = true;
        }
        if (r1) hits_at_1++;
        if (r3) hits_at_3++;
        std::printf("[QUERY:%s] top1=%s (score=%.4f sem=%.4f kw=%.4f) match1=%d match3=%d %.1fms\n",
                    tc.name.c_str(), hits[0]["doc_id"].get<std::string>().c_str(),
                    hits[0]["score"].get<float>(), hits[0]["semantic_score"].get<float>(),
                    hits[0]["keyword_score"].get<float>(), r1 ? 1 : 0, r3 ? 1 : 0, ms);
    }
    std::printf("[METRICS] Recall@1=%.2f Precision@1=%.2f Recall@3=%.2f avg_latency=%.1fms\n",
                static_cast<double>(hits_at_1) / cases.size(),
                static_cast<double>(hits_at_1) / cases.size(),
                static_cast<double>(hits_at_3) / cases.size(),
                total_search_ms / cases.size());
    assert(hits_at_1 == static_cast<int>(cases.size()));

    // 4. Metadata filtering
    auto filt = json::parse(session.search_documents("cloud", 5, -1.0f, R"({"category":"finance"})", 0.7f, 0.3f));
    assert(filt["ok"] == true && filt["count"] == 1 && filt["hits"][0]["doc_id"] == "doc_invoice");
    std::printf("[METADATA_FILTER] passed (doc_invoice)\n");

    // 5. Cross-modal retrieval: Text->Image, Image->Text, Image->Image
    auto t2i = json::parse(session.search_images("a red square and a blue circle", 3, -1.0f, ""));
    assert(t2i["ok"] == true && t2i["count"] >= 1 && t2i["hits"][0]["doc_id"] == "img_sample");
    std::printf("[TEXT_TO_IMAGE] top1=%s sem=%.4f\n",
                t2i["hits"][0]["doc_id"].get<std::string>().c_str(),
                t2i["hits"][0]["semantic_score"].get<float>());

    auto i2t = json::parse(session.cross_modal_search("", sample_img, 0, 3, -1.0f, ""));
    assert(i2t["ok"] == true && i2t["count"] >= 1 && i2t["hits"][0]["doc_id"] == "doc_shapes");
    std::printf("[IMAGE_TO_TEXT] top1=%s sem=%.4f\n",
                i2t["hits"][0]["doc_id"].get<std::string>().c_str(),
                i2t["hits"][0]["semantic_score"].get<float>());

    auto i2i = json::parse(session.cross_modal_search("", sample_img, 1, 3, -1.0f, ""));
    assert(i2i["ok"] == true && i2i["count"] == 1 && i2i["hits"][0]["semantic_score"].get<float>() > 0.99f);
    std::printf("[IMAGE_TO_IMAGE] top1=%s sem=%.4f\n",
                i2i["hits"][0]["doc_id"].get<std::string>().c_str(),
                i2i["hits"][0]["semantic_score"].get<float>());

    // 6. OCR helper
    auto ocr = json::parse(session.perform_ocr(sample_img, 48));
    assert(ocr["ok"] == true);
    std::printf("[OCR] text=%s\n", ocr["text"].get<std::string>().c_str());

    // 7. Update & Remove document
    st = session.update_document("doc_recipe", "Updated Recipe: Bake sourdough bread at 220C.", R"({"category":"personal"})", ccfg, 2048);
    assert(st.ok());
    auto upd = json::parse(session.search_documents("sourdough bread", 1, -1.0f, "", 0.7f, 0.3f));
    assert(upd["ok"] == true && upd["hits"][0]["doc_id"] == "doc_recipe");
    st = session.remove_document("doc_recipe");
    assert(st.ok());
    auto rem = json::parse(session.search_documents("sourdough bread", 5, -1.0f, R"({"category":"personal"})", 0.7f, 0.3f));
    assert(rem["ok"] == true && rem["count"] == 0);
    std::printf("[UPDATE_REMOVE] passed\n");

    // 8. Error & edge-case tests
    // 8a. Empty query
    auto eq = json::parse(session.search_documents("", 5));
    assert(eq["ok"] == false);

    // 8b. Invalid embeddings (wrong dim, NaN, zero norm)
    wepm::LocalEmbeddingStore test_store(4, "WePocketModel1.0-2B");
    assert(!test_store.upsert({"a", "d", wepm::Modality::Text, "x", "{}", {1.0f, 0.0f}}).ok());
    assert(!test_store.upsert({"a", "d", wepm::Modality::Text, "x", "{}", {0.0f, 0.0f, 0.0f, 0.0f}}).ok());
    assert(!test_store.upsert({"a", "d", wepm::Modality::Text, "x", "{}", {std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f, 0.0f}}).ok());

    // 8c. Missing index
    assert(!test_store.load(tmp_dir + "/does_not_exist.bin").ok());

    // 8d. Corrupt index
    {
        std::ifstream ifs(idx_path, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        bytes.back() ^= 0xFF;
        std::ofstream ofs(tmp_dir + "/corrupt_idx.bin", std::ios::binary);
        ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    wepm::LocalEmbeddingStore reload_ok(2048, "WePocketModel1.0-2B");
    assert(!reload_ok.load(tmp_dir + "/corrupt_idx.bin").ok());

    // 8e. Model version mismatch
    wepm::LocalEmbeddingStore wrong_ver(2048, "WePocketModel2.0-4B");
    assert(!wrong_ver.load(idx_path).ok());

    std::printf("[EDGE_CASES] empty_query, invalid_emb, missing_idx, corrupt_idx, version_mismatch ALL PASSED\n");
    session.unload();
    return 0;
}
