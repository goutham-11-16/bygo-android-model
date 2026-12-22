#include "wepm_session.h"
#include "ggml-backend.h"
#include "image_processor/image_processor.h"
#include "mgvb/multimodal_input.h"
#include "nlohmann/json.hpp"
#include <fstream>

#ifdef __ANDROID__
#include <android/log.h>
#define WEPM_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "byGoEngine", __VA_ARGS__)
#define WEPM_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "byGoEngine", __VA_ARGS__)
#else
#include <cstdio>
#define WEPM_LOGI(...) do { std::fprintf(stderr, "[byGo Engine INFO] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define WEPM_LOGE(...) do { std::fprintf(stderr, "[byGo Engine ERROR] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

namespace wepm {

using json = nlohmann::json;

namespace {
const char* state_name(RuntimeState s) {
    switch (s) {
        case RuntimeState::Uninitialized: return "UNINITIALIZED";
        case RuntimeState::Loading: return "LOADING";
        case RuntimeState::Ready: return "READY";
        case RuntimeState::Busy: return "BUSY";
        case RuntimeState::Error: return "ERROR";
    }
    return "UNKNOWN";
}
}  // namespace

WePMSession::~WePMSession() {
    unload();
}

std::string WePMSession::last_error() const {
    std::lock_guard<std::mutex> lock(err_mutex_);
    return last_error_;
}

void WePMSession::cancel() {
    cancel_token_.cancel();
}

void WePMSession::unload() {
    cancel_token_.cancel();
    std::lock_guard<std::mutex> lock(op_mutex_);
    modules_.reset();
    state_.store(RuntimeState::Uninitialized, std::memory_order_release);
}

std::string WePMSession::get_status_json() const {
    json j;
    j["project"] = kProjectName;
    j["engine"] = kEngineName;
    j["upstream_model"] = kUpstreamModel;
    j["state"] = state_name(state_.load(std::memory_order_acquire));
    j["state_code"] = static_cast<int32_t>(state_.load(std::memory_order_acquire));
    j["error"] = last_error();
    return j.dump();
}

Status WePMSession::initialize(const std::string& model_dir,
                               const std::string& config_json,
                               const ProgressCallback& progress_cb) {
    std::lock_guard<std::mutex> lock(op_mutex_);
    // Free any previously loaded model before allocating a new one (prevents 2x RAM spike on reload)
    modules_.reset();
    state_.store(RuntimeState::Loading, std::memory_order_release);
    cancel_token_.reset();

    int context_size = 4096;
    int threads = 3;
    std::string single_file;
    std::string language_file = "language-Q4_K_M.gguf";
    std::string multimodal_file = "multimodal-BF16.gguf";
    std::string preferred_backend = "cpu";
    std::string native_lib_dir;

    if (!config_json.empty()) {
        try {
            auto cfg = json::parse(config_json);
            context_size = cfg.value("context_size", context_size);
            threads = cfg.value("threads", threads);
            single_file = cfg.value("single_file", single_file);
            language_file = cfg.value("language_file", language_file);
            multimodal_file = cfg.value("multimodal_file", multimodal_file);
            preferred_backend = cfg.value("preferred_backend", preferred_backend);
            native_lib_dir = cfg.value("native_lib_dir", native_lib_dir);
        } catch (const std::exception& ex) {
            state_.store(RuntimeState::Error, std::memory_order_release);
            std::lock_guard<std::mutex> el(err_mutex_);
            last_error_ = std::string("Invalid configuration JSON: ") + ex.what();
            return Status::Error(ErrorCode::InvalidArgument, last_error_);
        }
    }
    WEPM_LOGI("Preferred compute backend: %s (CPU ARM64 NEON active)", preferred_backend.c_str());

    if (!native_lib_dir.empty()) {
        WEPM_LOGI("Loading ggml backends from: %s", native_lib_dir.c_str());
        ggml_backend_load_all_from_path(native_lib_dir.c_str());
    }

    // Auto-detect unified single-file GGUF (language + multimodal + heads in one file)
    if (single_file.empty()) {
        const std::string auto_single = model_dir + "/bygo-2b-q4km-q8v.gguf";
        if (std::ifstream(auto_single).good()) {
            single_file = "bygo-2b-q4km-q8v.gguf";
        }
    }
    const bool use_single = !single_file.empty();
    const std::string lang_path = use_single ? (model_dir + "/" + single_file) : (model_dir + "/" + language_file);
    if (use_single) {
        WEPM_LOGI("Using unified single-file GGUF: %s", lang_path.c_str());
    }

    auto m = std::make_unique<Modules>();
    if (progress_cb) progress_cb(10, use_single ? "Loading unified byGo GGUF" : "Loading language GGUF");
    Status st = m->backend.load(lang_path, context_size, threads, false);
    if (!st.ok()) {
        state_.store(RuntimeState::Error, std::memory_order_release);
        std::lock_guard<std::mutex> el(err_mutex_);
        last_error_ = st.message;
        WEPM_LOGE("Language load failed: %s", st.message.c_str());
        return st;
    }

    if (progress_cb) progress_cb(40, use_single ? "Opening embedded multimodal tensors" : "Opening multimodal GGUF");
    std::string mm_path = use_single ? lang_path : (model_dir + "/" + multimodal_file);
    if (!use_single && multimodal_file == "multimodal-BF16.gguf") {
        const std::string q8_path = model_dir + "/multimodal-Q8_0.gguf";
        std::ifstream f(q8_path);
        if (f.good()) {
            mm_path = q8_path;
            WEPM_LOGI("Using quantized multimodal weights: %s", mm_path.c_str());
        }
    }
    st = m->mm_store.open(mm_path);
    if (!st.ok()) {
        state_.store(RuntimeState::Error, std::memory_order_release);
        std::lock_guard<std::mutex> el(err_mutex_);
        last_error_ = st.message;
        return st;
    }

    m->tokenizer.set_vocab(m->backend.vocab());
    m->language = std::make_unique<LanguageEngine>(m->backend, m->tokenizer);
    m->embedding = std::make_unique<EmbeddingEngine>(m->backend, m->tokenizer);
    m->decision = std::make_unique<DecisionEngine>(m->backend, m->tokenizer);

    if (progress_cb) progress_cb(55, "Loading task slots and heads");
    if (!(st = m->embedding->load(m->mm_store)).ok() ||
        !(st = m->decision->load(m->mm_store)).ok() ||
        !(st = m->mgvb.load(m->mm_store)).ok()) {
        state_.store(RuntimeState::Error, std::memory_order_release);
        std::lock_guard<std::mutex> el(err_mutex_);
        last_error_ = st.message;
        return st;
    }

    if (progress_cb) progress_cb(75, "Warming up language engine");
    m->mm_path = mm_path;
    m->threads = threads;
    {
        std::vector<float> warm_emb;
        if (m->backend.lookup_embeddings({Tokenizer::kPadTokenId}, warm_emb).ok()) {
            const int32_t pos[4] = {0, 0, 0, 0};
            std::vector<float> dummy_logits;
            m->backend.eval(warm_emb.data(), pos, 1, /*reset=*/true, /*read_hidden=*/false, dummy_logits);
        }
    }

    modules_ = std::move(m);
    {
        std::lock_guard<std::mutex> el(err_mutex_);
        last_error_.clear();
    }
    state_.store(RuntimeState::Ready, std::memory_order_release);
    if (progress_cb) progress_cb(100, "Ready");
    WEPM_LOGI("WePMSession initialized successfully");
    return Status::Ok();
}

Status WePMSession::ensure_vision_loaded() {
    if (!modules_) {
        return Status::Error(ErrorCode::NotInitialized, "Runtime is not initialized");
    }
    if (modules_->vision.is_loaded()) {
        return Status::Ok();
    }
    WEPM_LOGI("Lazy-loading VisionEncoder from %s", modules_->mm_path.c_str());
    return modules_->vision.load(modules_->mm_path, modules_->threads);
}

std::string WePMSession::generate(const std::string& prompt,
                                  const std::string& image_path,
                                  const std::string& generation_config_json,
                                  const TokenStreamCallback& token_cb) {
    std::lock_guard<std::mutex> lock(op_mutex_);
    if (!modules_ || state_.load(std::memory_order_acquire) != RuntimeState::Ready) {
        return json{{"ok", false}, {"error", "Runtime is not initialized"}}.dump();
    }
    state_.store(RuntimeState::Busy, std::memory_order_release);
    cancel_token_.reset();

    int max_new_tokens = 128;
    if (!generation_config_json.empty()) {
        try {
            auto cfg = json::parse(generation_config_json);
            max_new_tokens = cfg.value("max_new_tokens", max_new_tokens);
        } catch (const std::exception& ex) {
            state_.store(RuntimeState::Ready, std::memory_order_release);
            return json{{"ok", false}, {"error", std::string("Invalid generationConfig: ") + ex.what()}}.dump();
        }
    }

    GenerationResult res;
    Status st;
    if (image_path.empty()) {
        st = modules_->language->generate_text(prompt, max_new_tokens, token_cb, &cancel_token_, res);
    } else {
        st = ensure_vision_loaded();
        if (st.ok()) {
            std::vector<ContentItem> items;
            items.push_back({ContentItem::Type::ImagePath, image_path});
            if (!prompt.empty()) {
                items.push_back({ContentItem::Type::Text, prompt});
            }
            PreparedMultimodalInput prep;
            st = prepare_multimodal_inputs(items, modules_->backend, modules_->tokenizer,
                                           modules_->vision, modules_->mgvb, nullptr, prep);
            if (st.ok()) {
                st = modules_->language->generate_from_embeddings(
                    prep.embeddings, prep.positions_zyxt, prep.n_tokens, prep.rope_start,
                    max_new_tokens, token_cb, &cancel_token_, res);
            }
        }
    }

    state_.store(RuntimeState::Ready, std::memory_order_release);
    if (!st.ok()) {
        std::lock_guard<std::mutex> el(err_mutex_);
        last_error_ = st.message;
        return json{{"ok", false}, {"error", st.message}, {"code", static_cast<int>(st.code)}}.dump();
    }
    return json{
        {"ok", true},
        {"text", res.text},
        {"token_ids", res.token_ids},
        {"finish_reason", res.finish_reason},
        {"prompt_tokens", res.prompt_tokens},
        {"seconds", res.seconds},
        {"ttft_seconds", res.ttft_seconds},
    }.dump();
}

Status WePMSession::embed_text(const std::string& text, int dim, std::vector<float>& out) {
    std::lock_guard<std::mutex> lock(op_mutex_);
    if (!modules_ || state_.load(std::memory_order_acquire) != RuntimeState::Ready) {
        return Status::Error(ErrorCode::NotInitialized, "Runtime is not initialized");
    }
    state_.store(RuntimeState::Busy, std::memory_order_release);
    Status st = modules_->embedding->embed_text(text, dim, out);
    state_.store(RuntimeState::Ready, std::memory_order_release);
    if (!st.ok()) {
        std::lock_guard<std::mutex> el(err_mutex_);
        last_error_ = st.message;
    }
    return st;
}

Status WePMSession::embed_image(const std::string& image_path, int dim, std::vector<float>& out) {
    std::lock_guard<std::mutex> lock(op_mutex_);
    if (!modules_ || state_.load(std::memory_order_acquire) != RuntimeState::Ready) {
        return Status::Error(ErrorCode::NotInitialized, "Runtime is not initialized");
    }
    state_.store(RuntimeState::Busy, std::memory_order_release);
    Status st = ensure_vision_loaded();
    PreparedMultimodalInput prep;
    if (st.ok()) {
        st = prepare_multimodal_inputs(
            {{ContentItem::Type::ImagePath, image_path}},
            modules_->backend, modules_->tokenizer, modules_->vision, modules_->mgvb,
            &modules_->embedding->slot(), prep);
    }
    if (st.ok()) {
        st = modules_->embedding->embed_from_embeddings(
            prep.embeddings, prep.positions_zyxt, prep.n_tokens, dim, out);
    }
    state_.store(RuntimeState::Ready, std::memory_order_release);
    if (!st.ok()) {
        std::lock_guard<std::mutex> el(err_mutex_);
        last_error_ = st.message;
    }
    return st;
}

std::string WePMSession::decision(const std::string& request_json) {
    std::lock_guard<std::mutex> lock(op_mutex_);
    if (!modules_ || state_.load(std::memory_order_acquire) != RuntimeState::Ready) {
        return json{{"ok", false}, {"error", "Runtime is not initialized"}}.dump();
    }
    state_.store(RuntimeState::Busy, std::memory_order_release);

    DecisionRequest req;
    std::vector<std::string> image_paths;
    try {
        auto j = json::parse(request_json);
        const auto& q = j.at("questions").at("q");
        const std::string kind = q.at("type").get<std::string>();
        req.instructions = q.at("instructions").get<std::string>();

        if (j.contains("state") && !j["state"].is_null()) {
            if (j["state"].is_string()) {
                req.context = j["state"].get<std::string>();
            } else {
                req.context = j["state"].dump();
            }
        }
        if (req.context.empty()) {
            req.context = req.instructions;
        }

        if (kind == "choice") {
            req.kind = DecisionKind::Choice;
            for (auto& [k, v] : q.at("criteria").items()) {
                req.candidates.push_back({k, v.get<std::string>()});
            }
        } else if (kind == "score") {
            req.kind = DecisionKind::Score;
            size_t idx = 0;
            for (const auto& v : q.at("criteria")) {
                req.candidates.push_back({std::to_string(idx++), v.get<std::string>()});
            }
        } else if (kind == "noul") {
            req.kind = DecisionKind::Noul;
        } else {
            state_.store(RuntimeState::Ready, std::memory_order_release);
            return json{{"ok", false}, {"error", "Unsupported decision type: " + kind}}.dump();
        }

        if (j.contains("image_paths") && j["image_paths"].is_array()) {
            for (const auto& p : j["image_paths"]) {
                image_paths.push_back(p.get<std::string>());
            }
        }
    } catch (const std::exception& ex) {
        state_.store(RuntimeState::Ready, std::memory_order_release);
        return json{{"ok", false}, {"error", std::string("Invalid decision request JSON: ") + ex.what()}}.dump();
    }

    DecisionResult res;
    Status st;
    if (image_paths.empty()) {
        st = modules_->decision->decide_text(req, res);
    } else {
        st = ensure_vision_loaded();
        if (st.ok()) {
            std::vector<ContentItem> items;
            for (const auto& p : image_paths) {
                items.push_back({ContentItem::Type::ImagePath, p});
            }
            items.push_back({ContentItem::Type::Text, DecisionEngine::render_prompt(req)});
            PreparedMultimodalInput prep;
            st = prepare_multimodal_inputs(items, modules_->backend, modules_->tokenizer,
                                           modules_->vision, modules_->mgvb,
                                           &modules_->decision->slot(), prep);
            if (st.ok()) {
                st = modules_->decision->decide_from_embeddings(
                    req, prep.embeddings, prep.positions_zyxt, prep.n_tokens, res);
            }
        }
    }

    state_.store(RuntimeState::Ready, std::memory_order_release);
    if (!st.ok()) {
        std::lock_guard<std::mutex> el(err_mutex_);
        last_error_ = st.message;
        return json{{"ok", false}, {"error", st.message}, {"code", static_cast<int>(st.code)}}.dump();
    }

    json answer;
    if (req.kind == DecisionKind::Noul) {
        answer["noul"] = res.noul_probability;
    } else {
        json probs = json::object();
        for (size_t i = 0; i < req.candidates.size(); ++i) {
            probs[req.candidates[i].id] = res.probabilities[i];
        }
        answer["probabilities"] = probs;
    }
    return json{
        {"ok", true},
        {"answers", {{"q", answer}}},
        {"candidate_count", req.kind == DecisionKind::Noul ? 2 : req.candidates.size()},
    }.dump();
}

std::string WePMSession::perform_ocr(const std::string& image_path, int max_new_tokens) {
    if (image_path.empty()) {
        return json{{"ok", false}, {"error", "image_path must not be empty"}}.dump();
    }
    json gcfg = {{"max_new_tokens", max_new_tokens}};
    return generate("Extract and transcribe all visible text in this image accurately.",
                    image_path, gcfg.dump(), nullptr);
}

Status WePMSession::embed_document(const std::string& text,
                                   const ChunkConfig& chunk_cfg,
                                   int dim,
                                   std::vector<TextChunk>& chunks_out,
                                   std::vector<std::vector<float>>& embeddings_out) {
    chunks_out = TextProcessor::chunk_text(text, chunk_cfg);
    if (chunks_out.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Document text produced no chunks");
    }
    embeddings_out.clear();
    embeddings_out.reserve(chunks_out.size());
    for (const auto& ch : chunks_out) {
        std::vector<float> emb;
        Status st = embed_text(ch.text, dim, emb);
        if (!st.ok()) return st;
        embeddings_out.push_back(std::move(emb));
    }
    return Status::Ok();
}

Status WePMSession::index_document(const std::string& doc_id,
                                   const std::string& text,
                                   const std::string& metadata_json,
                                   const ChunkConfig& chunk_cfg,
                                   int dim) {
    if (doc_id.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "doc_id must not be empty");
    }
    if (dim != store_.dimension()) {
        return Status::Error(ErrorCode::InvalidArgument, "Embedding dim does not match store dimension");
    }
    std::vector<TextChunk> chunks;
    std::vector<std::vector<float>> embs;
    Status st = embed_document(text, chunk_cfg, dim, chunks, embs);
    if (!st.ok()) return st;

    for (size_t i = 0; i < chunks.size(); ++i) {
        EmbeddingRecord rec;
        rec.id = doc_id + "#chunk_" + std::to_string(chunks[i].index);
        rec.doc_id = doc_id;
        rec.modality = Modality::Text;
        rec.content = chunks[i].text;
        rec.metadata_json = metadata_json.empty() ? "{}" : metadata_json;
        rec.embedding = std::move(embs[i]);
        st = store_.upsert(rec);
        if (!st.ok()) return st;
    }
    return Status::Ok();
}

Status WePMSession::index_image(const std::string& doc_id,
                                const std::string& image_path,
                                const std::string& metadata_json,
                                int dim) {
    if (doc_id.empty() || image_path.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "doc_id and image_path must not be empty");
    }
    if (dim != store_.dimension()) {
        return Status::Error(ErrorCode::InvalidArgument, "Embedding dim does not match store dimension");
    }
    // Use fast 256x256 search resolution profile during gallery indexing (~4x+ faster)
    struct MaxPixelsGuard {
        int prev;
        explicit MaxPixelsGuard(int target) : prev(ImageProcessor::max_pixels()) {
            ImageProcessor::set_max_pixels(target);
        }
        ~MaxPixelsGuard() { ImageProcessor::set_max_pixels(prev); }
    } guard(ImageProcessor::kSearchMaxPixels);

    std::vector<float> emb;
    Status st = embed_image(image_path, dim, emb);
    if (!st.ok()) return st;

    EmbeddingRecord rec;
    rec.id = doc_id + "#image_0";
    rec.doc_id = doc_id;
    rec.modality = Modality::Image;
    rec.content = image_path;
    rec.metadata_json = metadata_json.empty() ? "{}" : metadata_json;
    rec.embedding = std::move(emb);
    return store_.upsert(rec);
}

Status WePMSession::update_document(const std::string& doc_id,
                                    const std::string& text,
                                    const std::string& metadata_json,
                                    const ChunkConfig& chunk_cfg,
                                    int dim) {
    Status st = store_.remove_by_doc_id(doc_id);
    if (!st.ok()) return st;
    return index_document(doc_id, text, metadata_json, chunk_cfg, dim);
}

Status WePMSession::remove_document(const std::string& doc_id) {
    return store_.remove_by_doc_id(doc_id);
}

namespace {
std::string serialize_hits(const std::vector<SearchHit>& hits) {
    json arr = json::array();
    for (const auto& h : hits) {
        arr.push_back({
            {"id", h.id},
            {"doc_id", h.doc_id},
            {"modality", h.modality == Modality::Image ? "image" : "text"},
            {"content", h.content},
            {"metadata", h.metadata_json},
            {"score", h.score},
            {"semantic_score", h.semantic_score},
            {"keyword_score", h.keyword_score},
        });
    }
    return json{{"ok", true}, {"hits", arr}, {"count", hits.size()}}.dump();
}
}  // namespace

std::string WePMSession::search_documents(const std::string& query_text,
                                          int top_k,
                                          float min_similarity,
                                          const std::string& metadata_filter_json,
                                          float semantic_weight,
                                          float keyword_weight) {
    if (query_text.empty()) {
        return json{{"ok", false}, {"error", "Query must not be empty"}}.dump();
    }
    SearchQuery q;
    q.text_query = query_text;
    q.top_k = top_k;
    q.min_similarity = min_similarity;
    q.filter_modality = true;
    q.modality = Modality::Text;
    q.metadata_filter_json = metadata_filter_json;
    q.semantic_weight = semantic_weight;
    q.keyword_weight = keyword_weight;

    if (semantic_weight > 0.0f) {
        Status st = embed_text(query_text, store_.dimension(), q.query_embedding);
        if (!st.ok()) {
            return json{{"ok", false}, {"error", st.message}, {"code", static_cast<int>(st.code)}}.dump();
        }
    }

    std::vector<SearchHit> hits;
    Status st = HybridSearchEngine::search(store_, q, hits);
    if (!st.ok()) {
        return json{{"ok", false}, {"error", st.message}, {"code", static_cast<int>(st.code)}}.dump();
    }
    return serialize_hits(hits);
}

std::string WePMSession::search_images(const std::string& query_text,
                                       int top_k,
                                       float min_similarity,
                                       const std::string& metadata_filter_json) {
    return cross_modal_search(query_text, "", static_cast<int>(Modality::Image),
                              top_k, min_similarity, metadata_filter_json);
}

std::string WePMSession::cross_modal_search(const std::string& query_text,
                                            const std::string& query_image_path,
                                            int target_modality,
                                            int top_k,
                                            float min_similarity,
                                            const std::string& metadata_filter_json) {
    if (query_text.empty() && query_image_path.empty()) {
        return json{{"ok", false}, {"error", "Either query_text or query_image_path must be provided"}}.dump();
    }
    SearchQuery q;
    q.top_k = top_k;
    q.min_similarity = min_similarity;
    q.metadata_filter_json = metadata_filter_json;
    q.semantic_weight = 1.0f;
    q.keyword_weight = 0.0f;
    if (target_modality == 0 || target_modality == 1) {
        q.filter_modality = true;
        q.modality = static_cast<Modality>(target_modality);
    }

    Status st;
    if (!query_image_path.empty()) {
        st = embed_image(query_image_path, store_.dimension(), q.query_embedding);
    } else {
        st = embed_text(query_text, store_.dimension(), q.query_embedding);
    }
    if (!st.ok()) {
        return json{{"ok", false}, {"error", st.message}, {"code", static_cast<int>(st.code)}}.dump();
    }

    std::vector<SearchHit> hits;
    st = HybridSearchEngine::search(store_, q, hits);
    if (!st.ok()) {
        return json{{"ok", false}, {"error", st.message}, {"code", static_cast<int>(st.code)}}.dump();
    }
    return serialize_hits(hits);
}

Status WePMSession::save_index(const std::string& path) const {
    return store_.save(path);
}

Status WePMSession::load_index(const std::string& path) {
    return store_.load(path);
}

}  // namespace wepm
