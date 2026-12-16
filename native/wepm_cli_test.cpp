#include "common/wepm_gguf_io.h"
#include "common/wepm_status.h"
#include "decision/decision_engine.h"
#include "embedding/embedding_engine.h"
#include "gguf_backend/gguf_backend.h"
#include "language/language_engine.h"
#include "mgvb/mgvb.h"
#include "mgvb/multimodal_input.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision_encoder.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <model_dir> [threads] [sample_image_path]\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1];
    const int threads = (argc >= 3) ? std::stoi(argv[2]) : 8;
    const std::string image_path = (argc >= 4) ? argv[3] : "";
    std::printf("=== %s | %s (powered by %s) ===\n",
                bygo::kProjectName, bygo::kEngineName, bygo::kUpstreamModel);
    const std::string lang_path = model_dir + "/language-Q4_K_M.gguf";
    const std::string mm_path = model_dir + "/multimodal-BF16.gguf";

    wepm::GgufBackend backend;
    wepm::Status st = backend.load(lang_path, 4096, threads, false);
    if (!st.ok()) {
        std::fprintf(stderr, "Load failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("Loaded language GGUF: width=%d vocab=%d\n", backend.width(), backend.vocabulary());

    wepm::GgufTensorStore mm_store;
    st = mm_store.open(mm_path);
    if (!st.ok()) {
        std::fprintf(stderr, "MM open failed: %s\n", st.message.c_str());
        return 1;
    }

    wepm::Tokenizer tokenizer(backend.vocab());
    wepm::LanguageEngine lang(backend, tokenizer);
    wepm::EmbeddingEngine embed(backend, tokenizer);
    wepm::DecisionEngine decision(backend, tokenizer);

    if (!embed.load(mm_store).ok() || !decision.load(mm_store).ok()) {
        std::fprintf(stderr, "Failed to load task heads from multimodal-BF16.gguf\n");
        return 1;
    }

    // 1. Text generation
    wepm::GenerationResult gen;
    wepm::CancelToken cancel;
    st = lang.generate_text("What is the capital of France? Answer in one short sentence.",
                            48, nullptr, &cancel, gen);
    if (!st.ok()) {
        std::fprintf(stderr, "Text gen failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("[TEXT_GEN] finish=%s tokens=%zu ttft=%.3fs total=%.3fs text=%s\n",
                gen.finish_reason.c_str(), gen.token_ids.size(), gen.ttft_seconds,
                gen.seconds, gen.text.c_str());

    // 2. Text embedding
    std::vector<float> emb;
    st = embed.embed_text("A red square and a blue circle on a light background.", 2048, emb);
    if (!st.ok()) {
        std::fprintf(stderr, "Text embed failed: %s\n", st.message.c_str());
        return 1;
    }
    double norm = 0.0;
    for (float v : emb) norm += v * v;
    std::printf("[TEXT_EMBED] dim=%zu norm=%.6f first8=[", emb.size(), std::sqrt(norm));
    for (int i = 0; i < 8; ++i) std::printf("%s%.6f", i ? ", " : "", emb[i]);
    std::printf("]\n");

    // 3. Decision: choice
    wepm::DecisionRequest choice_req{
        wepm::DecisionKind::Choice,
        "The user wants to open a local PDF invoice.",
        "Select the best action.",
        {
            {"open_pdf", "Open the PDF viewer"},
            {"play_music", "Play an audio track"},
            {"send_email", "Compose a new email"},
        },
    };
    wepm::DecisionResult choice_res;
    st = decision.decide_text(choice_req, choice_res);
    if (!st.ok()) {
        std::fprintf(stderr, "Decision choice failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("[DECISION_CHOICE] probs=[%.6f, %.6f, %.6f]\n",
                choice_res.probabilities[0], choice_res.probabilities[1], choice_res.probabilities[2]);

    // 4. Decision: score
    wepm::DecisionRequest score_req{
        wepm::DecisionKind::Score,
        "Battery level is 12% and charger is disconnected.",
        "Rate the urgency of enabling battery saver.",
        {
            {"0", "Low urgency"},
            {"1", "Moderate urgency"},
            {"2", "High urgency"},
        },
    };
    wepm::DecisionResult score_res;
    st = decision.decide_text(score_req, score_res);
    if (!st.ok()) {
        std::fprintf(stderr, "Decision score failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("[DECISION_SCORE] probs=[%.6f, %.6f, %.6f]\n",
                score_res.probabilities[0], score_res.probabilities[1], score_res.probabilities[2]);

    // 5. Decision: noul
    wepm::DecisionRequest noul_req{
        wepm::DecisionKind::Noul,
        "The file 'report_final.pdf' was downloaded successfully.",
        "Did the file download succeed?",
        {},
    };
    wepm::DecisionResult noul_res;
    st = decision.decide_text(noul_req, noul_res);
    if (!st.ok()) {
        std::fprintf(stderr, "Decision noul failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("[DECISION_NOUL] noul=%.6f\n", noul_res.noul_probability);

    // 6. Cancellation test
    cancel.cancel();
    wepm::GenerationResult cancel_gen;
    st = lang.generate_text("Count from 1 to 50.", 32, nullptr, &cancel, cancel_gen);
    std::printf("[CANCEL_TEST] ok=%d finish=%s tokens=%zu\n",
                st.ok() ? 1 : 0, cancel_gen.finish_reason.c_str(), cancel_gen.token_ids.size());

    // 7. Corrupt/missing file test
    wepm::GgufBackend bad_backend;
    wepm::Status bad_st = bad_backend.load(model_dir + "/nonexistent.gguf", 512, 2);
    std::printf("[MISSING_FILE_TEST] ok=%d code=%d msg=%s\n",
                bad_st.ok() ? 1 : 0, static_cast<int>(bad_st.code), bad_st.message.c_str());

    // 8. Multimodal Vision + MGVB tests (if sample_image_path provided)
    if (!image_path.empty()) {
        wepm::VisionEncoder vision;
        st = vision.load(mm_path, threads);
        if (!st.ok()) {
            std::fprintf(stderr, "Vision load failed: %s\n", st.message.c_str());
            return 1;
        }
        wepm::MgvbEngine mgvb;
        st = mgvb.load(mm_store);
        if (!st.ok()) {
            std::fprintf(stderr, "MGVB load failed: %s\n", st.message.c_str());
            return 1;
        }

        // 8a. Image VQA + OCR
        wepm::PreparedMultimodalInput vqa_in;
        st = wepm::prepare_multimodal_inputs(
            {
                {wepm::ContentItem::Type::ImagePath, image_path},
                {wepm::ContentItem::Type::Text, "Describe the shapes, colors, and text visible in this image."},
            },
            backend, tokenizer, vision, mgvb, nullptr, vqa_in);
        if (!st.ok()) {
            std::fprintf(stderr, "VQA prepare failed: %s\n", st.message.c_str());
            return 1;
        }
        wepm::GenerationResult vqa_gen;
        st = lang.generate_from_embeddings(vqa_in.embeddings, vqa_in.positions_zyxt,
                                           vqa_in.n_tokens, vqa_in.rope_start,
                                           64, nullptr, nullptr, vqa_gen);
        if (!st.ok()) {
            std::fprintf(stderr, "VQA generate failed: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("[IMAGE_VQA] finish=%s tokens=%zu ttft=%.3fs total=%.3fs text=%s\n",
                    vqa_gen.finish_reason.c_str(), vqa_gen.token_ids.size(), vqa_gen.ttft_seconds,
                    vqa_gen.seconds, vqa_gen.text.c_str());

        // 8b. Image embedding + cross-modal cosine similarity
        wepm::PreparedMultimodalInput emb_in;
        st = wepm::prepare_multimodal_inputs(
            {{wepm::ContentItem::Type::ImagePath, image_path}},
            backend, tokenizer, vision, mgvb, &embed.slot(), emb_in);
        if (!st.ok()) {
            std::fprintf(stderr, "Image embed prepare failed: %s\n", st.message.c_str());
            return 1;
        }
        std::vector<float> img_emb;
        st = embed.embed_from_embeddings(emb_in.embeddings, emb_in.positions_zyxt,
                                         emb_in.n_tokens, 2048, img_emb);
        if (!st.ok()) {
            std::fprintf(stderr, "Image embed failed: %s\n", st.message.c_str());
            return 1;
        }
        double cos_sim = 0.0;
        for (size_t i = 0; i < img_emb.size(); ++i) cos_sim += img_emb[i] * emb[i];
        std::printf("[IMAGE_EMBED] dim=%zu first8=[", img_emb.size());
        for (int i = 0; i < 8; ++i) std::printf("%s%.6f", i ? ", " : "", img_emb[i]);
        std::printf("] cross_modal_cos=%.6f\n", cos_sim);

        // 8c. Invalid image test
        wepm::ProcessedImage bad_img;
        wepm::Status img_st = wepm::ImageProcessor::process_file(model_dir + "/nonexistent.png", bad_img);
        std::printf("[INVALID_IMAGE_TEST] ok=%d code=%d\n",
                    img_st.ok() ? 1 : 0, static_cast<int>(img_st.code));
    }

    return 0;
}
