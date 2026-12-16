#include "common/wepm_session.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model_dir> <sample_image> <large_image>\n", argv[0]);
        return 2;
    }
    const std::string model_dir = argv[1];
    const std::string sample_img = argv[2];
    const std::string large_img = argv[3];

    wepm::WePMSession session;
    std::printf("[STATUS_INIT] %s\n", session.get_status_json().c_str());

    wepm::Status st = session.initialize(model_dir, R"({"context_size":4096,"threads":4})");
    if (!st.ok()) {
        std::fprintf(stderr, "Session init failed: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("[STATUS_READY] %s\n", session.get_status_json().c_str());

    // 1. MGVB > 512 compression test (1280x1280 -> 1600 native tokens -> 512 MGVB tokens)
    std::string large_vqa = session.generate(
        "What color is the triangle and what text is at the bottom?",
        large_img,
        R"({"max_new_tokens":48})");
    std::printf("[MGVB_LARGE_VQA] %s\n", large_vqa.c_str());

    // 2. Large image embedding (MGVB compression path)
    std::vector<float> large_emb;
    st = session.embed_image(large_img, 1024, large_emb);
    if (!st.ok()) {
        std::fprintf(stderr, "Large embed failed: %s\n", st.message.c_str());
        return 1;
    }
    double norm = 0.0;
    for (float v : large_emb) norm += v * v;
    std::printf("[MGVB_LARGE_EMBED] dim=%zu norm=%.6f first4=[%.6f, %.6f, %.6f, %.6f]\n",
                large_emb.size(), std::sqrt(norm),
                large_emb[0], large_emb[1], large_emb[2], large_emb[3]);

    // 3. Multimodal Decision (image + choice)
    std::string mm_dec_req = std::string(R"({
        "state": "Inspect the attached image.",
        "image_paths": [")") + sample_img + R"("],
        "questions": {
            "q": {
                "type": "choice",
                "instructions": "Which shapes appear in the image?",
                "criteria": {
                    "square_circle": "A red square and a blue circle",
                    "triangle_star": "A green triangle and a yellow star"
                }
            }
        }
    })";
    std::string mm_dec = session.decision(mm_dec_req);
    std::printf("[MULTIMODAL_DECISION] %s\n", mm_dec.c_str());

    session.unload();
    std::printf("[STATUS_UNLOAD] %s\n", session.get_status_json().c_str());
    return 0;
}
