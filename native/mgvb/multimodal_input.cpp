#include "multimodal_input.h"

#include "llama.h"

#include <algorithm>
#include <cstring>

namespace wepm {

Status prepare_multimodal_inputs(const std::vector<ContentItem>& items,
                                 const GgufBackend& backend,
                                 const Tokenizer& tokenizer,
                                 VisionEncoder& vision,
                                 const MgvbEngine& mgvb,
                                 const std::vector<float>* slot_vector,
                                 PreparedMultimodalInput& out) {
    if (items.empty()) {
        return Status::Error(ErrorCode::InvalidArgument, "Content items must not be empty");
    }

    // 1. Preprocess images and build user prompt string with exact compact image_pad counts
    std::vector<ProcessedImage> proc_images;
    std::vector<int32_t> compact_counts;
    std::string user_content;

    for (const auto& item : items) {
        if (item.type == ContentItem::Type::Text) {
            user_content += item.value;
        } else {
            ProcessedImage img;
            Status st = ImageProcessor::process_file(item.value, img);
            if (!st.ok()) return st;
            int32_t compact = std::min(img.native_visual_tokens(), MgvbEngine::kTokenBudget);
            proc_images.push_back(std::move(img));
            compact_counts.push_back(compact);

            user_content += "<|vision_start|>";
            for (int32_t k = 0; k < compact; ++k) {
                user_content += "<|image_pad|>";
            }
            user_content += "<|vision_end|>";
        }
    }

    const bool add_gen = (slot_vector == nullptr);
    const std::string formatted = add_gen
        ? Tokenizer::format_chat_prompt(user_content, true)
        : Tokenizer::format_user_prompt(user_content, false);

    std::vector<int32_t> ids;
    Status st = tokenizer.encode(formatted, ids, true);
    if (!st.ok()) return st;

    if (slot_vector != nullptr) {
        ids.push_back(Tokenizer::kPadTokenId);
    }

    const int32_t n_tokens = static_cast<int32_t>(ids.size());
    const int width = backend.width();

    std::vector<float> embeddings;
    st = backend.lookup_embeddings(ids, embeddings);
    if (!st.ok()) return st;

    if (slot_vector != nullptr) {
        if (static_cast<int>(slot_vector->size()) != width) {
            return Status::Error(ErrorCode::InvalidArgument, "Slot vector size mismatch");
        }
        std::memcpy(embeddings.data() + static_cast<size_t>(n_tokens - 1) * width,
                    slot_vector->data(),
                    sizeof(float) * static_cast<size_t>(width));
    }

    // 2. Compute MGVB text query (mean + last of non-special tokens) if we have images
    std::vector<std::vector<std::array<int32_t, 3>>> image_positions;
    if (!proc_images.empty()) {
        const llama_vocab* vocab = backend.vocab();
        std::vector<int32_t> non_special_indices;
        for (int32_t i = 0; i < n_tokens; ++i) {
            if (slot_vector != nullptr && i == n_tokens - 1) continue;
            int32_t id = ids[static_cast<size_t>(i)];
            if (id == Tokenizer::kImageTokenId || id == Tokenizer::kVideoTokenId ||
                id == Tokenizer::kVisionStartTokenId || id == Tokenizer::kVisionEndTokenId ||
                id == Tokenizer::kPadTokenId || id == Tokenizer::kEosTokenId ||
                (vocab && llama_vocab_is_control(vocab, id))) {
                continue;
            }
            non_special_indices.push_back(i);
        }

        std::vector<float> query_emb;
        if (!non_special_indices.empty()) {
            query_emb.assign(static_cast<size_t>(width) * 2, 0.0f);
            for (int32_t idx : non_special_indices) {
                const float* row = embeddings.data() + static_cast<size_t>(idx) * width;
                for (int d = 0; d < width; ++d) {
                    query_emb[static_cast<size_t>(d)] += row[d];
                }
            }
            const float inv = 1.0f / static_cast<float>(non_special_indices.size());
            for (int d = 0; d < width; ++d) query_emb[static_cast<size_t>(d)] *= inv;
            const float* last_row = embeddings.data() +
                static_cast<size_t>(non_special_indices.back()) * width;
            std::memcpy(query_emb.data() + width, last_row, sizeof(float) * static_cast<size_t>(width));
        }

        // Encode & compress each image and splice into embeddings
        int32_t search_pos = 0;
        for (size_t img_i = 0; img_i < proc_images.size(); ++img_i) {
            std::vector<float> native_feat;
            st = vision.encode(proc_images[img_i], native_feat);
            if (!st.ok()) return st;

            MgvbOutput mgvb_out;
            st = mgvb.compress(native_feat, proc_images[img_i].grid_thw, query_emb, mgvb_out);
            if (!st.ok()) return st;

            // Find contiguous span of kImageTokenId
            while (search_pos < n_tokens &&
                   ids[static_cast<size_t>(search_pos)] != Tokenizer::kImageTokenId) {
                ++search_pos;
            }
            const int32_t expected_len = compact_counts[img_i];
            if (search_pos + expected_len > n_tokens) {
                return Status::Error(ErrorCode::InferenceFailed, "Image placeholder span mismatch");
            }
            std::memcpy(embeddings.data() + static_cast<size_t>(search_pos) * width,
                        mgvb_out.embeddings.data(),
                        mgvb_out.embeddings.size() * sizeof(float));
            search_pos += expected_len;
            image_positions.push_back(std::move(mgvb_out.positions));
        }
    }

    // 3. Build 4D positions [sequence, height, width, temporal] (ZYXT layout)
    std::vector<int32_t> pos_zyxt(static_cast<size_t>(4 * n_tokens), 0);
    for (int32_t i = 0; i < n_tokens; ++i) {
        pos_zyxt[static_cast<size_t>(i)] = i;  // sequence axis
    }

    if (proc_images.empty()) {
        for (int axis = 1; axis < 4; ++axis) {
            for (int32_t i = 0; i < n_tokens; ++i) {
                pos_zyxt[static_cast<size_t>(axis * n_tokens + i)] = i;
            }
        }
        out.rope_start = n_tokens;
    } else {
        int32_t st_pos = 0;
        int32_t st_idx = 0;
        int32_t max_rope = 0;
        for (size_t img_i = 0; img_i < image_positions.size(); ++img_i) {
            int32_t ed = st_pos;
            while (ed < n_tokens && ids[static_cast<size_t>(ed)] != Tokenizer::kImageTokenId) {
                ++ed;
            }
            const int32_t text_len = ed - st_pos;
            for (int32_t k = 0; k < text_len; ++k) {
                int32_t v = st_idx + k;
                pos_zyxt[static_cast<size_t>(1 * n_tokens + st_pos + k)] = v;  // height
                pos_zyxt[static_cast<size_t>(2 * n_tokens + st_pos + k)] = v;  // width
                pos_zyxt[static_cast<size_t>(3 * n_tokens + st_pos + k)] = v;  // temporal
                max_rope = std::max(max_rope, v);
            }
            const auto& vpos = image_positions[img_i];
            const int32_t vlen = static_cast<int32_t>(vpos.size());
            const int32_t v_offset = st_idx + text_len;
            for (int32_t k = 0; k < vlen; ++k) {
                // vpos[k] is (t, h, w); ZYXT is (seq, h, w, t)
                int32_t vt = vpos[static_cast<size_t>(k)][0] + v_offset;
                int32_t vh = vpos[static_cast<size_t>(k)][1] + v_offset;
                int32_t vw = vpos[static_cast<size_t>(k)][2] + v_offset;
                pos_zyxt[static_cast<size_t>(1 * n_tokens + ed + k)] = vh;
                pos_zyxt[static_cast<size_t>(2 * n_tokens + ed + k)] = vw;
                pos_zyxt[static_cast<size_t>(3 * n_tokens + ed + k)] = vt;
                max_rope = std::max({max_rope, vh, vw, vt});
            }
            st_pos = ed + vlen;
            st_idx = max_rope + 1;
        }
        if (st_pos < n_tokens) {
            for (int32_t k = st_pos; k < n_tokens; ++k) {
                int32_t v = st_idx + (k - st_pos);
                pos_zyxt[static_cast<size_t>(1 * n_tokens + k)] = v;
                pos_zyxt[static_cast<size_t>(2 * n_tokens + k)] = v;
                pos_zyxt[static_cast<size_t>(3 * n_tokens + k)] = v;
                max_rope = std::max(max_rope, v);
            }
        }
        out.rope_start = max_rope + 1;
    }

    out.embeddings = std::move(embeddings);
    out.positions_zyxt = std::move(pos_zyxt);
    out.n_tokens = n_tokens;
    return Status::Ok();
}

}  // namespace wepm
