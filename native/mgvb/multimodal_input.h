#pragma once

#include "common/wepm_status.h"
#include "gguf_backend/gguf_backend.h"
#include "image_processor/image_processor.h"
#include "mgvb/mgvb.h"
#include "tokenizer/tokenizer.h"
#include "vision/vision_encoder.h"

#include <cstdint>
#include <string>
#include <vector>

namespace wepm {

struct ContentItem {
    enum class Type { Text, ImagePath };
    Type type = Type::Text;
    std::string value;
};

struct PreparedMultimodalInput {
    std::vector<float> embeddings;        // [n_tokens, hidden_size]
    std::vector<int32_t> positions_zyxt;  // [4, n_tokens] (sequence, height, width, temporal)
    int32_t n_tokens = 0;
    int32_t rope_start = 0;
};

// Prepares embeddings & 4D ZYXT positions for text + image(s).
// If slot_vector is non-null, appends kPadTokenId and replaces its embedding with *slot_vector
// and uses add_generation_prompt=false; otherwise add_generation_prompt=true.
Status prepare_multimodal_inputs(const std::vector<ContentItem>& items,
                                 const GgufBackend& backend,
                                 const Tokenizer& tokenizer,
                                 VisionEncoder& vision,
                                 const MgvbEngine& mgvb,
                                 const std::vector<float>* slot_vector,
                                 PreparedMultimodalInput& out);

}  // namespace wepm
