#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace wepm {

struct ChunkConfig {
    size_t chunk_size = 512;   // target max characters per chunk
    size_t overlap = 64;       // overlap characters between consecutive chunks
};

struct TextChunk {
    size_t index = 0;
    size_t start_offset = 0;
    size_t end_offset = 0;
    std::string text;
};

class TextProcessor {
public:
    static std::string normalize_text(const std::string& input);
    static std::vector<TextChunk> chunk_text(const std::string& input,
                                             const ChunkConfig& config = {});
};

}  // namespace wepm
