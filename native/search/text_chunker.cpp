#include "text_chunker.h"

#include <algorithm>
#include <cctype>

namespace wepm {

std::string TextProcessor::normalize_text(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    bool in_space = true;
    for (unsigned char c : input) {
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!in_space) {
                out.push_back(' ');
                in_space = true;
            }
        } else {
            out.push_back(static_cast<char>(c));
            in_space = false;
        }
    }
    if (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }
    return out;
}

std::vector<TextChunk> TextProcessor::chunk_text(const std::string& input,
                                                 const ChunkConfig& config) {
    std::vector<TextChunk> chunks;
    const std::string norm = normalize_text(input);
    if (norm.empty()) return chunks;

    const size_t chunk_size = std::max<size_t>(1, config.chunk_size);
    const size_t overlap = std::min(config.overlap, chunk_size - 1);

    size_t start = 0;
    size_t idx = 0;
    while (start < norm.size()) {
        size_t end = std::min(start + chunk_size, norm.size());
        // Snap to word boundary if not at end of string
        if (end < norm.size()) {
            size_t space_pos = norm.rfind(' ', end);
            if (space_pos != std::string::npos && space_pos > start + chunk_size / 2) {
                end = space_pos;
            }
        }
        std::string piece = norm.substr(start, end - start);
        if (!piece.empty()) {
            chunks.push_back({idx++, start, end, std::move(piece)});
        }
        if (end >= norm.size()) break;
        size_t next_start = (end > overlap) ? (end - overlap) : end;
        // Advance past partial word if we backed up into one
        if (next_start > start && next_start < norm.size() && norm[next_start] != ' ') {
            size_t next_space = norm.find(' ', next_start);
            if (next_space != std::string::npos && next_space < end) {
                next_start = next_space + 1;
            }
        }
        if (next_start <= start) next_start = end;
        start = next_start;
    }
    return chunks;
}

}  // namespace wepm
