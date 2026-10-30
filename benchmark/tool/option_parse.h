#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string_view>

namespace benchmark_tool {
// Strict decimal integer option parser: the whole string must be consumed and
// the value must land in [min, max]. Same grammar as the other CLI parsers.
inline bool parse_long_option(const char* text, long min, long max, long* out) {
    if (text == nullptr) return false;
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno != 0 || value < min || value > max) {
        return false;
    }
    *out = value;
    return true;
}

// Writes a raw dump or report in one pass; both tools report the same error.
inline bool write_raw(const char* path, const void* data, std::size_t bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(static_cast<const char*>(data),
                 static_cast<std::streamsize>(bytes));
    output.close();
    if (!output) std::fprintf(stderr, "error: cannot write %s\n", path);
    return static_cast<bool>(output);
}

inline bool write_raw(const char* path, std::string_view text) {
    return write_raw(path, text.data(), text.size());
}
}  // namespace benchmark_tool
