#pragma once

#include <cerrno>
#include <cstdlib>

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
}  // namespace benchmark_tool
