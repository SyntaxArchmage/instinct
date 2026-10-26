#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <system_error>
#include <vector>

namespace instinct::frontend {
// Shared numeric/token-list parsing for CLI flags and the token-ID HTTP query.
inline bool parse_integer(std::string_view text, long min, long max, long* value) {
    if (text.empty()) return false;
    long parsed = 0;
    const auto result =
        std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size() ||
        parsed < min || parsed > max) {
        return false;
    }
    *value = parsed;
    return true;
}

inline bool parse_unsigned(std::string_view text, std::uint64_t* value) {
    if (text.empty() || text.front() == '-') return false;
    std::uint64_t parsed = 0;
    const auto result =
        std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size()) {
        return false;
    }
    *value = parsed;
    return true;
}

inline bool parse_float(std::string_view text, double min, double max, double* value) {
    if (text.empty()) return false;
    double parsed = 0.0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed,
                                        std::chars_format::general);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size() ||
        !std::isfinite(parsed) || parsed < min || parsed > max) {
        return false;
    }
    *value = parsed;
    return true;
}

inline bool parse_tokens(std::string_view text, std::vector<std::int32_t>* tokens) {
    if (text.empty()) return false;
    constexpr long kMax = std::numeric_limits<std::int32_t>::max();
    tokens->reserve(static_cast<std::size_t>(
        std::count(text.begin(), text.end(), ',')) + 1);
    std::size_t begin = 0;
    while (begin < text.size()) {
        const std::size_t comma = text.find(',', begin);
        const std::string_view piece =
            text.substr(begin, comma == std::string_view::npos ? text.size() - begin
                                                               : comma - begin);
        long token = 0;
        if (!parse_integer(piece, 0, kMax, &token)) return false;
        tokens->push_back(static_cast<std::int32_t>(token));
        if (comma == std::string_view::npos) break;
        begin = comma + 1;
        if (begin == text.size()) return false;
    }
    return !tokens->empty();
}
}  // namespace instinct::frontend
