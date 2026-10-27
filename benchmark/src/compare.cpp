#include "benchmark/compare.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace benchmark {

Diff compare_exact(const void* a, const void* b, std::size_t bytes) {
    Diff diff;
    if (a == b || bytes == 0) return diff;

    const auto* left = static_cast<const unsigned char*>(a);
    const auto* right = static_cast<const unsigned char*>(b);
    for (std::size_t i = 0; i < bytes; ++i) {
        if (left[i] == right[i]) continue;
        diff.exact = false;
        ++diff.mismatches;
        if (diff.first_bad == Diff::npos) diff.first_bad = i;
    }
    return diff;
}

Diff compare_floats(const float* a, const float* b, std::size_t n, double atol, double rtol) {
    Diff diff;
    const auto fail = [&diff](std::size_t index) {
        ++diff.mismatches;
        if (diff.first_bad == Diff::npos) diff.first_bad = index;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const float actual = a[i];
        const float expected = b[i];

        std::uint32_t actual_bits = 0;
        std::uint32_t expected_bits = 0;
        std::memcpy(&actual_bits, &actual, sizeof actual_bits);
        std::memcpy(&expected_bits, &expected, sizeof expected_bits);
        if (actual_bits == expected_bits) continue;

        diff.exact = false;

        const bool actual_nan = std::isnan(actual);
        const bool expected_nan = std::isnan(expected);
        if (actual_nan && expected_nan) continue;  // same class, different payload
        if (actual == expected) continue;          // e.g. +0.0 against -0.0

        if (actual_nan || expected_nan) {
            diff.max_abs = std::numeric_limits<double>::infinity();
            diff.max_rel = diff.max_abs;
            fail(i);
            continue;
        }

        // A tolerance test cannot classify infinities: atol + rtol * inf is inf,
        // so any comparison against an infinite expected value would pass. Same
        // sign infinities were already accepted by `actual == expected` above.
        if (std::isinf(actual) || std::isinf(expected)) {
            diff.max_abs = std::numeric_limits<double>::infinity();
            diff.max_rel = diff.max_abs;
            fail(i);
            continue;
        }

        const double actual_value = actual;
        const double expected_value = expected;
        const double error = std::fabs(actual_value - expected_value);
        const double magnitude = std::fabs(expected_value);
        const double relative = magnitude > 0.0 ? error / magnitude : error;

        diff.max_abs = std::max(diff.max_abs, error);
        diff.max_rel = std::max(diff.max_rel, relative);
        if (error <= atol + rtol * magnitude) continue;

        fail(i);
    }
    return diff;
}

TokenDiff compare_token_sequences(const std::int32_t* actual, std::size_t actual_size,
                                  const std::int32_t* expected,
                                  std::size_t expected_size) {
    TokenDiff diff;
    diff.actual_size = actual_size;
    diff.expected_size = expected_size;
    const std::size_t shorter = std::min(actual_size, expected_size);
    while (diff.matched_prefix < shorter &&
           actual[diff.matched_prefix] == expected[diff.matched_prefix]) {
        ++diff.matched_prefix;
    }
    diff.same = actual_size == expected_size && diff.matched_prefix == actual_size;
    return diff;
}

}  // namespace benchmark
