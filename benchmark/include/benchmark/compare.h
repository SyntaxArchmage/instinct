#pragma once

#include <cstddef>

namespace benchmark {
// Result of comparing two buffers. `exact` is true only when every compared
// value is bitwise identical. `mismatches` counts the values that fail the
// requested criterion (differing bytes for compare_exact, elements outside the
// tolerance for compare_floats). `first_bad` is the first differing byte or
// failing element index, or Diff::npos when nothing failed.
struct Diff {
    static constexpr std::size_t npos = static_cast<std::size_t>(-1);

    bool exact = true;
    std::size_t mismatches = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    std::size_t first_bad = npos;
};

// Bitwise comparison of two byte buffers.
Diff compare_exact(const void* a, const void* b, std::size_t bytes);

// Element-wise comparison of two f32 buffers. A pair passes when
// |a[i] - b[i]| <= atol + rtol * |b[i]| (b is the expected value). Identical
// NaN payloads and identical infinities pass; NaN against anything else, and
// an infinity against a finite value or an infinity of the other sign, fail.
Diff compare_floats(const float* a, const float* b, std::size_t n, double atol, double rtol);
}  // namespace benchmark
