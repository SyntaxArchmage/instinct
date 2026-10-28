#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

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

// Token-sequence comparison. Sequences may differ in length (one side may stop
// on EOS earlier), so the useful metric is the equal leading prefix.
struct TokenDiff {
    std::size_t actual_size = 0;
    std::size_t expected_size = 0;
    std::size_t matched_prefix = 0;  // equal tokens before the first divergence
    bool same = false;               // equal length and every token equal
};

TokenDiff compare_token_sequences(const std::int32_t* actual, std::size_t actual_size,
                                  const std::int32_t* expected,
                                  std::size_t expected_size);

// Distribution-level comparison of two equal-length f32 logit buffers.
// `kl_expected_actual` is KL(P_expected || P_actual) accumulated in double:
// zero for identical distributions and larger when actual puts less mass where
// expected does. Logits are assumed finite. Top-1 indices
// break ties toward the lower token index; `margin` is the top-1 logit minus
// the best logit at another index (+infinity for a single token).
// `topk_actual`/`topk_expected` list the highest-logit indices in rank order
// (lower index first on ties), clamped to the buffer length; `topk_overlap`
// counts the tokens present in both sets. top_k == 0 leaves the sets empty.
struct DistributionDiff {
    double kl_expected_actual = 0.0;
    std::size_t top1_actual = 0;
    std::size_t top1_expected = 0;
    double margin_actual = 0.0;
    double margin_expected = 0.0;
    std::size_t topk_overlap = 0;
    std::vector<std::size_t> topk_actual;
    std::vector<std::size_t> topk_expected;
};

DistributionDiff compare_distributions(const float* actual, const float* expected,
                                       std::size_t n, std::size_t top_k);
}  // namespace benchmark
