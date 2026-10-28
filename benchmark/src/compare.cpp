#include "benchmark/compare.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <vector>

namespace benchmark {
namespace {
// Indices of the k highest values, rank order, ties toward the lower index.
std::vector<std::size_t> top_indices(const float* values, std::size_t n,
                                     std::size_t k) {
    std::vector<std::size_t> indices(n);
    for (std::size_t i = 0; i < n; ++i) indices[i] = i;
    const std::size_t count = std::min(k, n);
    std::partial_sort(indices.begin(), indices.begin() + count, indices.end(),
                      [values](std::size_t a, std::size_t b) {
                          if (values[a] != values[b]) return values[a] > values[b];
                          return a < b;
                      });
    indices.resize(count);
    return indices;
}

// Argmax and the best logit at another index. Ties take the lower index and
// yield a zero margin; a single value has an infinite margin.
std::size_t top1_with_margin(const float* values, std::size_t n, double* margin) {
    std::size_t index = 0;
    double best = values[0];
    double second = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 1; i < n; ++i) {
        const double value = values[i];
        if (value > best) {
            second = best;
            best = value;
            index = i;
        } else if (value > second) {
            second = value;
        }
    }
    *margin = best - second;
    return index;
}

double log_sum_exp(const float* values, std::size_t n, double max_value) {
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += std::exp(static_cast<double>(values[i]) - max_value);
    }
    return std::log(sum);
}
}  // namespace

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

DistributionDiff compare_distributions(const float* actual, const float* expected,
                                       std::size_t n, std::size_t top_k) {
    DistributionDiff diff;
    if (n == 0) return diff;

    diff.top1_actual = top1_with_margin(actual, n, &diff.margin_actual);
    diff.top1_expected = top1_with_margin(expected, n, &diff.margin_expected);

    if (top_k > 0) {
        diff.topk_actual = top_indices(actual, n, top_k);
        diff.topk_expected = top_indices(expected, n, top_k);
        std::vector<std::size_t> left = diff.topk_actual;
        std::vector<std::size_t> right = diff.topk_expected;
        std::sort(left.begin(), left.end());
        std::sort(right.begin(), right.end());
        std::vector<std::size_t> common;
        std::set_intersection(left.begin(), left.end(), right.begin(), right.end(),
                              std::back_inserter(common));
        diff.topk_overlap = common.size();
    }

    const double max_actual = actual[diff.top1_actual];
    const double max_expected = expected[diff.top1_expected];
    const double log_sum_actual = log_sum_exp(actual, n, max_actual);
    const double log_sum_expected = log_sum_exp(expected, n, max_expected);
    double kl = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double log_expected =
            (static_cast<double>(expected[i]) - max_expected) - log_sum_expected;
        const double probability_expected = std::exp(log_expected);
        if (probability_expected == 0.0) continue;
        const double log_actual =
            (static_cast<double>(actual[i]) - max_actual) - log_sum_actual;
        kl += probability_expected * (log_expected - log_actual);
    }
    // Clamp only negative rounding; NaN (non-finite logits) stays visible.
    diff.kl_expected_actual = kl < 0.0 ? 0.0 : kl;
    return diff;
}
}  // namespace benchmark
