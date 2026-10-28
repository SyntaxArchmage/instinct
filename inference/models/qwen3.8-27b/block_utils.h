#pragma once

#include "kernel/ops.h"

#include "qwen3.8-27b/matrix.h"

#include <cstddef>
#include <stdexcept>

namespace instinct::models::qwen38 {
// Batched typed projection: y[seq, out] = W[out, in] * x[seq, in]. Binding has
// already validated the matrix layout, so a rejection here is a programming
// error.
inline void project(const MatrixView& weight, const float* x, int seq, int out_dim,
                    int in_dim, float* y) {
    if (!kernel::linear(weight.data, weight.type, x, seq, out_dim, in_dim, y)) {
        throw std::runtime_error("matrix projection failed");
    }
}

// Index of the largest element; ties pick the first. Shared by the host and
// device greedy draft/spec paths so their accept decisions cannot drift.
inline int argmax(const float* values, int count) {
    int best = 0;
    float best_value = values[0];
    for (int i = 1; i < count; ++i) {
        if (values[i] > best_value) {
            best = i;
            best_value = values[i];
        }
    }
    return best;
}

// Row-batched RMSNorm; x/out are [seq, size].
inline void rms_norm_rows(const float* x, const float* weight, int seq, int size,
                          float eps, float* out) {
    for (int t = 0; t < seq; ++t) {
        const std::size_t offset = static_cast<std::size_t>(t) * size;
        kernel::rms_norm(x + offset, weight, size, eps, out + offset);
    }
}
}  // namespace instinct::models::qwen38
