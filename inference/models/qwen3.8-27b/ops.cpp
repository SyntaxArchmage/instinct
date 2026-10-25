#include "qwen3.8-27b/ops.h"

#include <cmath>
#include <cstddef>

namespace instinct::models::qwen38 {
void rms_norm(const float* x, const float* weight, int size, float eps, float* out) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; ++i) sum_sq += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) out[i] = x[i] * scale * weight[i];
}

// Independent partial sums keep the MACs pipelined without fast-math reassociation.
void linear(const float* w, const float* x, int out_dim, int in_dim, float* y) {
    for (int o = 0; o < out_dim; ++o) {
        const float* row = w + static_cast<std::size_t>(o) * static_cast<std::size_t>(in_dim);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 3 < in_dim; i += 4) {
            s0 += row[i] * x[i];
            s1 += row[i + 1] * x[i + 1];
            s2 += row[i + 2] * x[i + 2];
            s3 += row[i + 3] * x[i + 3];
        }
        for (; i < in_dim; ++i) s0 += row[i] * x[i];
        y[o] = (s0 + s1) + (s2 + s3);
    }
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float silu(float x) { return x * sigmoid(x); }

void residual_add(const float* a, const float* b, int size, float* out) {
    for (int i = 0; i < size; ++i) out[i] = a[i] + b[i];
}
}  // namespace instinct::models::qwen38
