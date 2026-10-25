#pragma once

namespace instinct::models::qwen38 {
// CPU reference ops shared by the model blocks.

// x / sqrt(mean(x^2) + eps) * weight.
void rms_norm(const float* x, const float* weight, int size, float eps, float* out);

// y[o] = sum_i W[o*in + i] * x[i]; W is GGUF row-major [out, in].
void linear(const float* w, const float* x, int out_dim, int in_dim, float* y);

float sigmoid(float x);
float silu(float x);
}  // namespace instinct::models::qwen38
