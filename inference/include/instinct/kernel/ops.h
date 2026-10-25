#pragma once

namespace instinct::kernel {
// CPU reference operators. Model blocks compose these; they contain no model
// knowledge.

// x / sqrt(mean(x^2) + eps) * weight.
void rms_norm(const float* x, const float* weight, int size, float eps, float* out);

// y[o] = sum_i W[o*in + i] * x[i]; W is row-major [out, in].
void linear(const float* w, const float* x, int out_dim, int in_dim, float* y);

float sigmoid(float x);
float silu(float x);
float softplus(float x);

// out[i] = a[i] + b[i].
void residual_add(const float* a, const float* b, int size, float* out);

// x / sqrt(sum(x^2) + eps), independently per head.
void l2_normalize_heads(float* values, int heads, int dim, float eps);

// Partial NeoX-style RoPE: pair i with i + rot/2, theta = freq_base^(-2i/rot).
// inv_freq has rot/2 entries; cos/sin tables are per position.
void rope_inv_freq(int rot, float freq_base, float* inv_freq);
void rope_tables(const float* inv_freq, int rot, int position, float* cos_table,
                 float* sin_table);
void apply_rope(float* v, int rot, const float* cos_table, const float* sin_table);
}  // namespace instinct::kernel
