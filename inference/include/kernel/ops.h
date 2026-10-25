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

// Causal scaled dot-product attention. q and out are [seq, heads, head_dim];
// k and v are [seq, kv_heads, head_dim]. heads must be a multiple of kv_heads;
// head h reads kv head h / (heads / kv_heads). `scores` is caller scratch of
// `seq` floats; the operator does not allocate.
void attention(const float* q, const float* k, const float* v, int seq, int heads,
               int kv_heads, int head_dim, float* scores, float* out);

// Causal depthwise conv1d:
// out[t][c] = sum_j kernel[c][j] * input[t-(kernel_size-1)+j][c].
// history holds the kernel_size-1 input rows before token 0 ([kernel_size-1,
// channels], oldest first) and may be nullptr for zero history. input and out
// are [seq, channels]; kernel is [channels, kernel_size] as stored in GGUF.
void conv1d(const float* input, const float* history, const float* kernel, int channels,
            int kernel_size, int seq, float* out);

// One gated delta rule step for one value head. state is [key_dim, value_dim]
// row-major and is updated in place. out[j] = (state^T q)[j] / sqrt(key_dim);
// `out` also serves as the delta scratch, so it must not alias the state.
void gdn_step(float* state, const float* q, const float* k, const float* v, float decay,
              float beta, int key_dim, int value_dim, float* out);
}  // namespace instinct::kernel
