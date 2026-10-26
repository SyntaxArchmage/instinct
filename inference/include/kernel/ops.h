#pragma once

#include <cstdint>

namespace instinct::kernel {
// CPU reference operators. Model blocks compose these; they contain no model
// knowledge.

// x / sqrt(mean(x^2) + eps) * weight.
void rms_norm(const float* x, const float* weight, int size, float eps, float* out);

// y[o] = sum_i W[o*in + i] * x[i]; W is row-major [out, in].
void linear(const float* w, const float* x, int out_dim, int in_dim, float* y);

// Quantized weight matrix [out_dim, in_dim] in GGML block layout. Dequantizes
// one block at a time into a stack buffer and accumulates directly into the f32
// dot; no f32 row or matrix is materialized. Semantics are exact f32
// activations. `w_type` may be kTypeF32, which is identical to the f32 overload.
// Returns false for unsupported types, misaligned rows, or bad arguments.
bool linear(const void* w, std::int32_t w_type, const float* x, int out_dim, int in_dim,
            float* y);

// Batched typed linear: x is [seq, in_dim] and y is [seq, out_dim], both
// row-major. Each weight block is dequantized once and reused across a tile of
// sequence rows. Per-output accumulation order matches the single-row overload,
// so seq == 1 and the row-at-a-time form are bitwise identical.
bool linear(const void* w, std::int32_t w_type, const float* x, int seq, int out_dim,
            int in_dim, float* y);

float sigmoid(float x);
float silu(float x);
float softplus(float x);

// out[i] = a[i] * b[i].
void mul(const float* a, const float* b, int size, float* out);

// out[i] = a[i] + b[i].
void residual_add(const float* a, const float* b, int size, float* out);

// x / sqrt(sum(x^2) + eps), independently per head.
void l2_normalize_heads(float* values, int heads, int dim, float eps);

// Row `token` of a quantized [vocab, hidden] table, dequantized to f32. The
// caller guarantees token is inside the table. Returns false for an unsupported
// type, a misaligned row, or invalid arguments.
bool embedding_lookup(const void* table, std::int32_t type, int token, int hidden,
                      float* out);

// Partial NeoX-style RoPE: pair i with i + rot/2, theta = freq_base^(-2i/rot).
// inv_freq has rot/2 entries; cos/sin tables are per position.
void rope_inv_freq(int rot, float freq_base, float* inv_freq);
void rope_tables(const float* inv_freq, int rot, int position, float* cos_table,
                 float* sin_table);
void apply_rope(float* v, int rot, const float* cos_table, const float* sin_table);

// Causal scaled dot-product attention. q is [q_len, heads, head_dim]; k and v
// are [kv_len, kv_heads, head_dim]; out is [q_len, heads, head_dim]. Query t is
// at absolute position kv_len - q_len + t and attends to keys 0..position.
// heads must be a multiple of kv_heads. `scratch` is caller workspace of
// kv_len floats; the operator does not allocate.
void attention(const float* q, const float* k, const float* v, int q_len, int kv_len,
               int heads, int kv_heads, int head_dim, float* scratch, float* out);

// Causal depthwise conv1d over a [kernel_size, channels] ring buffer. `row`
// holds the current token; tap j reads row (row + 1 + j) % kernel_size, so j=0
// is the oldest input and j=kernel_size-1 is the current one. The caller writes
// the current row before the call. out is [channels].
void conv1d(const float* window, const float* kernel, int channels, int kernel_size,
            int row, float* out);

// One gated delta rule step for one value head. state is [key_dim, value_dim]
// row-major and is updated in place. `gate` is the log decay; `scratch` is
// caller workspace of value_dim floats. out[j] = (state^T q)[j] / sqrt(key_dim).
void gdn_step(float* state, const float* q, const float* k, const float* v, float gate,
              float beta, int key_dim, int value_dim, float* scratch, float* out);
}  // namespace instinct::kernel
