#pragma once

#include <cstddef>

namespace benchmark {
// ggml-backed reference operators for the Qwen3.8-27B operator set.
//
// Layouts follow GGUF order: ne[0] is the contiguous input dimension and 2D
// weights are row-major [out, in]. Each function returns false when the
// arguments are invalid or ggml rejects the type/shape; no function aborts.

// Dequantize `elements` values from a GGML block stream into f32.
bool dequantize(int ggml_type, const void* src, std::size_t elements, float* dst);

// Row `token` of an embedding table with `hidden` columns, as [vocab, hidden]
// rows. `table` points at the first row of the table.
bool embedding_lookup(const void* table, int ggml_type, int token, int hidden, float* out);

// x / sqrt(mean(x^2) + eps) * weight, over one row of `n` elements.
bool rms_norm(const float* x, const float* weight, int n, float eps, float* out);

// Independently normalize every head of [heads, dim] to unit L2 norm:
// x / sqrt(sum(x^2) + eps).
bool l2_normalize_heads(const float* x, int heads, int dim, float eps, float* out);

// y[o] = sum_i W[o*in + i] * x[i], with W stored as [out_dim, in_dim].
bool linear(const void* w, int w_type, const float* x, int out_dim, int in_dim, float* y);

bool sigmoid(const float* x, int n, float* out);
bool silu(const float* x, int n, float* out);
bool softplus(const float* x, int n, float* out);
bool residual_add(const float* a, const float* b, int n, float* out);

// Partial NeoX RoPE over the first `rot` elements of `v` at `position`:
// pair i with i + rot/2 and theta = freq_base^(-2i/rot).
bool rope(float* v, int rot, float freq_base, int position, float* out);

// Causal grouped-query attention. q and out are [seq, heads, head_dim]; k and
// v are [seq, kv_heads, head_dim]. `heads` must be a multiple of `kv_heads`.
bool attention(const float* q, const float* k, const float* v, int seq,
               int heads, int kv_heads, int head_dim, float* out);

// Causal depthwise conv1d with zero history before token 0. input and out are
// [seq, channels]; kernel is [channels, kernel_size] as stored in GGUF.
bool conv1d(const float* input, const float* kernel, int channels, int kernel_size,
            int seq, float* out);

// Gated delta net. q and k are [seq, k_heads, state_dim]; v and out are
// [seq, v_heads, state_dim]; gate is the per-v-head log decay [seq, v_heads];
// beta is [seq, v_heads]. `state` is [v_heads, state_dim, state_dim], holding
// the mathematical recurrent state S[i][j] row-major; it is read as the initial
// state and overwritten with the final state.
bool gdn(const float* q, const float* k, const float* v, const float* gate,
         const float* beta, int seq, int k_heads, int v_heads, int state_dim,
         float* out, float* state);
}  // namespace benchmark
