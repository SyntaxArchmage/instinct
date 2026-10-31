#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/matrix.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace instinct::models::qwen38 {
// Weights of one full-attention block. Shapes are GGUF order (ne[0] = input),
// stored row-major as [out, in].
struct FullAttentionWeights {
    const float* attn_norm;  // [hidden]
    MatrixView wq;           // [2*n_heads*head_dim, hidden]
    MatrixView wk;           // [n_kv_heads*head_dim, hidden]
    MatrixView wv;           // [n_kv_heads*head_dim, hidden]
    MatrixView wo;           // [hidden, n_heads*head_dim]
    const float* q_norm;     // [head_dim]
    const float* k_norm;     // [head_dim]
};

// Dense KV cache for one full-attention layer. k and v hold
// [tokens, kv_heads, head_dim] row-major; scratch is the attention workspace of
// `tokens` floats. The ModelState owns them.
struct FullAttentionState {
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> scratch;
};

// The per-layer shape the KV cache is laid out by. `full_attention_block`
// allocates from it and the scheduler's KV budget is derived from it, so a
// change to the cache row (a different dtype, a widened V) reaches both.
struct AttentionGeometry {
    int hidden = 0;
    int heads = 0;
    int kv_heads = 0;
    int key_length = 0;  // == value_length; a mismatch is refused, see below
    int q_dim = 0;       // heads * key_length
    int kv_dim = 0;      // kv_heads * key_length, one K or V row
    // K plus V for one token in one layer.
    std::size_t kv_bytes_per_token = 0;
};

// nullopt with `error` when the config cannot describe an attention cache.
std::optional<AttentionGeometry> attention_geometry(const Config& config,
                                                    std::string* error = nullptr);

// Full-attention block: pre-norm, joint Q|gate projection, per-head Q/K RMSNorm,
// partial NeoX RoPE, causal GQA attention, sigmoid gate, output projection and
// residual add. x/out are [seq, hidden] row-major. `past` is the number of
// tokens already in `state`; RoPE position for token t is position + t, where
// `position` is the absolute RoPE position of x[0] and a negative value means
// `past`. MTP passes an explicit position because its KV cache holds only draft
// tokens while RoPE still uses the main-sequence positions. The K/V for the
// current chunk are appended to `state`.
void full_attention_block(const Config& config, const FullAttentionWeights& weights,
                          const float* x, int seq, int past, FullAttentionState& state,
                          float* out, int position = -1);
}  // namespace instinct::models::qwen38
