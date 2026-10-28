#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/matrix.h"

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
