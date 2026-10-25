#pragma once

#include "qwen3.8-27b/config.h"

namespace instinct::models::qwen38 {
// Weights of one full-attention block. Shapes are GGUF order (ne[0] = input),
// stored row-major as [out, in].
struct FullAttentionWeights {
    const float* attn_norm;  // [hidden]
    const float* wq;         // [2*n_heads*head_dim, hidden]
    const float* wk;         // [n_kv_heads*head_dim, hidden]
    const float* wv;         // [n_kv_heads*head_dim, hidden]
    const float* wo;         // [hidden, n_heads*head_dim]
    const float* q_norm;     // [head_dim]
    const float* k_norm;     // [head_dim]
};

// Full-attention block: pre-norm, joint Q|gate projection, per-head Q/K RMSNorm,
// partial NeoX RoPE, causal GQA attention, sigmoid gate, output projection and
// residual add. x/out are [seq, hidden] row-major.
void full_attention_block(const Config& config, const FullAttentionWeights& weights,
                          const float* x, const int* positions, int seq, float* out);
}  // namespace instinct::models::qwen38
