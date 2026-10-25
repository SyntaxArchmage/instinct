#pragma once

#include "qwen3.8-27b/config.h"

namespace instinct::models::qwen38 {
// Weights of one gated delta net (GDN) block. Shapes are GGUF order (ne[0] = input),
// row-major [out, in] as consumed by the CPU reference ops; conv1d is
// [conv_channels, conv_kernel].
struct GdnWeights {
    const float* attn_norm;  // [hidden]
    const float* wqkv;       // [conv_channels, hidden]
    const float* z;          // [d_inner, hidden]
    const float* conv1d;     // [conv_channels, conv_kernel]
    const float* beta;       // [n_v_heads, hidden]
    const float* alpha;      // [n_v_heads, hidden]
    const float* dt_bias;    // [n_v_heads]
    const float* a;          // [n_v_heads], negative
    const float* ssm_norm;   // [head_v_dim]
    const float* ssm_out;    // [hidden, d_inner]
};

// GDN block: pre-norm, QKV/Z projections, causal depthwise conv + SiLU, per-head
// L2 norm of Q/K, delta-rule recurrence from a zero state, gated RMS norm, output
// projection and residual add. x/out are [seq, hidden] row-major.
void gdn_block(const Config& config, const GdnWeights& weights, const float* x, int seq,
               float* out);
}  // namespace instinct::models::qwen38
