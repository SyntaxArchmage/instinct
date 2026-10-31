#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/matrix.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace instinct::models::qwen38 {
// Weights of one gated delta net (GDN) block. Shapes are GGUF order (ne[0] = input),
// row-major [out, in] as consumed by the CPU reference ops; conv1d is
// [conv_channels, conv_kernel].
struct GdnWeights {
    const float* attn_norm;  // [hidden]
    MatrixView wqkv;         // [conv_channels, hidden]
    MatrixView z;            // [d_inner, hidden]
    const float* conv1d;     // [conv_channels, conv_kernel]
    MatrixView beta;         // [n_v_heads, hidden]
    MatrixView alpha;        // [n_v_heads, hidden]
    const float* dt_bias;    // [n_v_heads]
    const float* a;          // [n_v_heads], negative
    const float* ssm_norm;   // [head_v_dim]
    MatrixView ssm_out;      // [hidden, d_inner]
};

// Recurrent state for one GDN layer: the conv ring buffer and the per-v-head
// delta-rule state. The ModelState owns them.
struct GdnState {
    std::vector<float> window;     // [conv_kernel, conv_channels]
    std::vector<float> recurrent;  // [n_v_heads, key_dim, value_dim]
};

// The state's shape for one layer, in floats. `gdn_block` allocates exactly
// this, and the scheduler's KV budget is derived from it, so a GDN change
// reaches both from one place instead of two formulas drifting apart.
struct GdnStateShape {
    int hidden = 0;
    int d_inner = 0;
    int head_k_dim = 0;
    int head_v_dim = 0;
    int conv_kernel = 0;
    int conv_channels = 0;
    int n_k_heads = 0;
    int n_v_heads = 0;
    int q_dim = 0;  // n_k_heads * head_k_dim: the K and gate halves of qkv
    std::size_t window_values = 0;     // conv ring, per layer
    std::size_t recurrent_values = 0;  // delta-rule state, per layer
};

// nullopt with `error` when the config cannot describe a GDN state. The one
// place the GDN geometry is derived and validated: gdn_block, the CUDA block
// and the KV budget all read it rather than recomputing it.
std::optional<GdnStateShape> gdn_state_shape(const Config& config,
                                             std::string* error = nullptr);

// GDN block: pre-norm, QKV/Z projections, causal depthwise conv + SiLU, per-head
// L2 norm of Q/K, delta-rule recurrence, gated RMS norm, output projection and
// residual add. x/out are [seq, hidden] row-major. `past` is the number of tokens
// already processed by `state`; the current chunk continues the conv ring and
// recurrent state.
void gdn_block(const Config& config, const GdnWeights& weights, const float* x, int seq,
               int past, GdnState& state, float* out);
}  // namespace instinct::models::qwen38
