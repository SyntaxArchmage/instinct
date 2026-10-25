#pragma once

#include "qwen3.8-27b/config.h"

namespace instinct::models::qwen38 {
// Weights of the dense SwiGLU FFN. Shapes are GGUF order (ne[0] = input).
struct SwiGluWeights {
    const float* post_attention_norm;  // [hidden]
    const float* gate;                 // [ffn, hidden]
    const float* up;                   // [ffn, hidden]
    const float* down;                 // [hidden, ffn]
};

// Post-attention norm, SwiGLU FFN, residual add. x/out are [seq, hidden].
void swiglu_mlp_block(const Config& config, const SwiGluWeights& weights, const float* x,
                      int seq, float* out);
}  // namespace instinct::models::qwen38
