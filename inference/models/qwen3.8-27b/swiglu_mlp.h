#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/matrix.h"

namespace instinct::models::qwen38 {
// Weights of the dense SwiGLU FFN. Shapes are GGUF order (ne[0] = input).
struct SwiGluWeights {
    const float* post_attention_norm;  // [hidden]
    MatrixView gate;                   // [ffn, hidden]
    MatrixView up;                     // [ffn, hidden]
    MatrixView down;                   // [hidden, ffn]
};

// Post-attention norm, SwiGLU FFN, residual add. x/out are [seq, hidden].
void swiglu_mlp_block(const Config& config, const SwiGluWeights& weights, const float* x,
                      int seq, float* out);
}  // namespace instinct::models::qwen38
