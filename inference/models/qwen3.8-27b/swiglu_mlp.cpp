#include "qwen3.8-27b/swiglu_mlp.h"

#include "qwen3.8-27b/block_utils.h"

#include "kernel/ops.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace instinct::models::qwen38 {
using instinct::kernel::residual_add;
using instinct::kernel::silu;

void swiglu_mlp_block(const Config& config, const SwiGluWeights& weights, const float* x,
                      int seq, float* out) {
    const int hidden = static_cast<int>(config.embedding_length);
    const int ffn = static_cast<int>(config.feed_forward_length);
    if (seq <= 0 || hidden <= 0 || ffn <= 0) {
        throw std::invalid_argument("invalid SwiGLU configuration");
    }

    std::vector<float> normed(static_cast<std::size_t>(seq) * hidden);
    std::vector<float> gate(static_cast<std::size_t>(seq) * ffn);
    std::vector<float> up(static_cast<std::size_t>(seq) * ffn);
    std::vector<float> projected(static_cast<std::size_t>(seq) * hidden);

    rms_norm_rows(x, weights.post_attention_norm, seq, hidden, config.rms_epsilon,
                  normed.data());
    project(weights.gate, normed.data(), seq, ffn, hidden, gate.data());
    project(weights.up, normed.data(), seq, ffn, hidden, up.data());
    for (std::size_t i = 0; i < up.size(); ++i) up[i] = silu(gate[i]) * up[i];
    project(weights.down, up.data(), seq, hidden, ffn, projected.data());
    residual_add(x, projected.data(), seq * hidden, out);
}
}  // namespace instinct::models::qwen38
