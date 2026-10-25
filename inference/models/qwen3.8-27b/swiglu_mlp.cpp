#include "qwen3.8-27b/swiglu_mlp.h"

#include "instinct/kernel/ops.h"

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace instinct::models::qwen38 {
using instinct::kernel::linear;
using instinct::kernel::residual_add;
using instinct::kernel::rms_norm;
using instinct::kernel::silu;

void swiglu_mlp_block(const Config& config, const SwiGluWeights& weights, const float* x,
                      int seq, float* out) {
    const int hidden = static_cast<int>(config.embedding_length);
    const int ffn = static_cast<int>(config.feed_forward_length);
    if (seq <= 0 || hidden <= 0 || ffn <= 0) {
        throw std::invalid_argument("invalid SwiGLU configuration");
    }

    std::vector<float> normed(hidden);
    std::vector<float> gate(ffn);
    std::vector<float> up(ffn);
    std::vector<float> projected(hidden);

    for (int t = 0; t < seq; ++t) {
        const std::size_t offset = static_cast<std::size_t>(t) * hidden;
        rms_norm(x + offset, weights.post_attention_norm, hidden, config.rms_epsilon,
                 normed.data());
        linear(weights.gate, normed.data(), ffn, hidden, gate.data());
        linear(weights.up, normed.data(), ffn, hidden, up.data());

        for (int i = 0; i < ffn; ++i) up[i] = silu(gate[i]) * up[i];
        linear(weights.down, up.data(), hidden, ffn, projected.data());
        residual_add(x + offset, projected.data(), hidden, out + offset);
    }
}
}  // namespace instinct::models::qwen38
