#include "qwen3.8-27b/gdn.h"

#include "kernel/ops.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace instinct::models::qwen38 {
using instinct::kernel::conv1d;
using instinct::kernel::gdn_step;
using instinct::kernel::l2_normalize_heads;
using instinct::kernel::linear;
using instinct::kernel::residual_add;
using instinct::kernel::rms_norm;
using instinct::kernel::sigmoid;
using instinct::kernel::silu;
using instinct::kernel::softplus;

void gdn_block(const Config& config, const GdnWeights& weights, const float* x, int seq,
               float* out) {
    const int hidden = static_cast<int>(config.embedding_length);
    const int d_inner = static_cast<int>(config.ssm_inner_size);
    const int head_k_dim = static_cast<int>(config.ssm_state_size);
    const int n_k_heads = static_cast<int>(config.ssm_group_count);
    const int n_v_heads = static_cast<int>(config.ssm_time_step_rank);
    const int conv_kernel = static_cast<int>(config.ssm_conv_kernel);

    if (seq <= 0 || hidden <= 0 || d_inner <= 0 || head_k_dim <= 0 || n_k_heads <= 0 ||
        n_v_heads <= 0 || conv_kernel <= 0 || d_inner % n_v_heads != 0 ||
        n_v_heads % n_k_heads != 0) {
        throw std::invalid_argument("invalid GDN configuration");
    }

    const int head_v_dim = d_inner / n_v_heads;
    const int conv_channels = d_inner + 2 * n_k_heads * head_k_dim;
    const int q_dim = head_k_dim * n_k_heads;
    const std::size_t history_rows = static_cast<std::size_t>(conv_kernel - 1);
    const std::size_t history_size = history_rows * static_cast<std::size_t>(conv_channels);

    std::vector<float> normed(hidden);
    // The K-1 rows before the current token, oldest first; zero history.
    std::vector<float> history(history_size, 0.0f);
    std::vector<float> raw(conv_channels);
    std::vector<float> convolved(conv_channels);
    std::vector<float> beta(n_v_heads);
    std::vector<float> alpha(n_v_heads);
    // Per v-head state S[key_dim][value_dim], initialized to zero.
    std::vector<float> state(static_cast<std::size_t>(n_v_heads) * head_k_dim * head_v_dim,
                             0.0f);
    std::vector<float> o(head_v_dim);
    std::vector<float> gated(d_inner);
    std::vector<float> projected(hidden);

    for (int t = 0; t < seq; ++t) {
        const std::size_t x_offset = static_cast<std::size_t>(t) * hidden;

        rms_norm(x + x_offset, weights.attn_norm, hidden, config.rms_epsilon, normed.data());
        linear(weights.wqkv, normed.data(), conv_channels, hidden, raw.data());
        linear(weights.z, normed.data(), d_inner, hidden, gated.data());

        // Causal depthwise conv: out[t][c] = sum_j w[c][j] * input[t - (K-1) + j][c].
        conv1d(raw.data(), history.data(), weights.conv1d, conv_channels, conv_kernel, 1,
               convolved.data());
        for (int c = 0; c < conv_channels; ++c) convolved[c] = silu(convolved[c]);
        if (conv_kernel > 1) {
            const std::size_t row = static_cast<std::size_t>(conv_channels);
            for (std::size_t i = row; i < history_size; ++i) history[i - row] = history[i];
            for (int c = 0; c < conv_channels; ++c) {
                history[history_size - row + static_cast<std::size_t>(c)] = raw[c];
            }
        }

        // Split Q | K | V and L2-normalize Q and K per key head.
        const std::size_t v_offset = static_cast<std::size_t>(2 * q_dim);
        l2_normalize_heads(convolved.data(), n_k_heads, head_k_dim, config.rms_epsilon);
        l2_normalize_heads(convolved.data() + static_cast<std::size_t>(q_dim), n_k_heads,
                           head_k_dim, config.rms_epsilon);

        linear(weights.beta, normed.data(), n_v_heads, hidden, beta.data());
        for (int h = 0; h < n_v_heads; ++h) beta[h] = sigmoid(beta[h]);

        linear(weights.alpha, normed.data(), n_v_heads, hidden, alpha.data());
        for (int h = 0; h < n_v_heads; ++h) {
            alpha[h] = softplus(alpha[h] + weights.dt_bias[h]) * weights.a[h];
        }

        for (int h = 0; h < n_v_heads; ++h) {
            const int kh = h % n_k_heads;
            const float* q_head = convolved.data() + static_cast<std::size_t>(kh) * head_k_dim;
            const float* k_head = convolved.data() + static_cast<std::size_t>(q_dim) +
                                  static_cast<std::size_t>(kh) * head_k_dim;
            const float* v_head = convolved.data() + v_offset +
                                  static_cast<std::size_t>(h) * head_v_dim;
            float* s = state.data() + static_cast<std::size_t>(h) * head_k_dim * head_v_dim;

            gdn_step(s, q_head, k_head, v_head, std::exp(alpha[h]), beta[h], head_k_dim,
                     head_v_dim, o.data());

            rms_norm(o.data(), weights.ssm_norm, head_v_dim, config.rms_epsilon, o.data());
            for (int j = 0; j < head_v_dim; ++j) {
                const std::size_t index =
                    static_cast<std::size_t>(h) * head_v_dim + j;
                gated[index] = o[j] * silu(gated[index]);
            }
        }

        linear(weights.ssm_out, gated.data(), hidden, d_inner, projected.data());
        residual_add(x + x_offset, projected.data(), hidden, out + x_offset);
    }
}
}  // namespace instinct::models::qwen38
