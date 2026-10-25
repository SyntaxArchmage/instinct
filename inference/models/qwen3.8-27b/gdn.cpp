#include "qwen3.8-27b/gdn.h"

#include "qwen3.8-27b/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace instinct::models::qwen38 {
namespace {
// Same softplus used by the ggml reference graph.
float softplus(float x) { return x > 20.0f ? x : std::log(1.0f + std::exp(x)); }

// x / sqrt(sum(x^2) + eps) per head; in place.
void l2_normalize_heads(float* values, int heads, int dim, float eps) {
    for (int h = 0; h < heads; ++h) {
        float* head = values + static_cast<std::size_t>(h) * dim;
        float sum_sq = 0.0f;
        for (int i = 0; i < dim; ++i) sum_sq += head[i] * head[i];
        const float inv = 1.0f / std::sqrt(sum_sq + eps);
        for (int i = 0; i < dim; ++i) head[i] *= inv;
    }
}
}  // namespace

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
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_k_dim));

    std::vector<float> normed(hidden);
    // Ring of conv_kernel raw qkv rows; row t % conv_kernel is the current token.
    std::vector<float> window(static_cast<std::size_t>(conv_kernel) * conv_channels, 0.0f);
    std::vector<float> convolved(conv_channels);
    std::vector<float> beta(n_v_heads);
    std::vector<float> alpha(n_v_heads);
    // Per v-head state S[key_dim][value_dim], initialized to zero.
    std::vector<float> state(static_cast<std::size_t>(n_v_heads) * head_k_dim * head_v_dim,
                             0.0f);
    std::vector<float> sk(head_v_dim);
    std::vector<float> delta(head_v_dim);
    std::vector<float> o(head_v_dim);
    std::vector<float> gated(d_inner);
    std::vector<float> projected(hidden);

    for (int t = 0; t < seq; ++t) {
        const std::size_t x_offset = static_cast<std::size_t>(t) * hidden;
        const int row = t % conv_kernel;
        float* newest = window.data() + static_cast<std::size_t>(row) * conv_channels;

        rms_norm(x + x_offset, weights.attn_norm, hidden, config.rms_epsilon, normed.data());
        linear(weights.wqkv, normed.data(), conv_channels, hidden, newest);
        linear(weights.z, normed.data(), d_inner, hidden, gated.data());

        // Causal depthwise conv: out[t][c] = sum_j w[c][j] * input[t - (K-1) + j][c].
        // Tap j lives at ring row (row + 1 + j) % K, so j = 0 is the oldest input.
        for (int c = 0; c < conv_channels; ++c) {
            float sum = 0.0f;
            for (int j = 0; j < conv_kernel; ++j) {
                const int tap_row = (row + 1 + j) % conv_kernel;
                const std::size_t index =
                    static_cast<std::size_t>(tap_row) * conv_channels + c;
                const std::size_t w_index = static_cast<std::size_t>(c) * conv_kernel + j;
                sum += weights.conv1d[w_index] * window[index];
            }
            convolved[c] = silu(sum);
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

            const float decay = std::exp(alpha[h]);
            for (int j = 0; j < head_v_dim; ++j) sk[j] = 0.0f;
            for (int i = 0; i < head_k_dim; ++i) {
                for (int j = 0; j < head_v_dim; ++j) {
                    sk[j] += s[i * head_v_dim + j] * decay * k_head[i];
                }
            }
            for (int j = 0; j < head_v_dim; ++j) {
                delta[j] = (v_head[j] - sk[j]) * beta[h];
            }
            for (int i = 0; i < head_k_dim; ++i) {
                for (int j = 0; j < head_v_dim; ++j) {
                    float& cell = s[i * head_v_dim + j];
                    cell = cell * decay + k_head[i] * delta[j];
                }
            }
            std::fill(o.begin(), o.end(), 0.0f);
            for (int i = 0; i < head_k_dim; ++i) {
                for (int j = 0; j < head_v_dim; ++j) {
                    o[j] += s[i * head_v_dim + j] * q_head[i];
                }
            }
            for (int j = 0; j < head_v_dim; ++j) o[j] *= q_scale;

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
