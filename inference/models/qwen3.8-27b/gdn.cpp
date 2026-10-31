#include "qwen3.8-27b/gdn.h"

#include "error.h"
#include "qwen3.8-27b/block_utils.h"

#include "kernel/ops.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace instinct::models::qwen38 {
using instinct::kernel::conv1d;
using instinct::kernel::gdn_step;
using instinct::kernel::l2_normalize_heads;
using instinct::kernel::residual_add;
using instinct::kernel::rms_norm;
using instinct::kernel::sigmoid;
using instinct::kernel::silu;
using instinct::kernel::softplus;

std::optional<GdnStateShape> gdn_state_shape(const Config& config,
                                             std::string* error) {
    GdnStateShape shape;
    shape.hidden = static_cast<int>(config.embedding_length);
    shape.d_inner = static_cast<int>(config.ssm_inner_size);
    shape.head_k_dim = static_cast<int>(config.ssm_state_size);
    shape.n_k_heads = static_cast<int>(config.ssm_group_count);
    shape.n_v_heads = static_cast<int>(config.ssm_time_step_rank);
    shape.conv_kernel = static_cast<int>(config.ssm_conv_kernel);
    if (shape.hidden <= 0 || shape.d_inner <= 0 || shape.head_k_dim <= 0 ||
        shape.n_k_heads <= 0 || shape.n_v_heads <= 0 || shape.conv_kernel <= 0 ||
        shape.d_inner % shape.n_v_heads != 0 ||
        shape.n_v_heads % shape.n_k_heads != 0) {
        return detail::reject(error, "invalid GDN configuration");
    }
    shape.head_v_dim = shape.d_inner / shape.n_v_heads;
    shape.q_dim = shape.head_k_dim * shape.n_k_heads;
    shape.conv_channels = shape.d_inner + 2 * shape.q_dim;
    shape.window_values = static_cast<std::size_t>(shape.conv_kernel) *
                          static_cast<std::size_t>(shape.conv_channels);
    shape.recurrent_values = static_cast<std::size_t>(shape.n_v_heads) *
                            static_cast<std::size_t>(shape.head_k_dim) *
                            static_cast<std::size_t>(shape.head_v_dim);
    return shape;
}

void gdn_block(const Config& config, const GdnWeights& weights, const float* x, int seq,
               int past, GdnState& state, float* out) {
    const auto shape = gdn_state_shape(config);
    if (seq <= 0 || past < 0 || !shape) {
        throw std::invalid_argument("invalid GDN configuration");
    }
    const int hidden = shape->hidden;
    const int d_inner = shape->d_inner;
    const int head_k_dim = shape->head_k_dim;
    const int n_k_heads = shape->n_k_heads;
    const int n_v_heads = shape->n_v_heads;
    const int conv_kernel = shape->conv_kernel;
    const int head_v_dim = shape->head_v_dim;
    const int conv_channels = shape->conv_channels;
    const int q_dim = shape->q_dim;

    state.window.resize(shape->window_values);
    state.recurrent.resize(shape->recurrent_values);
    float* window = state.window.data();
    float* recurrent = state.recurrent.data();

    std::vector<float> normed(static_cast<std::size_t>(seq) * hidden);
    std::vector<float> qkv_proj(static_cast<std::size_t>(seq) * conv_channels);
    std::vector<float> gated(static_cast<std::size_t>(seq) * d_inner);
    std::vector<float> beta(static_cast<std::size_t>(seq) * n_v_heads);
    std::vector<float> alpha(static_cast<std::size_t>(seq) * n_v_heads);
    std::vector<float> convolved(conv_channels);
    std::vector<float> delta(head_v_dim);
    std::vector<float> o(head_v_dim);
    std::vector<float> projected(static_cast<std::size_t>(seq) * hidden);

    rms_norm_rows(x, weights.attn_norm, seq, hidden, config.rms_epsilon, normed.data());

    project(weights.wqkv, normed.data(), seq, conv_channels, hidden, qkv_proj.data());
    project(weights.z, normed.data(), seq, d_inner, hidden, gated.data());
    project(weights.beta, normed.data(), seq, n_v_heads, hidden, beta.data());
    project(weights.alpha, normed.data(), seq, n_v_heads, hidden, alpha.data());

    for (int t = 0; t < seq; ++t) {
        const std::size_t row = static_cast<std::size_t>((past + t) % conv_kernel);
        const std::size_t qkv_offset = static_cast<std::size_t>(t) * conv_channels;
        const std::size_t head_offset = static_cast<std::size_t>(t) * n_v_heads;
        float* gated_row = gated.data() + static_cast<std::size_t>(t) * d_inner;

        std::copy(qkv_proj.data() + qkv_offset,
                  qkv_proj.data() + qkv_offset + conv_channels,
                  window + row * conv_channels);
        conv1d(window, weights.conv1d, conv_channels, conv_kernel,
               static_cast<int>(row), convolved.data());
        for (int c = 0; c < conv_channels; ++c) convolved[c] = silu(convolved[c]);

        // Split Q | K | V and L2-normalize Q and K per key head.
        const std::size_t v_offset = static_cast<std::size_t>(2 * q_dim);
        l2_normalize_heads(convolved.data(), n_k_heads, head_k_dim, config.rms_epsilon);
        l2_normalize_heads(convolved.data() + static_cast<std::size_t>(q_dim), n_k_heads,
                           head_k_dim, config.rms_epsilon);

        for (int h = 0; h < n_v_heads; ++h) {
            beta[head_offset + h] = sigmoid(beta[head_offset + h]);
            alpha[head_offset + h] =
                softplus(alpha[head_offset + h] + weights.dt_bias[h]) * weights.a[h];
        }

        for (int h = 0; h < n_v_heads; ++h) {
            const int kh = h % n_k_heads;
            const float* q_head = convolved.data() + static_cast<std::size_t>(kh) * head_k_dim;
            const float* k_head = convolved.data() + static_cast<std::size_t>(q_dim) +
                                  static_cast<std::size_t>(kh) * head_k_dim;
            const float* v_head = convolved.data() + v_offset +
                                  static_cast<std::size_t>(h) * head_v_dim;
            float* s = recurrent + static_cast<std::size_t>(h) * head_k_dim * head_v_dim;

            gdn_step(s, q_head, k_head, v_head, alpha[head_offset + h],
                     beta[head_offset + h], head_k_dim, head_v_dim, delta.data(), o.data());

            rms_norm(o.data(), weights.ssm_norm, head_v_dim, config.rms_epsilon, o.data());
            for (int j = 0; j < head_v_dim; ++j) {
                const std::size_t index = static_cast<std::size_t>(h) * head_v_dim + j;
                gated_row[index] = o[j] * silu(gated_row[index]);
            }
        }
    }

    project(weights.ssm_out, gated.data(), seq, hidden, d_inner, projected.data());
    residual_add(x, projected.data(), seq * hidden, out);
}
}  // namespace instinct::models::qwen38
