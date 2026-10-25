#include "qwen3.8-27b/full_attention.h"

#include "instinct/kernel/ops.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace instinct::models::qwen38 {
using instinct::kernel::apply_rope;
using instinct::kernel::linear;
using instinct::kernel::residual_add;
using instinct::kernel::rms_norm;
using instinct::kernel::rope_inv_freq;
using instinct::kernel::rope_tables;
using instinct::kernel::sigmoid;

void full_attention_block(const Config& config, const FullAttentionWeights& weights,
                          const float* x, const int* positions, int seq, float* out) {
    const int hidden = static_cast<int>(config.embedding_length);
    const int n_heads = static_cast<int>(config.head_count);
    const int n_kv_heads = static_cast<int>(config.head_count_kv);
    const int head_dim = static_cast<int>(config.key_length);
    const int rot = static_cast<int>(config.rope_dimension_count);

    if (seq <= 0 || hidden <= 0 || n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        n_heads % n_kv_heads != 0 || rot < 0 || rot > head_dim || rot % 2 != 0) {
        throw std::invalid_argument("invalid attention configuration");
    }

    const int q_dim = n_heads * head_dim;
    const int kv_dim = n_kv_heads * head_dim;
    const int group = n_heads / n_kv_heads;
    const int half_rot = rot / 2;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    std::vector<float> normed(hidden);
    std::vector<float> q(static_cast<std::size_t>(seq) * q_dim);
    std::vector<float> gate(static_cast<std::size_t>(seq) * q_dim);
    std::vector<float> k(static_cast<std::size_t>(seq) * kv_dim);
    std::vector<float> v(static_cast<std::size_t>(seq) * kv_dim);
    std::vector<float> attn(static_cast<std::size_t>(seq) * q_dim);
    std::vector<float> scores(static_cast<std::size_t>(seq));
    std::vector<float> projected(hidden);
    std::vector<float> qg(2 * q_dim);
    std::vector<float> inv_freq(half_rot);
    std::vector<float> cos_table(half_rot);
    std::vector<float> sin_table(half_rot);

    rope_inv_freq(rot, config.rope_freq_base, inv_freq.data());

    // Projections, per-head Q/K norm, then RoPE.
    for (int t = 0; t < seq; ++t) {
        const std::size_t x_offset = static_cast<std::size_t>(t) * hidden;
        const std::size_t q_offset = static_cast<std::size_t>(t) * q_dim;
        const std::size_t kv_offset = static_cast<std::size_t>(t) * kv_dim;

        rope_tables(inv_freq.data(), rot, positions[t], cos_table.data(), sin_table.data());

        rms_norm(x + x_offset, weights.attn_norm, hidden, config.rms_epsilon, normed.data());
        linear(weights.wq, normed.data(), 2 * q_dim, hidden, qg.data());
        linear(weights.wk, normed.data(), kv_dim, hidden, k.data() + kv_offset);
        linear(weights.wv, normed.data(), kv_dim, hidden, v.data() + kv_offset);

        // Each head stores [q(head_dim), gate(head_dim)] in the joint projection.
        for (int h = 0; h < n_heads; ++h) {
            const float* q_head = qg.data() + static_cast<std::size_t>(h) * 2 * head_dim;
            float* q_out = q.data() + q_offset + static_cast<std::size_t>(h) * head_dim;
            float* gate_out = gate.data() + q_offset + static_cast<std::size_t>(h) * head_dim;
            rms_norm(q_head, weights.q_norm, head_dim, config.rms_epsilon, q_out);
            apply_rope(q_out, rot, cos_table.data(), sin_table.data());
            for (int d = 0; d < head_dim; ++d) gate_out[d] = q_head[head_dim + d];
        }
        for (int kh = 0; kh < n_kv_heads; ++kh) {
            float* k_out = k.data() + kv_offset + static_cast<std::size_t>(kh) * head_dim;
            rms_norm(k_out, weights.k_norm, head_dim, config.rms_epsilon, k_out);
            apply_rope(k_out, rot, cos_table.data(), sin_table.data());
        }
    }

    // Causal scaled dot-product attention over the sequence seen so far.
    for (int t = 0; t < seq; ++t) {
        const std::size_t q_offset = static_cast<std::size_t>(t) * q_dim;
        for (int h = 0; h < n_heads; ++h) {
            const int kv_head = h / group;
            const float* q_head = q.data() + q_offset + static_cast<std::size_t>(h) * head_dim;
            for (int j = 0; j <= t; ++j) {
                const float* k_head = k.data() + static_cast<std::size_t>(j) * kv_dim
                                      + static_cast<std::size_t>(kv_head) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_head[d] * k_head[d];
                scores[static_cast<std::size_t>(j)] = dot * scale;
            }

            float max_score = scores[0];
            for (int j = 1; j <= t; ++j) {
                if (scores[j] > max_score) max_score = scores[j];
            }
            float sum = 0.0f;
            for (int j = 0; j <= t; ++j) {
                const float weight = std::exp(scores[j] - max_score);
                scores[j] = weight;
                sum += weight;
            }
            const float inv_sum = 1.0f / sum;

            float* out_head = attn.data() + q_offset + static_cast<std::size_t>(h) * head_dim;
            for (int d = 0; d < head_dim; ++d) out_head[d] = 0.0f;
            for (int j = 0; j <= t; ++j) {
                const float weight = scores[j] * inv_sum;
                const float* v_head = v.data() + static_cast<std::size_t>(j) * kv_dim
                                      + static_cast<std::size_t>(kv_head) * head_dim;
                for (int d = 0; d < head_dim; ++d) out_head[d] += weight * v_head[d];
            }
        }
    }

    // Gate the attention output per head, project, then add the residual.
    for (int t = 0; t < seq; ++t) {
        const std::size_t q_offset = static_cast<std::size_t>(t) * q_dim;
        for (int h = 0; h < n_heads; ++h) {
            const float* gate_head = gate.data() + q_offset
                                     + static_cast<std::size_t>(h) * head_dim;
            float* out_head = attn.data() + q_offset + static_cast<std::size_t>(h) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                out_head[d] *= sigmoid(gate_head[d]);
            }
        }

        linear(weights.wo, attn.data() + q_offset, hidden, q_dim, projected.data());
        residual_add(x + static_cast<std::size_t>(t) * hidden, projected.data(), hidden,
                     out + static_cast<std::size_t>(t) * hidden);
    }
}
}  // namespace instinct::models::qwen38
