#include "qwen3.8-27b/full_attention.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace instinct::models::qwen38 {
namespace {

// RMSNorm over `size` elements: x / sqrt(mean(x^2) + eps) * weight.
void rms_norm(const float* x, const float* weight, int size, float eps, float* out) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; ++i) sum_sq += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) out[i] = x[i] * scale * weight[i];
}

// y[o] = sum_i W[o*in + i] * x[i], with independent partial sums so the compiler
// can pipeline the MACs without requiring fast-math reassociation.
void linear(const float* w, const float* x, int out_dim, int in_dim, float* y) {
    for (int o = 0; o < out_dim; ++o) {
        const float* row = w + static_cast<std::size_t>(o) * static_cast<std::size_t>(in_dim);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 3 < in_dim; i += 4) {
            s0 += row[i] * x[i];
            s1 += row[i + 1] * x[i + 1];
            s2 += row[i + 2] * x[i + 2];
            s3 += row[i + 3] * x[i + 3];
        }
        for (; i < in_dim; ++i) s0 += row[i] * x[i];
        y[o] = (s0 + s1) + (s2 + s3);
    }
}

// Text-only MRoPE reduces to NeoX-style RoPE over the first `rot` dims:
// pair i with i + rot/2, theta = freq_base^(-2i/rot).
void apply_rope(float* v, int rot, const float* cos_table, const float* sin_table) {
    const int half = rot / 2;
    for (int i = 0; i < half; ++i) {
        const float a = v[i];
        const float b = v[i + half];
        v[i] = a * cos_table[i] - b * sin_table[i];
        v[i + half] = a * sin_table[i] + b * cos_table[i];
    }
}

}  // namespace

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

    for (int i = 0; i < half_rot; ++i) {
        inv_freq[i] = std::pow(config.rope_freq_base, -2.0f * static_cast<float>(i) / rot);
    }

    // Projections, per-head Q/K norm, then RoPE.
    for (int t = 0; t < seq; ++t) {
        const std::size_t x_offset = static_cast<std::size_t>(t) * hidden;
        const std::size_t q_offset = static_cast<std::size_t>(t) * q_dim;
        const std::size_t kv_offset = static_cast<std::size_t>(t) * kv_dim;

        for (int i = 0; i < half_rot; ++i) {
            const float angle = static_cast<float>(positions[t]) * inv_freq[i];
            cos_table[i] = std::cos(angle);
            sin_table[i] = std::sin(angle);
        }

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
                out_head[d] *= 1.0f / (1.0f + std::exp(-gate_head[d]));
            }
        }

        linear(weights.wo, attn.data() + q_offset, hidden, q_dim, projected.data());
        const float* residual = x + static_cast<std::size_t>(t) * hidden;
        float* dest = out + static_cast<std::size_t>(t) * hidden;
        for (int i = 0; i < hidden; ++i) dest[i] = residual[i] + projected[i];
    }
}
}  // namespace instinct::models::qwen38
