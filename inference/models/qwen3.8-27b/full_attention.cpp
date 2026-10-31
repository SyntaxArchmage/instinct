#include "qwen3.8-27b/full_attention.h"

#include "error.h"
#include "qwen3.8-27b/block_utils.h"

#include "kernel/ops.h"

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace instinct::models::qwen38 {
using instinct::kernel::apply_rope;
using instinct::kernel::attention;
using instinct::kernel::residual_add;
using instinct::kernel::rms_norm;
using instinct::kernel::rope_inv_freq;
using instinct::kernel::rope_tables;
using instinct::kernel::sigmoid;

std::optional<AttentionGeometry> attention_geometry(const Config& config,
                                                   std::string* error) {
    AttentionGeometry geometry;
    geometry.hidden = static_cast<int>(config.embedding_length);
    geometry.heads = static_cast<int>(config.head_count);
    geometry.kv_heads = static_cast<int>(config.head_count_kv);
    geometry.key_length = static_cast<int>(config.key_length);
    if (geometry.hidden <= 0 || geometry.heads <= 0 || geometry.kv_heads <= 0 ||
        geometry.key_length <= 0 || geometry.heads % geometry.kv_heads != 0) {
        return detail::reject(error, "invalid attention configuration");
    }
    // kernel::attention reads K and V with one head width, so a V of a different
    // width would be read as garbage. Refusing here is what keeps the cache
    // sizing and the block honest about the layout the kernel supports.
    if (config.value_length != config.key_length) {
        return detail::reject(error, "value_length differs from key_length");
    }
    geometry.q_dim = geometry.heads * geometry.key_length;
    geometry.kv_dim = geometry.kv_heads * geometry.key_length;
    geometry.kv_bytes_per_token =
        2 * static_cast<std::size_t>(geometry.kv_dim) * sizeof(float);
    return geometry;
}

void full_attention_block(const Config& config, const FullAttentionWeights& weights,
                          const float* x, int seq, int past, FullAttentionState& state,
                          float* out, int position) {
    const auto geometry = attention_geometry(config);
    const int rot = static_cast<int>(config.rope_dimension_count);
    if (seq <= 0 || past < 0 || !geometry || rot < 0 ||
        rot > geometry->key_length || rot % 2 != 0) {
        throw std::invalid_argument("invalid attention configuration");
    }
    const int hidden = geometry->hidden;
    const int n_heads = geometry->heads;
    const int n_kv_heads = geometry->kv_heads;
    const int head_dim = geometry->key_length;
    const int q_dim = geometry->q_dim;
    const int kv_dim = geometry->kv_dim;
    const int total = past + seq;
    const int rope_base = position >= 0 ? position : past;
    const int half_rot = rot / 2;

    state.k.resize(static_cast<std::size_t>(total) * kv_dim);
    state.v.resize(static_cast<std::size_t>(total) * kv_dim);
    state.scratch.resize(static_cast<std::size_t>(total));
    float* k_cache = state.k.data();
    float* v_cache = state.v.data();

    std::vector<float> normed(static_cast<std::size_t>(seq) * hidden);
    std::vector<float> qg(static_cast<std::size_t>(seq) * 2 * q_dim);
    std::vector<float> q(static_cast<std::size_t>(seq) * q_dim);
    std::vector<float> attn(static_cast<std::size_t>(seq) * q_dim);
    std::vector<float> projected(static_cast<std::size_t>(seq) * hidden);
    std::vector<float> inv_freq(half_rot);
    std::vector<float> cos_table(half_rot);
    std::vector<float> sin_table(half_rot);

    rope_inv_freq(rot, config.rope_freq_base, inv_freq.data());

    rms_norm_rows(x, weights.attn_norm, seq, hidden, config.rms_epsilon, normed.data());

    // Batched projections; K/V go into the cache rows [past, past + seq).
    project(weights.wq, normed.data(), seq, 2 * q_dim, hidden, qg.data());
    project(weights.wk, normed.data(), seq, kv_dim, hidden,
            k_cache + static_cast<std::size_t>(past) * kv_dim);
    project(weights.wv, normed.data(), seq, kv_dim, hidden,
            v_cache + static_cast<std::size_t>(past) * kv_dim);

    // Per-head Q/K norm, then RoPE.
    for (int t = 0; t < seq; ++t) {
        const std::size_t qg_offset = static_cast<std::size_t>(t) * 2 * q_dim;
        const std::size_t q_offset = static_cast<std::size_t>(t) * q_dim;
        const std::size_t kv_offset = static_cast<std::size_t>(past + t) * kv_dim;

        rope_tables(inv_freq.data(), rot, rope_base + t, cos_table.data(),
                    sin_table.data());

        // Each head stores [q(head_dim), gate(head_dim)] in the joint projection.
        for (int h = 0; h < n_heads; ++h) {
            const float* q_head = qg.data() + qg_offset
                                  + static_cast<std::size_t>(h) * 2 * head_dim;
            float* q_out = q.data() + q_offset + static_cast<std::size_t>(h) * head_dim;
            rms_norm(q_head, weights.q_norm, head_dim, config.rms_epsilon, q_out);
            apply_rope(q_out, rot, cos_table.data(), sin_table.data());
        }
        for (int kh = 0; kh < n_kv_heads; ++kh) {
            float* k_out = k_cache + kv_offset + static_cast<std::size_t>(kh) * head_dim;
            rms_norm(k_out, weights.k_norm, head_dim, config.rms_epsilon, k_out);
            apply_rope(k_out, rot, cos_table.data(), sin_table.data());
        }
    }

    // Causal attention over the cached past plus the current chunk.
    attention(q.data(), k_cache, v_cache, seq, total, n_heads, n_kv_heads, head_dim,
              state.scratch.data(), attn.data());

    // Gate the attention output per head, project, then add the residual.
    for (int t = 0; t < seq; ++t) {
        const std::size_t qg_offset = static_cast<std::size_t>(t) * 2 * q_dim;
        const std::size_t q_offset = static_cast<std::size_t>(t) * q_dim;
        for (int h = 0; h < n_heads; ++h) {
            const float* gate_head = qg.data() + qg_offset
                                     + static_cast<std::size_t>(h) * 2 * head_dim
                                     + head_dim;
            float* out_head = attn.data() + q_offset + static_cast<std::size_t>(h) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                out_head[d] *= sigmoid(gate_head[d]);
            }
        }
    }

    project(weights.wo, attn.data(), seq, hidden, q_dim, projected.data());
    residual_add(x, projected.data(), seq * hidden, out);
}
}  // namespace instinct::models::qwen38
