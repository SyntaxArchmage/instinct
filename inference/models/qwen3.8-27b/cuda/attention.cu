#include "qwen3.8-27b/cuda/attention.h"

#include "qwen3.8-27b/error.h"

#include "kernel/cuda/attention.h"
#include "kernel/cuda/elementwise.h"
#include "kernel/cuda/linear.h"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/rope.h"
#include "kernel/cuda/launch.cuh"
#include "kernel/ops.h"
#include "kernel/quant.h"

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::reject;

namespace {
// H800-tuned: decode at depth splits the KV range so each warp owns at most
// ~128 keys. The thresholds are a one-off smoke choice; adaptive splits are
// tracked in the design OPEN.
constexpr int kDecodeSplitMinKeys = 64;

int decode_splits(int total) {
    if (total >= 1024) return 16;
    if (total >= 256) return 8;
    return 4;
}

struct AttentionDims {
    int hidden = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
};

AttentionDims attention_dims(const Config& config) {
    return {static_cast<int>(config.embedding_length),
            static_cast<int>(config.head_count),
            static_cast<int>(config.head_count_kv),
            static_cast<int>(config.key_length)};
}

bool valid_dims(const AttentionDims& dims) {
    return dims.hidden > 0 && dims.heads > 0 && dims.kv_heads > 0 &&
           dims.head_dim > 0 && dims.heads % dims.kv_heads == 0;
}
}  // namespace

std::optional<DeviceAttentionWeights> upload_attention_weights(
    const Config& config, const FullAttentionWeights& weights, std::string* error) {
    const AttentionDims dims = attention_dims(config);
    if (!valid_dims(dims)) return reject(error, "invalid attention dimensions");
    const int q_dim = dims.heads * dims.head_dim;
    const int kv_dim = dims.kv_heads * dims.head_dim;
    if (!kc::linear_supports(weights.wq.type) ||
        !kc::linear_supports(weights.wk.type) ||
        !kc::linear_supports(weights.wv.type) ||
        !kc::linear_supports(weights.wo.type)) {
        return reject(error, "unsupported attention weight type");
    }

    DeviceAttentionWeights result;
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(dims.hidden) * sizeof(float);
    const std::size_t head_bytes =
        static_cast<std::size_t>(dims.head_dim) * sizeof(float);
    if (!result.attn_norm.allocate(hidden_bytes) ||
        !result.attn_norm.upload(weights.attn_norm, hidden_bytes)) {
        return reject(error, "cannot upload attn_norm");
    }
    if (!result.q_norm.allocate(head_bytes) ||
        !result.q_norm.upload(weights.q_norm, head_bytes)) {
        return reject(error, "cannot upload q_norm");
    }
    if (!result.k_norm.allocate(head_bytes) ||
        !result.k_norm.upload(weights.k_norm, head_bytes)) {
        return reject(error, "cannot upload k_norm");
    }
    if (!result.wq.upload(weights.wq.data, weights.wq.type, 2 * q_dim, dims.hidden)) {
        return reject(error, "cannot upload wq");
    }
    if (!result.wk.upload(weights.wk.data, weights.wk.type, kv_dim, dims.hidden)) {
        return reject(error, "cannot upload wk");
    }
    if (!result.wv.upload(weights.wv.data, weights.wv.type, kv_dim, dims.hidden)) {
        return reject(error, "cannot upload wv");
    }
    if (!result.wo.upload(weights.wo.data, weights.wo.type, dims.hidden, q_dim)) {
        return reject(error, "cannot upload wo");
    }
    return result;
}

bool DeviceAttentionState::reserve(int total, int kv_dim, int past) {
    if (total <= 0 || kv_dim <= 0 || past < 0 || past > total) return false;
    if (this->kv_dim == kv_dim && capacity >= total) return true;
    const int next_capacity =
        this->kv_dim == kv_dim ? std::max(total, capacity * 2) : total;
    const std::size_t bytes =
        static_cast<std::size_t>(next_capacity) * kv_dim * sizeof(float);
    if (this->kv_dim == kv_dim) {
        if (!k.reserve(bytes) || !v.reserve(bytes)) return false;
    } else {
        runtime::cuda::DeviceBuffer next_k;
        runtime::cuda::DeviceBuffer next_v;
        if (!next_k.allocate(bytes) || !next_v.allocate(bytes)) return false;
        k = std::move(next_k);
        v = std::move(next_v);
    }
    capacity = next_capacity;
    this->kv_dim = kv_dim;
    return true;
}

bool DeviceAttentionWorkspace::reserve(int seq, int hidden, int q_dim, int half_rot) {
    if (seq <= 0 || hidden <= 0 || q_dim <= 0 || half_rot < 0) return false;
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(seq) * hidden * sizeof(float);
    const std::size_t q_bytes = static_cast<std::size_t>(seq) * q_dim * sizeof(float);
    if (!normed.reserve(hidden_bytes) || !qg.reserve(2 * q_bytes) ||
        !q.reserve(q_bytes) || !attn.reserve(q_bytes)) {
        return false;
    }
    if (half_rot > 0) {
        const std::size_t table_bytes =
            static_cast<std::size_t>(seq) * half_rot * sizeof(float);
        if (!cos_table.reserve(table_bytes) || !sin_table.reserve(table_bytes)) {
            return false;
        }
    }
    return true;
}

kc::Status full_attention_block(const Config& config,
                                const DeviceAttentionWeights& weights, const float* x,
                                int seq, int past, DeviceAttentionState* state,
                                DeviceAttentionWorkspace* workspace, float* out,
                                int position) {
    if (x == nullptr || out == nullptr || state == nullptr || workspace == nullptr ||
        seq <= 0 || past < 0) {
        return kc::Status::Error;
    }
    const AttentionDims dims = attention_dims(config);
    const int rot = static_cast<int>(config.rope_dimension_count);
    if (!valid_dims(dims) || rot < 0 || rot > dims.head_dim || rot % 2 != 0) {
        return kc::Status::Error;
    }
    const int q_dim = dims.heads * dims.head_dim;
    const int kv_dim = dims.kv_heads * dims.head_dim;
    const int half_rot = rot / 2;
    const int total = past + seq;
    const int rope_base = position >= 0 ? position : past;
    if (!workspace->reserve(seq, dims.hidden, q_dim, half_rot) ||
        !state->reserve(total, kv_dim, past)) {
        return kc::Status::Error;
    }
    // Decode at depth is latency-bound on the serial KV loop; split it across
    // warps and combine the online-softmax partials.
    const bool split_decode = seq == 1 && total >= kDecodeSplitMinKeys;
    const int splits = split_decode ? decode_splits(total) : 1;
    if (split_decode) {
        const std::size_t partial_bytes =
            kc::attention_split_scratch(dims.heads, splits, dims.head_dim) *
            sizeof(float);
        if (!workspace->split_partials.reserve(partial_bytes)) {
            return kc::Status::Error;
        }
    }

    const bool tables_cached =
        half_rot > 0 && workspace->rope_position == rope_base &&
        workspace->rope_tokens == seq && workspace->rope_rot == rot &&
        workspace->rope_freq_base == config.rope_freq_base;
    if (half_rot > 0 && !tables_cached) {
        std::vector<float> inv_freq(static_cast<std::size_t>(half_rot));
        std::vector<float> cos_table(static_cast<std::size_t>(seq) * half_rot);
        std::vector<float> sin_table(cos_table.size());
        instinct::kernel::rope_inv_freq(rot, config.rope_freq_base, inv_freq.data());
        for (int t = 0; t < seq; ++t) {
            instinct::kernel::rope_tables(
                inv_freq.data(), rot, rope_base + t,
                cos_table.data() + static_cast<std::size_t>(t) * half_rot,
                sin_table.data() + static_cast<std::size_t>(t) * half_rot);
        }
        const std::size_t table_bytes = cos_table.size() * sizeof(float);
        if (!workspace->cos_table.upload(cos_table.data(), table_bytes) ||
            !workspace->sin_table.upload(sin_table.data(), table_bytes)) {
            return kc::Status::Error;
        }
        workspace->rope_position = rope_base;
        workspace->rope_tokens = seq;
        workspace->rope_rot = rot;
        workspace->rope_freq_base = config.rope_freq_base;
    }

    float* normed = static_cast<float*>(workspace->normed.data());
    float* qg = static_cast<float*>(workspace->qg.data());
    float* q = static_cast<float*>(workspace->q.data());
    float* attn = static_cast<float*>(workspace->attn.data());
    float* k_cache = static_cast<float*>(state->k.data());
    float* v_cache = static_cast<float*>(state->v.data());
    const float* cos_table = static_cast<const float*>(workspace->cos_table.data());
    const float* sin_table = static_cast<const float*>(workspace->sin_table.data());

    kc::DeferSync defer;
    // q/k/v share `normed`; one fused norm+quantization feeds all three.
    const bool q4_shared =
        weights.wq.type() == instinct::kernel::kTypeQ4_0 ||
        weights.wk.type() == instinct::kernel::kTypeQ4_0 ||
        weights.wv.type() == instinct::kernel::kTypeQ4_0;
    kc::Q4Activation q4;
    const float* attn_norm = static_cast<const float*>(weights.attn_norm.data());
    kc::Status status = kc::rms_norm_q4(x, attn_norm, seq, dims.hidden,
                                       config.rms_epsilon, normed,
                                       q4_shared ? &q4 : nullptr);
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.wq.data(), weights.wq.type(), normed, seq,
                            2 * q_dim, dims.hidden, qg,
                            q4_shared ? &q4 : nullptr);
    }
    float* k_new = k_cache + static_cast<std::size_t>(past) * kv_dim;
    float* v_new = v_cache + static_cast<std::size_t>(past) * kv_dim;
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.wk.data(), weights.wk.type(), normed, seq,
                            kv_dim, dims.hidden, k_new, q4_shared ? &q4 : nullptr);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.wv.data(), weights.wv.type(), normed, seq,
                            kv_dim, dims.hidden, v_new, q4_shared ? &q4 : nullptr);
    }
    if (status == kc::Status::Ok) {
        status = kc::rms_norm_strided(
            qg, static_cast<const float*>(weights.q_norm.data()), seq * dims.heads,
            dims.head_dim, 2 * dims.head_dim, dims.head_dim, config.rms_epsilon, q);
    }
    if (status == kc::Status::Ok) {
        status = kc::rms_norm(k_new, static_cast<const float*>(weights.k_norm.data()),
                              seq * dims.kv_heads, dims.head_dim, config.rms_epsilon,
                              k_new);
    }
    if (status == kc::Status::Ok) {
        status = kc::rope(q, seq, dims.heads, dims.head_dim, rot, cos_table, sin_table);
    }
    if (status == kc::Status::Ok) {
        status = kc::rope(k_new, seq, dims.kv_heads, dims.head_dim, rot, cos_table,
                          sin_table);
    }
    if (status == kc::Status::Ok) {
        status = split_decode
                     ? kc::attention_split(
                           q, k_cache, v_cache, total, dims.heads, dims.kv_heads,
                           dims.head_dim, splits,
                           static_cast<float*>(workspace->split_partials.data()), attn)
                     : kc::attention(q, k_cache, v_cache, seq, total, dims.heads,
                                     dims.kv_heads, dims.head_dim, attn);
    }
    if (status == kc::Status::Ok) {
        status = kc::sigmoid_mul_strided(attn, qg + dims.head_dim, seq * dims.heads,
                                         dims.head_dim, 2 * dims.head_dim, attn);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear_residual(weights.wo.data(), weights.wo.type(), attn, seq,
                                     dims.hidden, q_dim, x, out);
    }
    return defer.finish(status);
}
}  // namespace instinct::models::qwen38::cuda
