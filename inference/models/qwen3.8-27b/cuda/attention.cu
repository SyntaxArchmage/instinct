#include "qwen3.8-27b/cuda/attention.h"

#include "qwen3.8-27b/error.h"
#include "qwen3.8-27b/full_attention.h"

#include "kernel/cuda/attention.h"
#include "kernel/cuda/batch_limits.h"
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

// One decode-depth policy for both cores: batch and serial must pick the same
// attention partition at the same depth to stay bitwise.
bool uses_split_decode(int total) { return total >= kDecodeSplitMinKeys; }

// Build and upload the [count, rot/2] rope tables for `positions`, reusing the
// previous upload when the same positions were the last ones.
kc::Status ensure_rope_tables(DeviceAttentionWorkspace* workspace,
                              const int* positions, int count, int rot,
                              float freq_base) {
    if (rot <= 0) return kc::Status::Ok;
    const int half_rot = rot / 2;
    const bool cached =
        workspace->rope_positions.size() == static_cast<std::size_t>(count) &&
        std::equal(workspace->rope_positions.begin(),
                   workspace->rope_positions.end(), positions) &&
        workspace->rope_rot == rot && workspace->rope_freq_base == freq_base;
    if (cached) return kc::Status::Ok;
    std::vector<float> inv_freq(static_cast<std::size_t>(half_rot));
    instinct::kernel::rope_inv_freq(rot, freq_base, inv_freq.data());
    for (int row = 0; row < count; ++row) {
        instinct::kernel::rope_tables(
            inv_freq.data(), rot, positions[row],
            workspace->cos_host.data() +
                static_cast<std::size_t>(row) * half_rot,
            workspace->sin_host.data() +
                static_cast<std::size_t>(row) * half_rot);
    }
    const std::size_t table_bytes =
        static_cast<std::size_t>(count) * half_rot * sizeof(float);
    // The staging vectors are workspace members. Each rebuild happens on the
    // first attention layer of a DeferSync chain, whose finish drains the
    // stream, so a later rebuild cannot overwrite staging still being read by
    // an enqueued copy.
    if (!workspace->cos_table.upload(workspace->cos_host.data(), table_bytes,
                                     /*async=*/true) ||
        !workspace->sin_table.upload(workspace->sin_host.data(), table_bytes,
                                     /*async=*/true)) {
        return kc::Status::Error;
    }
    workspace->rope_positions.assign(positions, positions + count);
    workspace->rope_rot = rot;
    workspace->rope_freq_base = freq_base;
    return kc::Status::Ok;
}

// q/k RMS norm and RoPE for `rows` tokens: qg is [rows, heads, 2*head_dim], k
// rows are [rows, kv_heads, head_dim] and are normalized in place, and q_out
// receives [rows, heads, head_dim].
kc::Status attention_qk_rope(const DeviceAttentionWeights& weights,
                             const float* qg, float* k, float* q_out, int rows,
                             int heads, int kv_heads, int head_dim, int rot,
                             float eps, const float* cos_table,
                             const float* sin_table) {
    kc::Status status = kc::rms_norm_strided(
        qg, static_cast<const float*>(weights.q_norm.data()), rows * heads,
        head_dim, 2 * head_dim, head_dim, eps, q_out);
    if (status == kc::Status::Ok) {
        status = kc::rms_norm(k, static_cast<const float*>(weights.k_norm.data()),
                              rows * kv_heads, head_dim, eps, k);
    }
    if (status == kc::Status::Ok) {
        status = kc::rope(q_out, rows, heads, head_dim, rot, cos_table, sin_table);
    }
    if (status == kc::Status::Ok) {
        status = kc::rope(k, rows, kv_heads, head_dim, rot, cos_table, sin_table);
    }
    return status;
}
}  // namespace

std::optional<DeviceAttentionWeights> upload_attention_weights(
    const Config& config, const FullAttentionWeights& weights, std::string* error) {
    const auto shape = attention_geometry(config, error);
    if (!shape) return std::nullopt;
    const AttentionGeometry& dims = *shape;
    const int q_dim = dims.q_dim;
    const int kv_dim = dims.kv_dim;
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
        static_cast<std::size_t>(dims.key_length) * sizeof(float);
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
        cos_host.resize(static_cast<std::size_t>(seq) * half_rot);
        sin_host.resize(cos_host.size());
    }
    return true;
}

kc::Status attention_project(const Config& config,
                             const DeviceAttentionWeights& weights, const float* x,
                             int seq, DeviceAttentionWorkspace* workspace, float* k,
                             float* v) {
    if (x == nullptr || workspace == nullptr || k == nullptr || v == nullptr ||
        seq <= 0) {
        return kc::Status::Error;
    }
    const auto shape = attention_geometry(config);
    const int rot = static_cast<int>(config.rope_dimension_count);
    if (!shape || rot < 0 || rot > shape->key_length || rot % 2 != 0) {
        return kc::Status::Error;
    }
    const AttentionGeometry& dims = *shape;
    const int half_rot = rot / 2;
    if (!workspace->reserve(seq, dims.hidden, dims.q_dim, half_rot)) {
        return kc::Status::Error;
    }
    float* normed = static_cast<float*>(workspace->normed.data());
    float* qg = static_cast<float*>(workspace->qg.data());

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
                            2 * dims.q_dim, dims.hidden, qg,
                            q4_shared ? &q4 : nullptr);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.wk.data(), weights.wk.type(), normed, seq,
                            dims.kv_dim, dims.hidden, k,
                            q4_shared ? &q4 : nullptr);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.wv.data(), weights.wv.type(), normed, seq,
                            dims.kv_dim, dims.hidden, v,
                            q4_shared ? &q4 : nullptr);
    }
    return defer.finish(status);
}

kc::Status attention_core(const Config& config,
                          const DeviceAttentionWeights& weights, const float* qg,
                          int seq, int past, int position,
                          DeviceAttentionState* state,
                          DeviceAttentionWorkspace* workspace, float* attn) {
    if (qg == nullptr || attn == nullptr || state == nullptr ||
        workspace == nullptr || seq <= 0 || past < 0) {
        return kc::Status::Error;
    }
    const auto shape = attention_geometry(config);
    const int rot = static_cast<int>(config.rope_dimension_count);
    if (!shape || rot < 0 || rot > shape->key_length || rot % 2 != 0) {
        return kc::Status::Error;
    }
    const AttentionGeometry& dims = *shape;
    const int half_rot = rot / 2;
    const int total = past + seq;
    const int rope_base = position >= 0 ? position : past;
    if (!workspace->reserve(seq, dims.hidden, dims.q_dim, half_rot) ||
        !state->reserve(total, dims.kv_dim, past)) {
        return kc::Status::Error;
    }
    // Decode at depth is latency-bound on the serial KV loop; split it across
    // warps and combine the online-softmax partials.
    const bool split_decode = seq == 1 && uses_split_decode(total);
    const int splits = split_decode ? decode_splits(total) : 1;
    if (split_decode) {
        const std::size_t partial_bytes =
            kc::attention_split_scratch(dims.heads, splits, dims.key_length) *
            sizeof(float);
        if (!workspace->split_partials.reserve(partial_bytes)) {
            return kc::Status::Error;
        }
    }

    std::vector<int> positions(static_cast<std::size_t>(seq));
    for (int t = 0; t < seq; ++t) {
        positions[static_cast<std::size_t>(t)] = rope_base + t;
    }
    kc::Status status = ensure_rope_tables(workspace, positions.data(), seq, rot,
                                           config.rope_freq_base);
    if (status != kc::Status::Ok) return status;

    float* q = static_cast<float*>(workspace->q.data());
    float* k_cache = static_cast<float*>(state->k.data());
    float* v_cache = static_cast<float*>(state->v.data());
    const float* cos_table = static_cast<const float*>(workspace->cos_table.data());
    const float* sin_table = static_cast<const float*>(workspace->sin_table.data());
    float* k_new = k_cache + static_cast<std::size_t>(past) * dims.kv_dim;

    kc::DeferSync defer;
    status = attention_qk_rope(weights, qg, k_new, q, seq, dims.heads,
                               dims.kv_heads, dims.key_length, rot,
                               config.rms_epsilon, cos_table, sin_table);
    if (status == kc::Status::Ok) {
        status = split_decode
                     ? kc::attention_split(
                           q, k_cache, v_cache, total, dims.heads, dims.kv_heads,
                           dims.key_length, splits,
                           static_cast<float*>(workspace->split_partials.data()),
                           attn)
                     : kc::attention(q, k_cache, v_cache, seq, total, dims.heads,
                                     dims.kv_heads, dims.key_length, attn);
    }
    if (status == kc::Status::Ok) {
        status = kc::sigmoid_mul_strided(attn, qg + dims.key_length,
                                         seq * dims.heads, dims.key_length,
                                         2 * dims.key_length, attn);
    }
    return defer.finish(status);
}

kc::Status attention_core_batch(const Config& config,
                                const DeviceAttentionWeights& weights,
                                const float* qg, float* k, const float* v,
                                DeviceAttentionState* const* states,
                                const int* positions, int batch,
                                DeviceAttentionWorkspace* workspace) {
    if (qg == nullptr || k == nullptr || v == nullptr || states == nullptr ||
        positions == nullptr || workspace == nullptr || batch <= 0 ||
        batch > kc::kBatchKernelMax) {
        return kc::Status::Error;
    }
    const auto shape = attention_geometry(config);
    const int rot = static_cast<int>(config.rope_dimension_count);
    if (!shape || rot < 0 || rot > shape->key_length || rot % 2 != 0) {
        return kc::Status::Error;
    }
    const AttentionGeometry& dims = *shape;
    const int half_rot = rot / 2;
    int split_sequences = 0;
    int max_splits = 0;
    for (int index = 0; index < batch; ++index) {
        if (states[index] == nullptr || positions[index] < 0) {
            return kc::Status::Error;
        }
        // Decode rows have q_len 1, so a sequence's total depth is past + 1.
        const int total = positions[index] + 1;
        if (uses_split_decode(total)) {
            ++split_sequences;
            max_splits = std::max(max_splits, decode_splits(total));
        }
    }
    if (!workspace->reserve(batch, dims.hidden, dims.q_dim, half_rot)) {
        return kc::Status::Error;
    }
    std::size_t split_stride = 0;
    if (split_sequences > 0) {
        split_stride =
            kc::attention_split_scratch(dims.heads, max_splits, dims.key_length);
        if (!workspace->split_partials.reserve(split_stride * split_sequences *
                                               sizeof(float))) {
            return kc::Status::Error;
        }
    }
    kc::Status status = ensure_rope_tables(workspace, positions, batch, rot,
                                           config.rope_freq_base);
    if (status != kc::Status::Ok) return status;

    float* q = static_cast<float*>(workspace->q.data());
    float* attn = static_cast<float*>(workspace->attn.data());
    const float* cos_table = static_cast<const float*>(workspace->cos_table.data());
    const float* sin_table = static_cast<const float*>(workspace->sin_table.data());

    kc::DeferSync defer;
    status = attention_qk_rope(weights, qg, k, q, batch, dims.heads, dims.kv_heads,
                               dims.key_length, rot, config.rms_epsilon,
                               cos_table, sin_table);
    if (status != kc::Status::Ok) return defer.finish(status);

    float* partials = static_cast<float*>(workspace->split_partials.data());
    float* k_caches[kc::kBatchKernelMax];
    float* v_caches[kc::kBatchKernelMax];
    for (int index = 0; index < batch; ++index) {
        DeviceAttentionState* state = states[index];
        if (!state->reserve(positions[index] + 1, dims.kv_dim, positions[index])) {
            return defer.finish(kc::Status::Error);
        }
        k_caches[index] = static_cast<float*>(state->k.data());
        v_caches[index] = static_cast<float*>(state->v.data());
    }
    status = kc::attention_kv_append(k, v, k_caches, v_caches, positions, batch,
                                     dims.kv_dim);
    if (status != kc::Status::Ok) return defer.finish(status);
    const float* q_ptrs[kc::kBatchKernelMax];
    const float* k_ptrs[kc::kBatchKernelMax];
    const float* v_ptrs[kc::kBatchKernelMax];
    float* out_ptrs[kc::kBatchKernelMax];
    int kv_len[kc::kBatchKernelMax];
    const float* split_q[kc::kBatchKernelMax];
    const float* split_k[kc::kBatchKernelMax];
    const float* split_v[kc::kBatchKernelMax];
    float* split_partials[kc::kBatchKernelMax];
    float* split_out[kc::kBatchKernelMax];
    int split_lens[kc::kBatchKernelMax];
    int split_counts[kc::kBatchKernelMax];
    int grouped = 0;
    int deep = 0;
    for (int index = 0; index < batch; ++index) {
        const int past = positions[index];
        float* k_cache = k_caches[index];
        float* v_cache = v_caches[index];
        // Each sequence uses the attention partition its serial core would:
        // shallow rows in one group launch, deep rows in one group
        // split/combine launch.
        const std::size_t offset = static_cast<std::size_t>(index) * dims.q_dim;
        const int total = past + 1;
        if (uses_split_decode(total)) {
            split_q[deep] = q + offset;
            split_k[deep] = k_cache;
            split_v[deep] = v_cache;
            split_partials[deep] =
                partials + static_cast<std::size_t>(deep) * split_stride;
            split_out[deep] = attn + offset;
            split_lens[deep] = total;
            split_counts[deep] = decode_splits(total);
            ++deep;
        } else {
            q_ptrs[grouped] = q + offset;
            k_ptrs[grouped] = k_cache;
            v_ptrs[grouped] = v_cache;
            out_ptrs[grouped] = attn + offset;
            kv_len[grouped] = total;
            ++grouped;
        }
    }
    if (grouped > 0) {
        status = kc::attention_batch(q_ptrs, k_ptrs, v_ptrs, kv_len, out_ptrs,
                                     grouped, dims.heads, dims.kv_heads,
                                     dims.key_length);
    }
    if (status == kc::Status::Ok && deep > 0) {
        status = kc::attention_split_batch(
            split_q, split_k, split_v, split_lens, split_counts, split_partials,
            split_out, deep, dims.heads, dims.kv_heads, dims.key_length);
    }
    if (status == kc::Status::Ok) {
        status = kc::sigmoid_mul_strided(attn, qg + dims.key_length,
                                         batch * dims.heads, dims.key_length,
                                         2 * dims.key_length, attn);
    }
    return defer.finish(status);
}

kc::Status attention_out(const Config& config,
                         const DeviceAttentionWeights& weights, const float* attn,
                         int seq, const float* x, float* out) {
    if (attn == nullptr || x == nullptr || out == nullptr || seq <= 0) {
        return kc::Status::Error;
    }
    const auto shape = attention_geometry(config);
    if (!shape) return kc::Status::Error;
    const AttentionGeometry& dims = *shape;
    kc::DeferSync defer;
    const kc::Status status = kc::linear_residual(
        weights.wo.data(), weights.wo.type(), attn, seq, dims.hidden, dims.q_dim,
        x, out);
    return defer.finish(status);
}

kc::Status full_attention_block(const Config& config,
                                const DeviceAttentionWeights& weights, const float* x,
                                int seq, int past, DeviceAttentionState* state,
                                DeviceAttentionWorkspace* workspace, float* out,
                                int position) {
    if (x == nullptr || out == nullptr || state == nullptr ||
        workspace == nullptr || seq <= 0 || past < 0) {
        return kc::Status::Error;
    }
    const auto shape = attention_geometry(config);
    if (!shape) return kc::Status::Error;
    const AttentionGeometry& dims = *shape;
    const int total = past + seq;
    if (!state->reserve(total, dims.kv_dim, past)) {
        return kc::Status::Error;
    }
    float* k_cache = static_cast<float*>(state->k.data());
    float* v_cache = static_cast<float*>(state->v.data());
    float* k_new = k_cache + static_cast<std::size_t>(past) * dims.kv_dim;
    float* v_new = v_cache + static_cast<std::size_t>(past) * dims.kv_dim;
    kc::Status status = attention_project(config, weights, x, seq, workspace,
                                          k_new, v_new);
    if (status != kc::Status::Ok) return status;
    status = attention_core(
        config, weights, static_cast<const float*>(workspace->qg.data()), seq,
        past, position, state, workspace,
        static_cast<float*>(workspace->attn.data()));
    if (status != kc::Status::Ok) return status;
    return attention_out(config, weights,
                         static_cast<const float*>(workspace->attn.data()), seq,
                         x, out);
}
}  // namespace instinct::models::qwen38::cuda
