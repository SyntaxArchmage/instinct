#include "qwen3.8-27b/cuda/attention.h"

#include "qwen3.8-27b/error.h"
#include "qwen3.8-27b/full_attention.h"

#include "kernel/cuda/attention.h"
#include "kernel/cuda/batch_limits.h"
#include "kernel/cuda/elementwise.h"
#include "kernel/cuda/linear.h"
#include "kernel/cuda/fa3_attention.h"
#include "kernel/cuda/paged_attention.h"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/rope.h"
#include "kernel/cuda/launch.cuh"
#include "kernel/ops.h"
#include "kernel/quant.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;
using detail::reject;

namespace {
// Decode at depth splits the KV range across warps. The ladder is H800-measured
// (27B group harness; numbers and thresholds live in 08 §10). Shallow decode
// depths 33..63 also take the four-split rung: the public-API probe on the 27B
// head geometry measured split4 16-40% faster than the unsplit one-warp chain
// for batch 2/4/8 at keys 33..63.
constexpr int kDecodeSplitMinKeys = 32;
// The deployed prefill chunk width: the plan rows' exact seq, where the
// pre-norm and the gate fill their f16 activation tiles.
constexpr int kPrefillTile = 128;
// The ladder itself (and its widest rung, which the split scratch is reserved
// for once so a decode step crossing a rung boundary never resizes it
// mid-flight) lives in the header, so the readout, the serial core and the group
// core cannot drift.

// One decode-depth policy for both cores: batch and serial must pick the same
// attention partition at the same depth to stay bitwise.
bool uses_split_decode(int total) { return total >= kDecodeSplitMinKeys; }

// Widest-rung scratch for `sequences` deep sequences; reserving the maximum once
// keeps the grow-only buffer from resizing when the ladder climbs mid-session.
std::size_t split_scratch_bytes(const AttentionGeometry& dims, int sequences) {
    return kc::attention_split_scratch(dims.heads, kMaxDecodeSplits,
                                       dims.key_length) *
           static_cast<std::size_t>(sequences) * sizeof(float);
}

float* paged_decode_partials(DeviceAttentionWorkspace& workspace,
                             const AttentionGeometry& dims, int sequences) {
    if (sequences == 1 && workspace.can_reuse_prefill_for_decode(dims)) {
        return static_cast<float*>(workspace.prefill_partials.data());
    }
    const std::size_t bytes = split_scratch_bytes(dims, sequences);
    if (!workspace.split_partials.reserve(bytes)) return nullptr;
    return static_cast<float*>(workspace.split_partials.data());
}

// q/k RMS norm for `rows` tokens: qg is [rows, heads, 2*head_dim], k rows are
// [rows, kv_heads, head_dim] and are normalized in place, and q_out receives
// [rows, heads, head_dim].
kc::Status attention_qk_norm(const DeviceAttentionWeights& weights,
                             const float* qg, float* k, float* q_out, int rows,
                             int heads, int kv_heads, int head_dim, float eps) {
    kc::Status status = kc::rms_norm_strided(
        qg, static_cast<const float*>(weights.q_norm.data()), rows * heads,
        head_dim, 2 * head_dim, head_dim, eps, q_out);
    if (status == kc::Status::Ok) {
        status = kc::rms_norm(k, static_cast<const float*>(weights.k_norm.data()),
                              rows * kv_heads, head_dim, eps, k);
    }
    return status;
}

// Geometry + RoPE support validation for the paged block path (mirrors the
// contiguous core preconditions).
bool attention_geometry_ok(const Config& config, const DeviceRopeTables& rope,
                           AttentionGeometry* dims, int* rot) {
    const auto shape = attention_geometry(config);
    if (!shape) return false;
    const int rope_dim = static_cast<int>(config.rope_dimension_count);
    if (rope_dim < 0 || rope_dim > shape->key_length || rope_dim % 2 != 0 ||
        !rope.covers(rope_dim)) {
        return false;
    }
    *dims = *shape;
    *rot = rope_dim;
    return true;
}

// Serial q/k RMSNorm + RoPE dispatch for the paged block path (mirrors
// attention_core's fused/fallback sequence).
kc::Status attention_qk_norm_rope_serial(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* qg, float* k, float* q,
    const AttentionGeometry& dims, int rot, int rope_base, int seq) {
    const float* cos_table = static_cast<const float*>(rope.cos.data());
    const float* sin_table = static_cast<const float*>(rope.sin.data());
    if (kc::attention_qk_norm_rope_supported(dims.key_length)) {
        return kc::attention_qk_norm_rope(
            qg, k, q, static_cast<const float*>(weights.q_norm.data()),
            static_cast<const float*>(weights.k_norm.data()), dims.heads,
            dims.kv_heads, dims.key_length, rot, cos_table, sin_table,
            rope_base, config.rms_epsilon, seq);
    }
    kc::Status status = attention_qk_norm(weights, qg, k, q, seq, dims.heads,
                                          dims.kv_heads, dims.key_length,
                                          config.rms_epsilon);
    if (status == kc::Status::Ok) {
        status = kc::rope_positioned(q, seq, dims.heads, dims.key_length, rot,
                                     cos_table, sin_table, rope_base);
    }
    if (status == kc::Status::Ok) {
        status = kc::rope_positioned(k, seq, dims.kv_heads, dims.key_length,
                                     rot, cos_table, sin_table, rope_base);
    }
    return status;
}

// Sigmoid gate epilogue with the q8 decode / f16 prefill activation handoff
// into attention_out; mirrors attention_core's tail. `folded` means the split
// combine already applied the gate and filled the q8 workspace (decode, handle
// `folded_generation`) or the f16 tile (prefill), so only the handle is
// stamped.
kc::Status attention_gate_epilogue(DeviceAttentionWorkspace* workspace,
                                   float* attn, const float* qg,
                                   const AttentionGeometry& dims, int seq,
                                   kc::Q4Activation* attn_activation,
                                   kc::F16Activation* attn_tile, bool folded,
                                   std::uint64_t folded_generation) {
    const int rows = seq * dims.heads;
    const int gate_stride = 2 * dims.key_length;
    if (attn_activation != nullptr && seq == 1 &&
        kc::sigmoid_mul_strided_q8_supported(rows, dims.key_length,
                                             gate_stride)) {
        std::uint64_t generation = folded_generation;
        const kc::Status status =
            folded ? kc::Status::Ok
                   : kc::sigmoid_mul_strided_q8(
                         attn, qg + dims.key_length, rows, dims.key_length,
                         gate_stride, attn, &generation);
        if (status == kc::Status::Ok) {
            attn_activation->seq = seq;
            attn_activation->in_dim = dims.q_dim;
            attn_activation->generation = generation;
        }
        return status;
    }
    if (attn_tile != nullptr && seq == kPrefillTile &&
        kc::sigmoid_mul_strided_f16_supported(rows, dims.key_length,
                                              gate_stride)) {
        void* tile_data = workspace->tile.data();
        const kc::Status status =
            folded ? kc::Status::Ok
                   : kc::sigmoid_mul_strided_f16(
                         attn, qg + dims.key_length, rows, dims.key_length,
                         gate_stride, attn, tile_data);
        if (status == kc::Status::Ok) {
            attn_tile->seq = seq;
            attn_tile->in_dim = dims.q_dim;
            attn_tile->data = tile_data;
        }
        return status;
    }
    // A folded gate always lands in one of the handle branches above; gating
    // again here would apply it twice.
    if (folded) return kc::Status::Error;
    return kc::sigmoid_mul_strided(attn, qg + dims.key_length, rows,
                                   dims.key_length, gate_stride, attn);
}

// Batched q/k RMSNorm + row-positioned RoPE dispatch for the paged batch core
// (mirrors attention_core_batch's fused/fallback sequence).
kc::Status attention_qk_norm_rope_rows_serial(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* qg, float* k, float* q,
    const AttentionGeometry& dims, int rot,
    const kc::RopeBatchPositions& positions, int batch) {
    const float* cos_table = static_cast<const float*>(rope.cos.data());
    const float* sin_table = static_cast<const float*>(rope.sin.data());
    if (kc::attention_qk_norm_rope_supported(dims.key_length)) {
        return kc::attention_qk_norm_rope_rows(
            qg, k, q, static_cast<const float*>(weights.q_norm.data()),
            static_cast<const float*>(weights.k_norm.data()), dims.heads,
            dims.kv_heads, dims.key_length, rot, cos_table, sin_table,
            positions, config.rms_epsilon, batch);
    }
    kc::Status status = attention_qk_norm(weights, qg, k, q, batch, dims.heads,
                                          dims.kv_heads, dims.key_length,
                                          config.rms_epsilon);
    if (status == kc::Status::Ok) {
        status = kc::rope_positioned_rows(q, batch, dims.heads,
                                          dims.key_length, rot, cos_table,
                                          sin_table, positions);
    }
    if (status == kc::Status::Ok) {
        status = kc::rope_positioned_rows(k, batch, dims.kv_heads,
                                          dims.key_length, rot, cos_table,
                                          sin_table, positions);
    }
    return status;
}

bool paged_attention_geometry_ok(const Config& config,
                                 const DeviceRopeTables& rope,
                                 DevicePagedKvPool* pool, std::uint32_t layer,
                                 AttentionGeometry* dims, int* rot) {
    if (pool == nullptr || !pool->has_layer(layer) || pool->block_tokens <= 0 ||
        !attention_geometry_ok(config, rope, dims, rot)) {
        return false;
    }
    return pool->kv_dim == dims->kv_dim;
}
}  // namespace

bool upload_rope_tables(const Config& config, DeviceRopeTables* tables,
                        std::string* error) {
    const int rot = static_cast<int>(config.rope_dimension_count);
    const int context = static_cast<int>(config.context_length);
    if (tables == nullptr) return fail(error, "invalid rope table target");
    if (rot < 0 || rot % 2 != 0) return fail(error, "invalid rope dimension");
    if (context <= 0) return fail(error, "invalid context length");
    tables->rot = rot;
    if (rot == 0) return true;
    const int half_rot = rot / 2;
    std::vector<float> inv_freq(static_cast<std::size_t>(half_rot));
    std::vector<float> cos_table(static_cast<std::size_t>(context) * half_rot);
    std::vector<float> sin_table(cos_table.size());
    instinct::kernel::rope_inv_freq(rot, config.rope_freq_base, inv_freq.data());
    for (int position = 0; position < context; ++position) {
        instinct::kernel::rope_tables(
            inv_freq.data(), rot, position,
            cos_table.data() + static_cast<std::size_t>(position) * half_rot,
            sin_table.data() + static_cast<std::size_t>(position) * half_rot);
    }
    const std::size_t table_bytes = cos_table.size() * sizeof(float);
    if (!tables->cos.allocate(table_bytes) ||
        !tables->cos.upload(cos_table.data(), table_bytes) ||
        !tables->sin.allocate(table_bytes) ||
        !tables->sin.upload(sin_table.data(), table_bytes)) {
        return fail(error, "cannot upload rope tables");
    }
    return true;
}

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

bool DeviceAttentionState::grow_exact(int tokens) {
    if (kv_dim == 0 || tokens <= capacity) return true;
    const std::size_t bytes =
        static_cast<std::size_t>(tokens) * kv_dim * sizeof(float);
    if (!k.reserve(bytes) || !v.reserve(bytes)) return false;
    capacity = tokens;
    return true;
}

bool DeviceAttentionState::reserve(int total, int kv_dim, int past) {
    if (total <= 0 || kv_dim <= 0 || past < 0 || past > total) return false;
    if (this->kv_dim == kv_dim && capacity >= total) return true;
    int next_capacity =
        this->kv_dim == kv_dim ? std::max(total, capacity * 2) : total;
    // Fold the decode margin into the growth that reaches the headroom
    // threshold, so the final prompt chunk allocates prompt capacity plus
    // margin and grow_exact becomes a no-op (no post-prompt KV recopy).
    // Sub-threshold growth keeps its exact capacities and VRAM.
    if (next_capacity >= kHeadroomMinPrompt) {
        next_capacity += kDecodeKvMargin;
    }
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

bool DeviceAttentionWorkspace::can_reuse_prefill_for_decode(
    const AttentionGeometry& dims) const {
    return prefill_partials.size() >= split_scratch_bytes(dims, 1);
}

bool DeviceAttentionWorkspace::reserve(int seq, int hidden, int q_dim) {
    if (seq <= 0 || hidden <= 0 || q_dim <= 0) return false;
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(seq) * hidden * sizeof(float);
    const std::size_t q_bytes = static_cast<std::size_t>(seq) * q_dim * sizeof(float);
    // The pre-norm fills [seq, hidden] and the prefill gate refills [seq,
    // q_dim]; the wider of the two serves both.
    const std::size_t tile_dim = hidden > q_dim ? hidden : q_dim;
    const std::size_t tile_bytes =
        static_cast<std::size_t>(seq) * tile_dim * sizeof(std::uint16_t);
    return normed.reserve(hidden_bytes) && qg.reserve(2 * q_bytes) &&
           q.reserve(q_bytes) && attn.reserve(q_bytes) &&
           tile.reserve(tile_bytes);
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
    if (!shape) return kc::Status::Error;
    const AttentionGeometry& dims = *shape;
    if (!workspace->reserve(seq, dims.hidden, dims.q_dim)) {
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
    // At the plan's prefill tile the routed wq row and wk/wv pair read their
    // activation as an f16 tile, so the pre-norm fills that tile and skips the
    // q8 workspace (those projections were its only consumers); both then skip
    // their own staging passes. Any other width or type keeps the q8 fill and
    // staging byte for byte.
    const bool producer_tile =
        seq == kPrefillTile &&
        weights.wq.type() == instinct::kernel::kTypeQ4_0 &&
        weights.wk.type() == instinct::kernel::kTypeQ4_0 &&
        weights.wv.type() == instinct::kernel::kTypeQ4_0;
    const bool q8_fill = q4_shared && !producer_tile;
    kc::Q4Activation q4;
    // The pre-norm writes its tile into the caller-owned buffer; the producer
    // stamps the handle's shape.
    kc::F16Activation pre_norm_tile;
    pre_norm_tile.data = producer_tile ? workspace->tile.data() : nullptr;
    const float* attn_norm = static_cast<const float*>(weights.attn_norm.data());
    kc::Status status = kc::rms_norm_q4(
        x, attn_norm, seq, dims.hidden, config.rms_epsilon, normed,
        q8_fill ? &q4 : nullptr, producer_tile ? &pre_norm_tile : nullptr);
    if (status == kc::Status::Ok) {
        // wq, wk and wv share `normed`; the entry fuses the three Q4_0 rows
        // into one decode-width launch and stays their exact drop-in for every
        // other width, type and handle state.
        status = kc::linear_q4_triple(
            weights.wq.data(), weights.wk.data(), weights.wv.data(),
            weights.wq.type(), weights.wk.type(), weights.wv.type(), normed, seq,
            2 * dims.q_dim, dims.kv_dim, dims.kv_dim, dims.hidden, qg, k, v,
            q8_fill ? &q4 : nullptr,
            producer_tile ? &pre_norm_tile : nullptr);
    }
    return defer.finish(status);
}

kc::Status attention_core(const Config& config,
                          const DeviceAttentionWeights& weights,
                          const DeviceRopeTables& rope, const float* qg,
                          int seq, int past, int position,
                          DeviceAttentionState* state,
                          DeviceAttentionWorkspace* workspace, float* attn,
                          kc::Q4Activation* attn_activation,
                          kc::F16Activation* attn_tile) {
    if (attn_activation != nullptr) *attn_activation = {};
    if (attn_tile != nullptr) *attn_tile = {};
    if (qg == nullptr || attn == nullptr || state == nullptr ||
        workspace == nullptr || seq <= 0 || past < 0) {
        return kc::Status::Error;
    }
    const auto shape = attention_geometry(config);
    const int rot = static_cast<int>(config.rope_dimension_count);
    if (!shape || rot < 0 || rot > shape->key_length || rot % 2 != 0) {
        return kc::Status::Error;
    }
    if (!rope.covers(rot)) return kc::Status::Error;
    const AttentionGeometry& dims = *shape;
    const int total = past + seq;
    const int rope_base = position >= 0 ? position : past;
    // The prefill key-split rung's partials are reserved before the KV cache
    // grows, and the buffer is grow-only, so only the first chunk that lands
    // inside the key bucket can allocate; shapes outside it pass no scratch and
    // keep the unsplit kernel.
    float* prefill_partials = nullptr;
    const int prefill_splits = kc::attention_prefill_splits(seq, total, dims.heads);
    if (prefill_splits > 0) {
        const std::size_t bytes =
            kc::attention_prefill_split_scratch(seq, dims.heads, prefill_splits,
                                                dims.key_length) *
            sizeof(float);
        if (!workspace->prefill_partials.reserve(bytes)) {
            return kc::Status::Error;
        }
        prefill_partials = static_cast<float*>(workspace->prefill_partials.data());
    }
    if (!workspace->reserve(seq, dims.hidden, dims.q_dim) ||
        !state->reserve(total, dims.kv_dim, past)) {
        return kc::Status::Error;
    }
    // Decode at depth is latency-bound on the serial KV loop; split it across
    // warps and combine the online-softmax partials.
    const bool split_decode = seq == 1 && uses_split_decode(total);
    const int splits = split_decode ? decode_splits(total) : 1;
    if (split_decode) {
        if (!workspace->split_partials.reserve(split_scratch_bytes(dims, 1))) {
            return kc::Status::Error;
        }
    }

    float* q = static_cast<float*>(workspace->q.data());
    float* k_cache = static_cast<float*>(state->k.data());
    float* v_cache = static_cast<float*>(state->v.data());
    const float* cos_table = static_cast<const float*>(rope.cos.data());
    const float* sin_table = static_cast<const float*>(rope.sin.data());
    float* k_new = k_cache + static_cast<std::size_t>(past) * dims.kv_dim;
    const int rows = seq * dims.heads;
    const int gate_stride = 2 * dims.key_length;
    const bool fused_prefill_gate =
        attn_tile != nullptr && seq == kPrefillTile && prefill_splits > 0 &&
        prefill_partials != nullptr &&
        kc::sigmoid_mul_strided_f16_supported(rows, dims.key_length, gate_stride);
    const bool fused_decode_q8 =
        split_decode && attn_activation != nullptr &&
        kc::sigmoid_mul_strided_q8_supported(rows, dims.key_length, gate_stride);
    void* tile_data = attn_tile != nullptr ? workspace->tile.data() : nullptr;
    std::uint64_t decode_q8_generation = 0;

    kc::DeferSync defer;
    kc::Status status;
    if (kc::attention_qk_norm_rope_supported(dims.key_length)) {
        // One launch replaces the q norm, k norm and both rope launches for the
        // decode and prefill widths; the fused entry is their bitwise drop-in.
        status = kc::attention_qk_norm_rope(
            qg, k_new, q, static_cast<const float*>(weights.q_norm.data()),
            static_cast<const float*>(weights.k_norm.data()), dims.heads,
            dims.kv_heads, dims.key_length, rot, cos_table, sin_table, rope_base,
            config.rms_epsilon, seq);
    } else {
        status = attention_qk_norm(weights, qg, k_new, q, seq, dims.heads,
                                   dims.kv_heads, dims.key_length,
                                   config.rms_epsilon);
        if (status == kc::Status::Ok) {
            status = kc::rope_positioned(q, seq, dims.heads, dims.key_length, rot,
                                         cos_table, sin_table, rope_base);
        }
        if (status == kc::Status::Ok) {
            status = kc::rope_positioned(k_new, seq, dims.kv_heads,
                                         dims.key_length, rot, cos_table,
                                         sin_table, rope_base);
        }
    }
    if (status == kc::Status::Ok) {
        status = split_decode
                     ? (fused_decode_q8
                            ? kc::attention_split_q8(
                                  q, k_cache, v_cache, total, dims.heads,
                                  dims.kv_heads, dims.key_length, splits,
                                  static_cast<float*>(
                                      workspace->split_partials.data()),
                                  attn, qg + dims.key_length, gate_stride,
                                  &decode_q8_generation)
                            : kc::attention_split(
                                  q, k_cache, v_cache, total, dims.heads,
                                  dims.kv_heads, dims.key_length, splits,
                                  static_cast<float*>(
                                      workspace->split_partials.data()),
                                  attn))
                     : kc::attention(
                           q, k_cache, v_cache, seq, total, dims.heads,
                           dims.kv_heads, dims.key_length, attn, prefill_partials,
                           fused_prefill_gate ? qg + dims.key_length : nullptr,
                           fused_prefill_gate ? gate_stride : 0,
                           fused_prefill_gate ? tile_data : nullptr);
    }
    if (status == kc::Status::Ok) {
        // Decode width: the gate also fills the q8 workspace for the attn row
        // it writes, so the Q4_0 wo projection below consumes it as a prepared
        // activation instead of quantizing the row again. Prefill width: the
        // gate fills the caller-owned f16 tile instead, so wo skips its
        // staging pass. Every other width (and a caller that does not ask for
        // either handle) keeps the plain gate. The q8 fill is values-only, so
        // a Q5_K row would fall back to its in-call quantization.
        if (fused_decode_q8) {
            // The split combine already applied the gate and filled the q8
            // workspace from its folded registers; stamp the handle and skip
            // the separate gate launch.
            attn_activation->seq = 1;
            attn_activation->in_dim = dims.q_dim;
            attn_activation->generation = decode_q8_generation;
        } else if (attn_activation != nullptr && seq == 1 &&
                   kc::sigmoid_mul_strided_q8_supported(
                       rows, dims.key_length, gate_stride)) {
            std::uint64_t generation = 0;
            status = kc::sigmoid_mul_strided_q8(
                attn, qg + dims.key_length, rows, dims.key_length, gate_stride,
                attn, &generation);
            if (status == kc::Status::Ok) {
                attn_activation->seq = 1;
                attn_activation->in_dim = dims.q_dim;
                attn_activation->generation = generation;
            }
        } else if (fused_prefill_gate) {
            // The split combine already applied the gate and filled the f16
            // tile from its folded registers, so the separate gate pass is
            // skipped and the handle names the same tile.
            attn_tile->seq = seq;
            attn_tile->in_dim = dims.q_dim;
            attn_tile->data = tile_data;
        } else if (attn_tile != nullptr && seq == kPrefillTile &&
                   kc::sigmoid_mul_strided_f16_supported(
                       rows, dims.key_length, gate_stride)) {
            // The tile covers [seq, q_dim] exactly like the wo staging pass
            // over the rows the gate writes.
            status = kc::sigmoid_mul_strided_f16(
                attn, qg + dims.key_length, rows, dims.key_length, gate_stride,
                attn, tile_data);
            if (status == kc::Status::Ok) {
                attn_tile->seq = seq;
                attn_tile->in_dim = dims.q_dim;
                attn_tile->data = tile_data;
            }
        } else {
            status = kc::sigmoid_mul_strided(attn, qg + dims.key_length, rows,
                                             dims.key_length, gate_stride, attn);
        }
    }
    return defer.finish(status);
}

kc::Status attention_core_batch(const Config& config,
                                const DeviceAttentionWeights& weights,
                                const DeviceRopeTables& rope, const float* qg,
                                float* k, const float* v,
                                DeviceAttentionState* const* states,
                                const int* positions, int batch,
                                DeviceAttentionWorkspace* workspace,
                                kc::Q4Activation* attn_activation) {
    if (attn_activation != nullptr) *attn_activation = {};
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
    if (!rope.covers(rot)) return kc::Status::Error;
    const AttentionGeometry& dims = *shape;
    int split_sequences = 0;
    for (int index = 0; index < batch; ++index) {
        if (states[index] == nullptr || positions[index] < 0) {
            return kc::Status::Error;
        }
        // Decode rows have q_len 1, so a sequence's total depth is past + 1.
        if (uses_split_decode(positions[index] + 1)) ++split_sequences;
    }
    if (!workspace->reserve(batch, dims.hidden, dims.q_dim)) {
        return kc::Status::Error;
    }
    std::size_t split_stride = 0;
    if (split_sequences > 0) {
        split_stride =
            kc::attention_split_scratch(dims.heads, kMaxDecodeSplits,
                                        dims.key_length);
        if (!workspace->split_partials.reserve(split_scratch_bytes(
                dims, split_sequences))) {
            return kc::Status::Error;
        }
    }
    kc::RopeBatchPositions rope_positions{};
    for (int index = 0; index < batch; ++index) {
        rope_positions.value[index] = positions[index];
    }

    float* q = static_cast<float*>(workspace->q.data());
    float* attn = static_cast<float*>(workspace->attn.data());
    const float* cos_table = static_cast<const float*>(rope.cos.data());
    const float* sin_table = static_cast<const float*>(rope.sin.data());

    runtime::cuda::DeferredFreeScope deferred_frees;
    kc::DeferSync defer;
    kc::Status status;
    if (kc::attention_qk_norm_rope_supported(dims.key_length)) {
        // One per-head launch replaces the q/k norm pair and both row-positioned
        // RoPE launches, indexing each batch row's absolute position from the
        // record; it is the four-launch sequence's bitwise drop-in.
        status = kc::attention_qk_norm_rope_rows(
            qg, k, q, static_cast<const float*>(weights.q_norm.data()),
            static_cast<const float*>(weights.k_norm.data()), dims.heads,
            dims.kv_heads, dims.key_length, rot, cos_table, sin_table,
            rope_positions, config.rms_epsilon, batch);
    } else {
        status = attention_qk_norm(weights, qg, k, q, batch, dims.heads,
                                   dims.kv_heads, dims.key_length,
                                   config.rms_epsilon);
        if (status == kc::Status::Ok) {
            status = kc::rope_positioned_rows(q, batch, dims.heads,
                                              dims.key_length, rot, cos_table,
                                              sin_table, rope_positions);
        }
        if (status == kc::Status::Ok) {
            status = kc::rope_positioned_rows(k, batch, dims.kv_heads,
                                              dims.key_length, rot, cos_table,
                                              sin_table, rope_positions);
        }
    }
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
    const float* split_gate[kc::kBatchKernelMax];
    int split_lens[kc::kBatchKernelMax];
    int split_counts[kc::kBatchKernelMax];
    int grouped = 0;
    int deep = 0;
    int max_splits = 0;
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
            split_gate[deep] = qg +
                               static_cast<std::size_t>(index) * (2 * dims.q_dim) +
                               dims.key_length;
            split_lens[deep] = total;
            split_counts[deep] = decode_splits(total);
            if (split_counts[deep] > max_splits) {
                max_splits = split_counts[deep];
            }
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
    const int gate_stride = 2 * dims.key_length;
    if (status == kc::Status::Ok && grouped > 0) {
        status = kc::attention_batch(q_ptrs, k_ptrs, v_ptrs, kv_len, out_ptrs,
                                     grouped, dims.heads, dims.kv_heads,
                                     dims.key_length);
    }
    bool fused_gate_q8 = false;
    if (status == kc::Status::Ok && grouped == 0 && deep > 0 &&
        max_splits <= 8 && attn_activation != nullptr &&
        kc::sigmoid_mul_strided_q8_supported(batch * dims.heads,
                                             dims.key_length, gate_stride)) {
        std::uint64_t generation = 0;
        status = kc::attention_split_q8_batch(
            split_q, split_k, split_v, split_lens, split_counts,
            split_partials, split_out, split_gate, gate_stride, deep,
            dims.heads, dims.kv_heads, dims.key_length, &generation);
        if (status == kc::Status::Ok) {
            fused_gate_q8 = true;
            attn_activation->seq = batch;
            attn_activation->in_dim = dims.q_dim;
            attn_activation->generation = generation;
        } else if (status == kc::Status::Unsupported) {
            status = kc::Status::Ok;
        }
    }
    if (status == kc::Status::Ok && deep > 0 && !fused_gate_q8) {
        status = kc::attention_split_batch(
            split_q, split_k, split_v, split_lens, split_counts, split_partials,
            split_out, deep, dims.heads, dims.kv_heads, dims.key_length);
    }
    if (status == kc::Status::Ok && !fused_gate_q8) {
        status = kc::sigmoid_mul_strided(attn, qg + dims.key_length,
                                         batch * dims.heads, dims.key_length,
                                         gate_stride, attn);
    }
    return defer.finish(status);
}

std::optional<AttentionKvTarget> attention_kv_target(
    DevicePagedKvPool* pool, std::uint32_t layer,
    std::optional<std::size_t> write_offset, int rows, int kv_dim,
    runtime::cuda::DeviceBuffer& staged_keys,
    runtime::cuda::DeviceBuffer& staged_values) {
    if (rows <= 0 || kv_dim <= 0) return std::nullopt;
    // RoPE writes f32 keys, so only an f32 pool can be its target.
    if (write_offset && instinct::kernel::cuda::kPagedKvIsF32) {
        if (rows != 1 || !pool || !pool->has_layer(layer) ||
            pool->kv_dim != kv_dim || *write_offset % kv_dim != 0 ||
            *write_offset >= pool->layer_bytes() / sizeof(float)) {
            return std::nullopt;
        }
        return AttentionKvTarget{
            reinterpret_cast<float*>(pool->k(layer) + *write_offset),
            reinterpret_cast<float*>(pool->v(layer) + *write_offset), true};
    }
    const std::size_t bytes =
        static_cast<std::size_t>(rows) * kv_dim * sizeof(float);
    if (!staged_keys.reserve(bytes) || !staged_values.reserve(bytes)) {
        return std::nullopt;
    }
    return AttentionKvTarget{static_cast<float*>(staged_keys.data()),
                             static_cast<float*>(staged_values.data()), false};
}

kc::Status attention_core_batch_paged(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* qg, AttentionKvTarget kv,
    DevicePagedKvPool* pool, std::uint32_t layer,
    const int* const* block_tables, const int* positions, int first_row,
    int batch, DeviceAttentionWorkspace* workspace,
    kc::Q4Activation* attn_activation) {
    if (attn_activation != nullptr) *attn_activation = {};
    if (qg == nullptr || kv.keys == nullptr || kv.values == nullptr ||
        pool == nullptr || (kv.in_pool && (batch != 1 || first_row != 0)) ||
        block_tables == nullptr || positions == nullptr || workspace == nullptr ||
        first_row < 0 || batch <= 0 ||
        batch > kc::kBatchKernelMax - first_row) {
        return kc::Status::Error;
    }
    AttentionGeometry dims;
    int rot = 0;
    if (!paged_attention_geometry_ok(config, rope, pool, layer, &dims, &rot)) {
        return kc::Status::Error;
    }
    // Use the same attention math as serial decode for each grouped row.
    const bool fa3 = kc::attention_paged_fa3_supported(
        dims.heads, dims.kv_heads, dims.key_length);
    int split_sequences = 0;
    for (int index = 0; index < batch; ++index) {
        if (block_tables[index] == nullptr || positions[index] < 0) {
            return kc::Status::Error;
        }
        if (!fa3 && uses_split_decode(positions[index] + 1)) ++split_sequences;
    }
    if (!workspace->reserve(first_row + batch, dims.hidden, dims.q_dim)) {
        return kc::Status::Error;
    }
    const std::size_t query_offset =
        static_cast<std::size_t>(first_row) * dims.q_dim;
    const std::size_t kv_offset =
        static_cast<std::size_t>(first_row) * dims.kv_dim;
    qg += 2 * query_offset;
    kv.keys += kv_offset;
    kv.values += kv_offset;
    float* q = static_cast<float*>(workspace->q.data()) + query_offset;
    float* attn = static_cast<float*>(workspace->attn.data()) + query_offset;
    kc::RopeBatchPositions rope_positions{};
    for (int index = 0; index < batch; ++index) {
        rope_positions.value[index] = positions[index];
    }
    std::size_t split_stride = 0;
    float* partials = nullptr;
    if (split_sequences > 0) {
        split_stride =
            kc::attention_split_scratch(dims.heads, kMaxDecodeSplits,
                                        dims.key_length);
        partials = paged_decode_partials(*workspace, dims, split_sequences);
        if (partials == nullptr) return kc::Status::Error;
    }

    kc::DeferSync defer;
    kc::Status status = attention_qk_norm_rope_rows_serial(
        config, weights, rope, qg, kv.keys, q, dims, rot, rope_positions,
        batch);
    if (status == kc::Status::Ok && !kv.in_pool) {
        status = kc::attention_kv_append_paged_batch(
            kv.keys, kv.values, pool->k(layer), pool->v(layer), block_tables,
            pool->block_tokens, positions, batch, dims.kv_dim);
    }
    if (fa3 && status == kc::Status::Ok) {
        for (int index = 0; index < batch && status == kc::Status::Ok; ++index) {
            const std::size_t offset =
                static_cast<std::size_t>(index) * dims.q_dim;
            status = kc::attention_paged_fa3(
                q + offset, pool->k(layer), pool->v(layer), block_tables[index],
                pool->block_tokens, 1, positions[index] + 1, dims.heads,
                dims.kv_heads, dims.key_length, attn + offset);
        }
    }
    int grouped = 0;
    int deep = 0;
    const float* q_ptrs[kc::kBatchKernelMax];
    float* out_ptrs[kc::kBatchKernelMax];
    const int* group_tables[kc::kBatchKernelMax];
    int kv_len[kc::kBatchKernelMax];
    const float* split_q[kc::kBatchKernelMax];
    float* split_out[kc::kBatchKernelMax];
    const int* split_tables[kc::kBatchKernelMax];
    float* split_partials[kc::kBatchKernelMax];
    const float* split_gates[kc::kBatchKernelMax];
    int split_lens[kc::kBatchKernelMax];
    int split_counts[kc::kBatchKernelMax];
    if (status == kc::Status::Ok && !fa3) {
        for (int index = 0; index < batch; ++index) {
            const int total = positions[index] + 1;
            const std::size_t offset =
                static_cast<std::size_t>(index) * dims.q_dim;
            if (uses_split_decode(total)) {
                const int splits = decode_splits(total);
                split_q[deep] = q + offset;
                split_out[deep] = attn + offset;
                split_tables[deep] = block_tables[index];
                split_partials[deep] =
                    partials + static_cast<std::size_t>(deep) * split_stride;
                split_gates[deep] =
                    qg + static_cast<std::size_t>(index) * (2 * dims.q_dim) +
                    dims.key_length;
                split_lens[deep] = total;
                split_counts[deep] = splits;
                ++deep;
            } else {
                q_ptrs[grouped] = q + offset;
                out_ptrs[grouped] = attn + offset;
                group_tables[grouped] = block_tables[index];
                kv_len[grouped] = total;
                ++grouped;
            }
        }
    }
    const int gate_stride = 2 * dims.key_length;
    const bool gated_q8 =
        status == kc::Status::Ok && grouped == 0 && deep > 0 &&
        attn_activation != nullptr &&
        kc::sigmoid_mul_strided_q8_supported(batch * dims.heads,
                                             dims.key_length, gate_stride);
    if (status == kc::Status::Ok && grouped > 0) {
        status = kc::attention_paged_batch(
            q_ptrs, pool->k(layer), pool->v(layer), group_tables, kv_len,
            pool->block_tokens, grouped, dims.heads, dims.kv_heads,
            dims.key_length, out_ptrs);
    }
    if (status == kc::Status::Ok && deep > 0) {
        if (gated_q8) {
            std::uint64_t generation = 0;
            status = kc::attention_paged_split_batch(
                split_q, pool->k(layer), pool->v(layer), split_tables,
                split_lens, split_counts, pool->block_tokens, deep,
                dims.heads, dims.kv_heads, dims.key_length, split_partials,
                split_out, split_gates, gate_stride, &generation);
            if (status == kc::Status::Ok) {
                attn_activation->seq = batch;
                attn_activation->in_dim = dims.q_dim;
                attn_activation->generation = generation;
            }
        } else {
            status = kc::attention_paged_split_batch(
                split_q, pool->k(layer), pool->v(layer), split_tables,
                split_lens, split_counts, pool->block_tokens, deep,
                dims.heads, dims.kv_heads, dims.key_length, split_partials,
                split_out);
        }
    }
    // As the split path's fused epilogue does, hand the output projection its
    // q8 activation.
    const bool fa3_q8 = fa3 && attn_activation != nullptr &&
                        kc::sigmoid_mul_strided_q8_supported(
                            batch * dims.heads, dims.key_length, gate_stride);
    bool gated = gated_q8;
    if (status == kc::Status::Ok && fa3_q8) {
        std::uint64_t generation = 0;
        status = kc::sigmoid_mul_strided_q8(
            attn, qg + dims.key_length, batch * dims.heads, dims.key_length,
            gate_stride, attn, &generation);
        if (status == kc::Status::Ok) {
            attn_activation->seq = batch;
            attn_activation->in_dim = dims.q_dim;
            attn_activation->generation = generation;
            gated = true;
        }
    }
    if (status == kc::Status::Ok && !gated) {
        status = kc::sigmoid_mul_strided(
            attn, qg + dims.key_length, batch * dims.heads, dims.key_length,
            gate_stride, attn);
    }
    return defer.finish(status);
}

kc::Status attention_out(const Config& config,
                         const DeviceAttentionWeights& weights, const float* attn,
                         int seq, const float* x, float* out,
                         const kc::Q4Activation* attn_activation,
                         const kc::F16Activation* attn_tile) {
    if (attn == nullptr || x == nullptr || out == nullptr || seq <= 0) {
        return kc::Status::Error;
    }
    const auto shape = attention_geometry(config);
    if (!shape) return kc::Status::Error;
    const AttentionGeometry& dims = *shape;
    kc::DeferSync defer;
    // A zero handle means the gate did not fill the workspace; hand null so
    // the projection quantizes the row itself. The f16 tile follows the same
    // rule: the routed arm ignores a dead or mismatched handle and stages.
    const kc::Q4Activation* prepared =
        attn_activation != nullptr && attn_activation->generation != 0
            ? attn_activation
            : nullptr;
    const kc::Status status = kc::linear_residual(
        weights.wo.data(), weights.wo.type(), attn, seq, dims.hidden, dims.q_dim,
        x, out, attn_tile, prepared);
    return defer.finish(status);
}

kc::Status full_attention_block(const Config& config,
                                const DeviceAttentionWeights& weights,
                                const DeviceRopeTables& rope, const float* x,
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
    kc::Q4Activation attn_activation;
    kc::F16Activation attn_tile;
    status = attention_core(
        config, weights, rope, static_cast<const float*>(workspace->qg.data()),
        seq, past, position, state, workspace,
        static_cast<float*>(workspace->attn.data()), &attn_activation,
        &attn_tile);
    if (status != kc::Status::Ok) return status;
    return attention_out(config, weights,
                         static_cast<const float*>(workspace->attn.data()), seq,
                         x, out, &attn_activation, &attn_tile);
}
kc::Status full_attention_block_paged(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* x, int seq, int past,
    DevicePagedKvPool* pool, std::uint32_t layer, const int* block_table,
    DevicePagedAttentionWorkspace* workspace, float* out, int position,
    std::optional<std::size_t> write_offset) {
    if (x == nullptr || out == nullptr || workspace == nullptr ||
        pool == nullptr || block_table == nullptr || seq <= 0 || past < 0) {
        return kc::Status::Error;
    }
    AttentionGeometry dims;
    int rot = 0;
    if (!paged_attention_geometry_ok(config, rope, pool, layer, &dims, &rot)) {
        return kc::Status::Error;
    }
    const int total = past + seq;
    const bool fa3 =
        kc::attention_paged_fa3_supported(dims.heads, dims.kv_heads, dims.key_length);
    // FA3 splits internally: the split kernels and their fused gates stay off.
    const bool split_decode = !fa3 && seq == 1 && uses_split_decode(total);
    const int splits = split_decode ? decode_splits(total) : 1;
    float* split_partials = nullptr;
    if (split_decode) {
        split_partials = paged_decode_partials(workspace->attention, dims, 1);
        if (split_partials == nullptr) return kc::Status::Error;
    }
    const auto kv = attention_kv_target(pool, layer, write_offset, seq,
                                        dims.kv_dim, workspace->k_new,
                                        workspace->v_new);
    if (!kv) return kc::Status::Error;
    DeviceAttentionWorkspace* attn_workspace = &workspace->attention;
    const int rope_base = position >= 0 ? position : past;
    float* prefill_partials = nullptr;
    int prefill_splits =
        fa3 ? 0 : kc::attention_prefill_splits(seq, total, dims.heads);
#ifdef INSTINCT_TINY_PREFILL_SPLIT
    // Keep deep two-token suffixes from streaming all KV through 48 warps.
    // Paged only: these depths are past the dense ladder's measured key cap.
    if (!fa3 && prefill_splits == 0 && seq == 2 && total >= 32768 &&
        dims.heads == 24 && dims.kv_heads == 4 && dims.key_length == 256) {
        prefill_splits = decode_splits(total);
    }
#endif
    if (prefill_splits > 0) {
        const std::size_t bytes =
            kc::attention_prefill_split_scratch(seq, dims.heads,
                                                prefill_splits,
                                                dims.key_length) *
            sizeof(float);
        if (!attn_workspace->prefill_partials.reserve(bytes)) {
            return kc::Status::Error;
        }
        prefill_partials =
            static_cast<float*>(attn_workspace->prefill_partials.data());
    }

    kc::DeferSync defer;
    kc::Status status = attention_project(config, weights, x, seq, attn_workspace,
                                          kv->keys, kv->values);
    if (status != kc::Status::Ok) return defer.finish(status);
    float* q = static_cast<float*>(attn_workspace->q.data());
    float* attn = static_cast<float*>(attn_workspace->attn.data());
    const float* qg = static_cast<const float*>(attn_workspace->qg.data());
    status = attention_qk_norm_rope_serial(
        config, weights, rope, qg, kv->keys, q, dims, rot, rope_base, seq);
    if (status == kc::Status::Ok && !kv->in_pool) {
        status = kc::attention_kv_append_paged(
            kv->keys, kv->values, pool->k(layer), pool->v(layer), block_table,
            pool->block_tokens, past, seq, dims.kv_dim);
    }
    const int rows = seq * dims.heads;
    const int gate_stride = 2 * dims.key_length;
    const bool fused_prefill_gate =
        seq == kPrefillTile && prefill_splits > 0 &&
        prefill_partials != nullptr &&
        kc::sigmoid_mul_strided_f16_supported(rows, dims.key_length,
                                              gate_stride);
    // Split decode folds the gate and the q8 fill into the combine.
    const bool fused_decode_q8 =
        split_decode && kc::sigmoid_mul_strided_q8_supported(
                            rows, dims.key_length, gate_stride);
    std::uint64_t decode_q8_generation = 0;
    void* tile_data = attn_workspace->tile.data();
    if (status == kc::Status::Ok) {
        status = fa3 ? kc::attention_paged_fa3(q, pool->k(layer), pool->v(layer), block_table,
                                               pool->block_tokens, seq, total, dims.heads,
                                               dims.kv_heads, dims.key_length, attn)
                 : split_decode
                     ? kc::attention_paged_split(
                           q, pool->k(layer), pool->v(layer), block_table,
                           pool->block_tokens, total, dims.heads, dims.kv_heads,
                           dims.key_length, splits, split_partials, attn,
                           fused_decode_q8 ? qg + dims.key_length : nullptr,
                           gate_stride,
                           fused_decode_q8 ? &decode_q8_generation : nullptr)
                 : prefill_splits > 0
                     ? kc::attention_paged_prefill_split(
                           q, pool->k(layer), pool->v(layer), block_table,
                           pool->block_tokens, seq, total, dims.heads,
                           dims.kv_heads, dims.key_length, prefill_splits,
                           prefill_partials, attn,
                           fused_prefill_gate ? qg + dims.key_length : nullptr,
                           gate_stride,
                           fused_prefill_gate ? tile_data : nullptr)
                     : kc::attention_paged(q, pool->k(layer), pool->v(layer),
                                           block_table, pool->block_tokens, seq,
                                           total, dims.heads, dims.kv_heads,
                                           dims.key_length, attn);
    }
    kc::Q4Activation attn_activation{};
    kc::F16Activation attn_tile{};
    if (status == kc::Status::Ok) {
        status = attention_gate_epilogue(
            attn_workspace, attn, qg, dims, seq, &attn_activation, &attn_tile,
            fused_decode_q8 || fused_prefill_gate, decode_q8_generation);
    }
    if (status == kc::Status::Ok) {
        status = attention_out(config, weights, attn, seq, x, out,
                               &attn_activation, &attn_tile);
    }
    return defer.finish(status);
}

bool reserve_decode_split_scratch(const Config& config,
                                  DeviceAttentionWorkspace* workspace) {
    const auto shape = attention_geometry(config);
    if (!shape || workspace == nullptr) return false;
    return workspace->split_partials.reserve(split_scratch_bytes(*shape, 1));
}

}  // namespace instinct::models::qwen38::cuda
