#include "qwen3.8-27b/cuda/model.h"

#ifdef INSTINCT_WITH_CROQTILE
#include "kernel/croqtile/megakernel_croqtile.h"
#endif
#include "kernel/cuda/megakernel.h"
#include "kernel/quant.h"
#include "qwen3.8-27b/error.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

// CroqTile megakernel dispatch. The kernel (kernel/croqtile/megakernel) is an
// interpreter over an instruction table whose operands are offsets into a few
// arenas, so this file does what the native plan builder does (one instruction
// sequence for the whole decode step) but resolves every buffer to an arena
// offset: weights are copied once into one weight arena, activations live in an
// activation arena, and the per-sequence KV cache and GDN state of the layers
// are gathered into a state arena before the launch and scattered back after.
namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;
using runtime::cuda::DeviceBuffer;
using runtime::cuda::DeviceMatrix;

#ifdef INSTINCT_WITH_CROQTILE
namespace kcq = instinct::kernel::croqtile;
namespace {
using namespace kcq;  // the Mk* instruction-table enums
// Batch-amortized Linear partition is dispatched from this batch on (measured wins: B4c128;
// batch 2..3 are not measured yet and keep the baseline partition).
constexpr int kMkDispatchMinBatch = 4;

// Bump allocator over an arena measured in elements, 64-element aligned.
struct Bump {
    std::size_t used = 0;
    std::int64_t take(std::size_t count) {
        const std::size_t offset = (used + 63) / 64 * 64;
        used = offset + count;
        return static_cast<std::int64_t>(offset);
    }
};

// Per-step arenas are rewritten on every launch, so growing one needs a fresh allocation, not
// DeviceBuffer::reserve (which would copy the old contents). The 1.5x headroom keeps the state
// arena, whose KV part is one row longer per decode step, from reallocating on every token.
bool grow(DeviceBuffer& buffer, std::size_t bytes) {
    if (bytes <= buffer.size()) return true;
    return buffer.allocate(std::max(bytes, buffer.size() + buffer.size() / 2));
}
template <typename T>
T* elements(DeviceBuffer& buffer) { return static_cast<T*>(buffer.data()); }
template <typename T>
std::size_t capacity(const DeviceBuffer& buffer) { return buffer.size() / sizeof(T); }

bool copy_d2d(void* destination, const void* source, std::size_t bytes) {
    return bytes == 0 ||
           cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
}
}  // namespace

// Weight offsets (bytes into the weight arena) and the arenas that outlive a decode step.
struct CroqMegakernelCache {
    struct Layer {
        std::int64_t attn_norm = -1, q_norm = -1, k_norm = -1, wq = -1, wk = -1, wv = -1, wo = -1;
        std::int64_t wqkv = -1, z = -1, beta = -1, alpha = -1, conv1d = -1, dt_bias = -1, a = -1,
                     ssm_norm = -1, ssm_out = -1;
        std::int64_t mlp_norm = -1, gate = -1, up = -1, down = -1;
    };
    DeviceBuffer weights;
    std::int64_t embedding = -1, output = -1, output_norm = -1, rope_cos = -1, rope_sin = -1;
    std::vector<Layer> layers;
    DeviceBuffer act, q8, state, tokens, program, seqs;
};

namespace {
// Copies every matrix and vector the decode step reads into one device arena (256-byte aligned
// entries) and records where each landed.
std::shared_ptr<CroqMegakernelCache> build_weight_cache(
    const DeviceMatrix& embedding, const DeviceMatrix& output, const DeviceBuffer& output_norm,
    const DeviceRopeTables& rope, const std::vector<DeviceLayerWeights>& layers, std::string* error) {
    auto cache = std::make_shared<CroqMegakernelCache>();
    std::size_t total = 0;
    struct Copy { const void* source; std::size_t bytes; std::int64_t offset; };
    std::vector<Copy> copies;
    const auto add = [&](const void* source, std::size_t bytes) {
        const std::size_t offset = (total + 255) / 256 * 256;
        total = offset + bytes;
        copies.push_back({source, bytes, static_cast<std::int64_t>(offset)});
        return static_cast<std::int64_t>(offset);
    };
    const auto matrix = [&](const DeviceMatrix& m) { return add(m.data(), m.bytes()); };
    const auto buffer = [&](const DeviceBuffer& b) { return add(b.data(), b.size()); };
    cache->embedding = matrix(embedding);
    cache->output = matrix(output);
    cache->output_norm = buffer(output_norm);
    cache->rope_cos = buffer(rope.cos);
    cache->rope_sin = buffer(rope.sin);
    cache->layers.resize(layers.size());
    for (std::size_t l = 0; l < layers.size(); ++l) {
        auto& entry = cache->layers[l];
        if (layers[l].attention) {
            const auto& w = *layers[l].attention;
            entry.attn_norm = buffer(w.attn_norm); entry.q_norm = buffer(w.q_norm);
            entry.k_norm = buffer(w.k_norm);
            entry.wq = matrix(w.wq); entry.wk = matrix(w.wk);
            entry.wv = matrix(w.wv); entry.wo = matrix(w.wo);
        } else {
            const auto& w = *layers[l].gdn;
            entry.attn_norm = buffer(w.attn_norm);
            entry.wqkv = matrix(w.wqkv); entry.z = matrix(w.z);
            entry.beta = matrix(w.beta); entry.alpha = matrix(w.alpha);
            entry.conv1d = buffer(w.conv1d); entry.dt_bias = buffer(w.dt_bias);
            entry.a = buffer(w.a); entry.ssm_norm = buffer(w.ssm_norm);
            entry.ssm_out = matrix(w.ssm_out);
        }
        const auto& mlp = layers[l].mlp;
        entry.mlp_norm = buffer(mlp.norm); entry.gate = matrix(mlp.gate);
        entry.up = matrix(mlp.up); entry.down = matrix(mlp.down);
    }
    if (!cache->weights.allocate((total + 255) / 256 * 256)) {
        fail(error, "cannot allocate the croqtile megakernel weight arena");
        return nullptr;
    }
    auto* base = elements<unsigned char>(cache->weights);
    for (const Copy& c : copies)
        if (cudaMemcpy(base + c.offset, c.source, c.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            fail(error, "cannot fill the croqtile megakernel weight arena");
            return nullptr;
        }
    return cache;
}

// Activation arena layout (f32 elements) of one decode step.
struct ActLayout {
    std::int64_t x, post, normed, qg, q, k, v, attn, qkv, z, beta, alpha, conv, gdn, gate, up, logits,
        scales;
    std::size_t used = 0;
    int widest = 0;  // widest linear input: sizes the int8 plane and its scales
};
ActLayout layout_activations(std::size_t B, int hidden, int ffn, int vocab,
                             const AttentionGeometry& attn, const GdnStateShape& gdn) {
    Bump bump;
    ActLayout a{};
    a.widest = std::max({hidden, ffn, attn.q_dim, gdn.d_inner});
    a.x = bump.take(B * hidden); a.post = bump.take(B * hidden); a.normed = bump.take(B * hidden);
    a.qg = bump.take(B * 2 * attn.q_dim); a.q = bump.take(B * attn.q_dim);
    a.k = bump.take(B * attn.kv_dim); a.v = bump.take(B * attn.kv_dim);
    a.attn = bump.take(B * attn.q_dim);
    a.qkv = bump.take(B * gdn.conv_channels); a.z = bump.take(B * gdn.d_inner);
    a.beta = bump.take(B * gdn.n_v_heads); a.alpha = bump.take(B * gdn.n_v_heads);
    a.conv = bump.take(B * gdn.conv_channels); a.gdn = bump.take(B * gdn.d_inner);
    a.gate = bump.take(B * ffn); a.up = bump.take(B * ffn); a.logits = bump.take(B * vocab);
    a.scales = bump.take(B * a.widest / 32 + 64);
    a.used = bump.used;
    return a;
}

// Where one (layer, sequence) slot lives in the state arena: K/V rows 0..past (the CACHE op writes
// row `past`) for an attention layer, window + recurrent state for a GDN layer.
struct Slot {
    std::int64_t k = 0, v = 0, window = 0, recurrent = 0;
    int past = 0;
};

// Moves one slot between the model state and the state arena. Gather copies the K/V rows below
// `past` and the whole GDN state in; scatter copies the new K/V row and the whole GDN state back.
bool transfer_slot(bool gather, bool is_attention, const Slot& slot, DeviceLayerState& layer,
                   float* arena, std::size_t kv_dim, const GdnStateShape& gdn) {
    const auto move = [gather](void* model_side, float* arena_side, std::size_t count) {
        return gather ? copy_d2d(arena_side, model_side, count * sizeof(float))
                      : copy_d2d(model_side, arena_side, count * sizeof(float));
    };
    if (is_attention) {
        const std::size_t first = gather ? 0 : static_cast<std::size_t>(slot.past) * kv_dim;
        const std::size_t count = gather ? static_cast<std::size_t>(slot.past) * kv_dim : kv_dim;
        return move(static_cast<float*>(layer.attention.k.data()) + first, arena + slot.k + first, count) &&
               move(static_cast<float*>(layer.attention.v.data()) + first, arena + slot.v + first, count);
    }
    return move(layer.gdn.window.data(), arena + slot.window, gdn.window_values) &&
           move(layer.gdn.recurrent.data(), arena + slot.recurrent, gdn.recurrent_values);
}

// GGUF weight type to the LINEAR op type code, -1 when the op has no decoder for it.
int weight_type_code(std::int32_t type) {
    switch (type) {
        case instinct::kernel::kTypeF32: return kMkF32;
        case instinct::kernel::kTypeQ4_0: return kMkQ4_0;
        case instinct::kernel::kTypeQ4_1: return kMkQ4_1;
        case instinct::kernel::kTypeQ5_K: return kMkQ5_K;
        case instinct::kernel::kTypeQ6_K: return kMkQ6_K;
        default: return -1;
    }
}

// One decode step as an instruction table. Mirrors the native Plan: the int8 activation plane is
// quantized once per distinct activation and reused by the consecutive projections that read it.
struct Program {
    Program(int batch_size, std::int64_t scales_offset) : batch(batch_size), scales(scales_offset) {}

    std::vector<std::int64_t> rows;
    int batch;
    std::int64_t scales;         // activation-arena offset of the per-block scales
    std::int64_t last_quantized = -1;
    bool ok = true;

    // Appends one 32-field row without touching the quantization reuse state.
    void append(std::initializer_list<std::int64_t> fields) {
        const std::size_t base = rows.size();
        rows.resize(base + 32, 0);
        std::size_t i = 0;
        for (std::int64_t value : fields) rows[base + i++] = value;
    }
    // Any op other than a linear overwrites the int8 plane's source, so reuse ends.
    void add(std::initializer_list<std::int64_t> fields) {
        append(fields);
        last_quantized = -1;
    }
    void norm(std::int64_t x, std::int64_t weight, std::int64_t out, int rows_n, int width,
              int x_stride, int out_stride, float eps, MkNormKind kind = kMkNormRms,
              std::int64_t gate = 0, int groups = 0, int batch_stride = 0) {
        add({kMkNorm, x, weight, gate, out, rows_n, width, x_stride, out_stride,
             static_cast<std::int64_t>(std::llround(static_cast<double>(eps) * 1e12)), kind, groups,
             batch_stride, batch_stride});
    }
    // `weight` is the byte offset of the matrix in the weight arena.
    void add_linear(const DeviceMatrix& m, std::int64_t weight, std::int64_t x, std::int64_t out,
                    MkEpilogue epi = kMkEpiNone, std::int64_t epi_data = 0, std::int64_t bias = 0,
                    std::int64_t scale = 0) {
        const int type = weight_type_code(m.type());
        const bool k_quant = type == kMkQ5_K || type == kMkQ6_K;
        if (type < 0 || m.in_dim() % 32 != 0 || (k_quant && m.in_dim() % 256 != 0)) {
            ok = false;
            return;
        }
        const bool quantized = type == kMkQ4_0 || type == kMkQ4_1 || type == kMkQ5_K;
        if (quantized && last_quantized != x) {
            append({kMkQuant, x, 0, scales, static_cast<std::int64_t>(batch) * m.in_dim()});
            last_quantized = x;
        }
        append({kMkLinear, weight, quantized ? 0 : x, out, type, batch, m.in_dim(), m.out_dim(), epi,
                epi_data, bias, scale, quantized ? scales : 0, quantized ? 1 : 0,
                batch >= kMkDispatchMinBatch ? 1 : 0});
    }
};
}  // namespace

bool DeviceModel::decode_megakernel_croqtile(const std::int32_t* tokens, int batch,
                                             DeviceModelState* const* states,
                                             DeviceBatchState* scratch, float* logits,
                                             std::int32_t* ids, std::string* error) const {
    if (!tokens || !states || !scratch || (logits == nullptr) == (ids == nullptr) ||
        batch <= 0 || batch > 64 || layers_.empty())
        return fail(error, "invalid megakernel inputs (batch must be 1..64)");
    scratch->mega_launch = {};
    const auto attn = attention_geometry(config_, error);
    const auto gdn = gdn_state_shape(config_, error);
    if (!attn || !gdn || attn->key_length > 256 || gdn->head_k_dim != 128 ||
        config_.rope_dimension_count == 0 || embedding_.type() != instinct::kernel::kTypeQ4_0)
        return fail(error, "unsupported croqtile megakernel geometry or embedding type");
    const int hidden = config_.embedding_length, ffn = config_.feed_forward_length;
    const int vocab = config_.vocab_size;
    const int rot = static_cast<int>(config_.rope_dimension_count);
    const float eps = config_.rms_epsilon;
    for (int b = 0; b < batch; ++b) {
        if (!states[b] || states[b]->failed || states[b]->layers.size() != layers_.size() ||
            states[b]->length < 0 || states[b]->length >= static_cast<int>(config_.context_length) ||
            tokens[b] < 0 || tokens[b] >= vocab)
            return fail(error, "invalid megakernel sequence/token");
        for (int previous = 0; previous < b; ++previous)
            if (states[b] == states[previous]) return fail(error, "duplicate megakernel sequence state");
    }

    // Weight arena: built once, on the first croqtile decode.
    if (!croq_cache_) {
        croq_cache_ = build_weight_cache(embedding_, output_, output_norm_, rope_, layers_, error);
        if (!croq_cache_) return false;
    }
    CroqMegakernelCache& cache = *croq_cache_;

    const std::size_t B = static_cast<std::size_t>(batch);
    const ActLayout a = layout_activations(B, hidden, ffn, vocab, *attn, *gdn);

    // State arena layout; reserve the model-side KV and GDN buffers the scatter will write into.
    std::vector<Slot> slots(layers_.size() * B);
    Bump state_layout;
    const std::size_t kv_dim = static_cast<std::size_t>(attn->kv_dim);
    for (std::size_t l = 0; l < layers_.size(); ++l)
        for (int b = 0; b < batch; ++b) {
            Slot& slot = slots[l * B + b];
            auto& layer_state = states[b]->layers[l];
            slot.past = states[b]->length;
            if (layers_[l].attention) {
                if (!layer_state.attention.reserve(slot.past + 1, attn->kv_dim, slot.past))
                    return fail(error, "cannot reserve megakernel KV cache");
                slot.k = state_layout.take((slot.past + 1) * kv_dim);
                slot.v = state_layout.take((slot.past + 1) * kv_dim);
            } else {
                if (!layer_state.gdn.reserve(gdn->window_values, gdn->recurrent_values))
                    return fail(error, "cannot reserve megakernel recurrent state");
                slot.window = state_layout.take(gdn->window_values);
                slot.recurrent = state_layout.take(gdn->recurrent_values);
            }
        }
    if (!grow(cache.act, a.used * sizeof(float)) ||
        !grow(cache.state, (state_layout.used + 64) * sizeof(float)) ||
        !grow(cache.q8, B * a.widest + 64) || !grow(cache.tokens, (2 * B + 64) * sizeof(std::int32_t)))
        return fail(error, "cannot allocate croqtile megakernel arenas");
    float* const act = elements<float>(cache.act);
    float* const state_arena = elements<float>(cache.state);

    const std::size_t attention_layers = static_cast<std::size_t>(
        std::count_if(layers_.begin(), layers_.end(), [](const DeviceLayerWeights& w) { return w.attention.has_value(); }));
    const std::size_t gdn_layers = layers_.size() - attention_layers;
    for (std::size_t l = 0; l < layers_.size(); ++l)
        for (int b = 0; b < batch; ++b)
            if (!transfer_slot(true, layers_[l].attention.has_value(), slots[l * B + b],
                               states[b]->layers[l], state_arena, kv_dim, *gdn))
                return fail(error, "cannot gather the sequence state");

    // Instruction table, mirroring the native Plan.
    Program plan(batch, a.scales);
    plan.add({kMkEmbed, cache.embedding, 0, a.x, batch, hidden});
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        const auto& entry = cache.layers[layer];
        const std::int64_t seq0 = static_cast<std::int64_t>(layer * B);
        if (layers_[layer].attention) {
            const auto& w = *layers_[layer].attention;
            plan.norm(a.x, entry.attn_norm, a.normed, batch, hidden, hidden, hidden, eps);
            plan.add_linear(w.wq, entry.wq, a.normed, a.qg);
            plan.add_linear(w.wk, entry.wk, a.normed, a.k);
            plan.add_linear(w.wv, entry.wv, a.normed, a.v);
            plan.norm(a.qg, entry.q_norm, a.q, batch * attn->heads, attn->key_length,
                      2 * attn->key_length, attn->key_length, eps);
            plan.norm(a.k, entry.k_norm, a.k, batch * attn->kv_heads, attn->key_length,
                      attn->key_length, attn->key_length, eps);
            plan.add({kMkRope, a.q, cache.rope_cos, cache.rope_sin, seq0, batch, attn->heads,
                      attn->key_length, rot});
            plan.add({kMkRope, a.k, cache.rope_cos, cache.rope_sin, seq0, batch, attn->kv_heads,
                      attn->key_length, rot});
            plan.add({kMkCache, a.k, a.v, seq0, batch, attn->kv_dim});
            plan.add({kMkAttn, a.q, a.qg, a.attn, seq0, batch, attn->heads, attn->kv_heads, attn->key_length});
            plan.add_linear(w.wo, entry.wo, a.attn, a.post, kMkEpiResidual, a.x);
        } else {
            const auto& w = *layers_[layer].gdn;
            plan.norm(a.x, entry.attn_norm, a.normed, batch, hidden, hidden, hidden, eps);
            plan.add_linear(w.wqkv, entry.wqkv, a.normed, a.qkv);
            plan.add_linear(w.z, entry.z, a.normed, a.z);
            plan.add_linear(w.beta, entry.beta, a.normed, a.beta, kMkEpiSigmoid);
            plan.add_linear(w.alpha, entry.alpha, a.normed, a.alpha, kMkEpiSoftplus, 0, entry.dt_bias, entry.a);
            plan.add({kMkConv, a.qkv, entry.conv1d, a.conv, seq0, batch, gdn->conv_channels, gdn->conv_kernel});
            plan.norm(a.conv, -1, a.conv, batch * 2 * gdn->n_k_heads, gdn->head_k_dim, gdn->head_k_dim,
                      gdn->head_k_dim, eps, kMkNormL2, 0, 2 * gdn->n_k_heads, gdn->conv_channels);
            plan.add({kMkGdn, a.conv, a.alpha, a.beta, a.gdn, seq0, batch, gdn->n_v_heads, gdn->n_k_heads,
                      gdn->head_k_dim, gdn->head_v_dim});
            plan.norm(a.gdn, entry.ssm_norm, a.gdn, batch * gdn->n_v_heads, gdn->head_v_dim,
                      gdn->head_v_dim, gdn->head_v_dim, eps, kMkNormRmsSilu, a.z);
            plan.add_linear(w.ssm_out, entry.ssm_out, a.gdn, a.post, kMkEpiResidual, a.x);
        }
        const auto& mlp = layers_[layer].mlp;
        plan.norm(a.post, entry.mlp_norm, a.normed, batch, hidden, hidden, hidden, eps);
        plan.add_linear(mlp.gate, entry.gate, a.normed, a.gate);
        plan.add_linear(mlp.up, entry.up, a.normed, a.up, kMkEpiSiluMul, a.gate);
        plan.add_linear(mlp.down, entry.down, a.up, a.x, kMkEpiResidual, a.post);
    }
    plan.norm(a.x, cache.output_norm, a.normed, batch, hidden, hidden, hidden, eps);
    plan.add_linear(output_, cache.output, a.normed, a.logits);
    if (ids) plan.add({kMkArgmax, a.logits, batch, batch, vocab});
    if (!plan.ok) return fail(error, "unsupported matrix type for the croqtile megakernel");
    const int planned = static_cast<int>(plan.rows.size() / 32);
    if (scratch->mega_record_ops) {
        scratch->mega_op_codes.resize(planned);
        for (int i = 0; i < planned; ++i) scratch->mega_op_codes[i] = static_cast<int>(plan.rows[i * 32]);
    }
    const int instructions = scratch->mega_instruction_limit > 0
        ? std::min(scratch->mega_instruction_limit, planned) : planned;

    // Sequence table (one row per slot) and token upload.
    std::vector<std::int64_t> seq_rows(slots.size() * 8, 0);
    for (std::size_t i = 0; i < slots.size(); ++i) {
        std::int64_t* r = &seq_rows[i * 8];
        r[0] = slots[i].k; r[1] = slots[i].v; r[2] = slots[i].window; r[3] = slots[i].recurrent;
        r[4] = slots[i].past;
    }
    if (!grow(cache.program, plan.rows.size() * sizeof(std::int64_t)) ||
        !grow(cache.seqs, seq_rows.size() * sizeof(std::int64_t)))
        return fail(error, "cannot allocate croqtile megakernel tables");
    if (cudaMemcpy(cache.program.data(), plan.rows.data(), plan.rows.size() * sizeof(std::int64_t),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(cache.seqs.data(), seq_rows.data(), seq_rows.size() * sizeof(std::int64_t),
                   cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(cache.tokens.data(), tokens, B * sizeof(std::int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
        return fail(error, "cannot upload the croqtile megakernel program");

    const auto invalidate = [&](const char* message) {
        for (int b = 0; b < batch; ++b) states[b]->failed = true;
        return fail(error, message);
    };
    kcq::MegakernelArenas arenas{};
    arenas.weights = cache.weights.data(); arenas.weight_bytes = cache.weights.size();
    arenas.act = act; arenas.act_elems = capacity<float>(cache.act);
    arenas.q8 = elements<std::int8_t>(cache.q8); arenas.q8_elems = capacity<std::int8_t>(cache.q8);
    arenas.state = state_arena; arenas.state_elems = capacity<float>(cache.state);
    arenas.tokens = elements<std::int32_t>(cache.tokens);
    arenas.token_elems = capacity<std::int32_t>(cache.tokens);
    arenas.program = elements<std::int64_t>(cache.program); arenas.instructions = instructions;
    arenas.seqs = elements<std::int64_t>(cache.seqs); arenas.seq_rows = static_cast<int>(slots.size());
    const kc::Status status = kcq::launch_megakernel_croqtile(arenas);
    if (status == kc::Status::Unsupported)
        return invalidate("croqtile megakernel grid exceeds the cooperative residency");
    if (status != kc::Status::Ok) return invalidate("croqtile megakernel execution failed");

    for (std::size_t l = 0; l < layers_.size(); ++l)
        for (int b = 0; b < batch; ++b)
            if (!transfer_slot(false, layers_[l].attention.has_value(), slots[l * B + b],
                               states[b]->layers[l], state_arena, kv_dim, *gdn))
                return invalidate("cannot scatter the sequence state");
    if (ids) {
        if (cudaMemcpy(ids, elements<std::int32_t>(cache.tokens) + B, B * sizeof(std::int32_t),
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return invalidate("cannot download argmax ids");
        if (std::any_of(ids, ids + batch, [](std::int32_t id) { return id < 0; }))
            return invalidate("croqtile megakernel produced a non-finite logit");
    } else if (cudaMemcpy(logits, act + a.logits, B * vocab * sizeof(float), cudaMemcpyDeviceToHost) !=
               cudaSuccess) {
        return invalidate("cannot download logits");
    }
    // The single-token decode() reads the normalized hidden back from the scratch.
    if (!scratch->normed.reserve(B * hidden * sizeof(float)) ||
        cudaMemcpy(scratch->normed.data(), act + a.normed, B * hidden * sizeof(float),
                   cudaMemcpyDeviceToDevice) != cudaSuccess)
        return invalidate("cannot preserve the normalized hidden");
    scratch->gdn_group_calls = static_cast<int>(gdn_layers);
    scratch->attention_group_calls = static_cast<int>(attention_layers);
    scratch->mega_launch = {instructions, 1, kcq::megakernel_croqtile_blocks(), 128, 0,
                            kcq::megakernel_croqtile_resident_blocks(), 0};
    for (int b = 0; b < batch; ++b) ++states[b]->length;
    return true;
}
#else
bool DeviceModel::decode_megakernel_croqtile(const std::int32_t*, int, DeviceModelState* const*,
                                             DeviceBatchState*, float*, std::int32_t*,
                                             std::string* error) const {
    return fail(error, "built without CroqTile: the croqtile megakernel is unavailable");
}
#endif
}  // namespace instinct::models::qwen38::cuda
