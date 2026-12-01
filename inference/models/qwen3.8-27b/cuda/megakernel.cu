#include "qwen3.8-27b/cuda/model.h"

#include "qwen3.8-27b/error.h"
#include "kernel/cuda/megakernel.h"
#include "kernel/quant.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;
namespace {
float* floats(runtime::cuda::DeviceBuffer& b) { return static_cast<float*>(b.data()); }
const float* floats(const runtime::cuda::DeviceBuffer& b) { return static_cast<const float*>(b.data()); }
int blocks(int n) { return (n + 127) / 128; }

// Model-owned plan builder. The executor has no layer count, model name, or
// weight binding knowledge. All asynchronous computation remains in kernel/.
struct Plan {
    std::vector<kc::MegaInstruction> ops;
    int batch;
    float* quantized;
    const float* last_quantized = nullptr;

    // The quantized plane holds the int8 fill first and its per-32-value-block
    // scales behind it, eight-byte aligned for their f32 loads: one byte per
    // element plus four bytes per block, inside the f32-size reservation.
    float* scales_for(int elements) const {
        const std::size_t offset = (static_cast<std::size_t>(elements) + 7) & ~std::size_t{7};
        return reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(quantized) + offset);
    }

    void add(kc::MegaInstruction op) {
        ops.push_back(op);
        last_quantized = nullptr;
    }
    void norm(const float* x, const float* w, float* y, int rows, int width,
              int x_stride, int y_stride, float eps, kc::MegaNorm kind = kc::MegaNorm::Rms,
              const float* gate = nullptr, int groups = 0, int batch_stride = 0) {
        kc::MegaInstruction i{};
        i.op = kc::MegaOp::Norm; i.tasks = rows;
        i.norm = {x, w, gate, y, rows, width, x_stride, y_stride, eps, kind,
                  groups, batch_stride, batch_stride};
        add(i);
    }
    bool linear(const runtime::cuda::DeviceMatrix& w, const float* x, float* out,
                kc::EpilogueArgs epilogue = {}) {
        if (!kc::mega_supports_type(w.type()) || w.in_dim() % 32 != 0) return false;
        const bool dp4a = w.type() == instinct::kernel::kTypeQ4_0 ||
                          w.type() == instinct::kernel::kTypeQ4_1;
        const bool q8 = dp4a || w.type() == instinct::kernel::kTypeQ5_K;
        const int elements = batch * w.in_dim();
        float* const scales = q8 ? scales_for(elements) : nullptr;
        if (q8 && last_quantized != x) {
            kc::MegaInstruction q{};
            q.op = kc::MegaOp::Quantize; q.tasks = kc::mega_quantize_tasks(elements);
            q.quantize = {x, reinterpret_cast<std::int8_t*>(quantized), elements, scales};
            add(q);
            last_quantized = x;
        }
        kc::MegaInstruction i{};
        i.op = kc::MegaOp::Linear;
        // The q4 tile packs more batch rows per task than the scalar tiles, and
        // the executor selects its tile from the same policy.
        i.tasks = dp4a ? kc::mega_linear_dp4a_tasks(batch, w.out_dim())
                       : kc::mega_linear_tasks(batch, w.out_dim());
        i.linear = {w.data(), q8 ? quantized : x, out, w.type(), batch,
                    w.in_dim(), w.out_dim(), epilogue, scales};
        // Consecutive projections may share an unchanged activation fill.
        ops.push_back(i);
        return true;
    }
};
}  // namespace

bool DeviceModel::decode_megakernel(const std::int32_t* tokens, int batch,
                                   DeviceModelState* const* states,
                                   DeviceBatchState* scratch, float* logits,
                                   std::int32_t* ids, std::string* error) const {
    if (decode_dispatch_ == DecodeDispatch::MegakernelCroqtile)
        return decode_megakernel_croqtile(tokens, batch, states, scratch, logits, ids, error);
    if (!tokens || !states || !scratch || (logits == nullptr) == (ids == nullptr) ||
        batch <= 0 || batch > 64 || layers_.empty())
        return fail(error, "invalid megakernel inputs (batch must be 1..64)");
    scratch->mega_launch = {};
    const auto attn = attention_geometry(config_, error);
    const auto gdn = gdn_state_shape(config_, error);
    if (!attn || !gdn || attn->key_length > 256 ||
        gdn->head_k_dim != 128 || config_.rope_dimension_count == 0 ||
        !kc::mega_supports_type(embedding_.type()))
        return fail(error, "unsupported megakernel geometry or embedding type");
    const int hidden = config_.embedding_length, ffn = config_.feed_forward_length;
    const int vocab = config_.vocab_size;
    for (int b = 0; b < batch; ++b) {
        if (!states[b] || states[b]->failed || states[b]->layers.size() != layers_.size() ||
            states[b]->length < 0 || states[b]->length >= static_cast<int>(config_.context_length) ||
            tokens[b] < 0 || tokens[b] >= vocab)
            return fail(error, "invalid megakernel sequence/token");
        for (int previous = 0; previous < b; ++previous)
            if (states[b] == states[previous]) return fail(error, "duplicate megakernel sequence state");
    }
    const auto bytes = [batch](int width) { return static_cast<std::size_t>(batch) * width * sizeof(float); };
    const std::size_t token_bytes = static_cast<std::size_t>(batch) * sizeof(std::int32_t);
    const int widest = std::max({hidden, ffn, attn->q_dim, gdn->d_inner});
    if (!scratch->tokens.reserve(token_bytes) || !scratch->hidden.reserve(bytes(hidden)) ||
        !scratch->post_attn.reserve(bytes(hidden)) || !scratch->normed.reserve(bytes(hidden)) ||
        !scratch->logits.reserve(bytes(vocab)) || !scratch->argmax.reserve(token_bytes) ||
        !scratch->mlp_workspace.reserve(batch, hidden, ffn) ||
        !scratch->attention_workspace.reserve(batch, hidden, attn->q_dim) ||
        !scratch->attention_k.reserve(bytes(attn->kv_dim)) ||
        !scratch->attention_v.reserve(bytes(attn->kv_dim)) ||
        !scratch->gdn_workspace.reserve(batch, hidden, gdn->conv_channels, gdn->d_inner, gdn->n_v_heads) ||
        !scratch->mega_gate.reserve(bytes(ffn)) || !scratch->mega_quantized.reserve(bytes(widest)) ||
        !scratch->mega_sequences.reserve(layers_.size() * batch * sizeof(kc::MegaSequence)))
        return fail(error, "cannot reserve megakernel buffers");
    std::vector<kc::MegaSequence> sequences(layers_.size() * batch);
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        for (int b = 0; b < batch; ++b) {
            auto& state = *states[b];
            auto& entry = sequences[layer * batch + b];
            entry.past = state.length;
            if (layers_[layer].attention) {
                auto& s = state.layers[layer].attention;
                if (!s.reserve(state.length + 1, attn->kv_dim, state.length))
                    return fail(error, "cannot reserve megakernel KV cache");
                entry.k = floats(s.k); entry.v = floats(s.v);
            } else {
                auto& s = state.layers[layer].gdn;
                if (!s.reserve(gdn->window_values, gdn->recurrent_values))
                    return fail(error, "cannot reserve megakernel recurrent state");
                entry.window = floats(s.window); entry.recurrent = floats(s.recurrent);
            }
        }
    }
    Plan plan{{}, batch, floats(scratch->mega_quantized)};
    plan.ops.reserve(layers_.size() * 24 + 4);
    float* x = floats(scratch->hidden);
    float* post = floats(scratch->post_attn);
    float* normed = floats(scratch->normed);
    auto* sequence_base = static_cast<kc::MegaSequence*>(scratch->mega_sequences.data());
    kc::MegaInstruction embed{};
    embed.op = kc::MegaOp::Embedding;
    const int unit = embedding_.type() == instinct::kernel::kTypeF32 ? 32 :
                     static_cast<int>(instinct::kernel::quant_block_size(embedding_.type()));
    embed.tasks = batch * ((hidden / unit + 3) / 4);
    embed.embedding = {embedding_.data(), static_cast<const std::int32_t*>(scratch->tokens.data()),
                       x, embedding_.type(), batch, hidden};
    plan.add(embed);
    scratch->attention_group_calls = 0;
    scratch->gdn_group_calls = 0;
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        const kc::MegaSequence* seq = sequence_base + layer * batch;
        if (layers_[layer].attention) {
            const auto& w = *layers_[layer].attention;
            auto& a = scratch->attention_workspace;
            float* qg = floats(a.qg), *q = floats(a.q), *k = floats(scratch->attention_k);
            float* v = floats(scratch->attention_v), *out = floats(a.attn);
            plan.norm(x, floats(w.attn_norm), normed, batch, hidden, hidden, hidden, config_.rms_epsilon);
            if (!plan.linear(w.wq, normed, qg) || !plan.linear(w.wk, normed, k) ||
                !plan.linear(w.wv, normed, v)) return fail(error, "unsupported attention matrix");
            plan.norm(qg, floats(w.q_norm), q, batch * attn->heads, attn->key_length,
                      2 * attn->key_length, attn->key_length, config_.rms_epsilon);
            plan.norm(k, floats(w.k_norm), k, batch * attn->kv_heads, attn->key_length,
                      attn->key_length, attn->key_length, config_.rms_epsilon);
            for (bool query : {true, false}) {
                const int heads = query ? attn->heads : attn->kv_heads;
                kc::MegaInstruction r{};
                r.op = kc::MegaOp::Rope;
                r.tasks = batch * blocks(heads * config_.rope_dimension_count / 2);
                r.rope = {query ? q : k, floats(rope_.cos), floats(rope_.sin), seq,
                          batch, heads, attn->key_length, static_cast<int>(config_.rope_dimension_count)};
                plan.add(r);
            }
            kc::MegaInstruction cache{};
            cache.op = kc::MegaOp::Cache; cache.tasks = batch * blocks(attn->kv_dim);
            cache.cache = {k, v, seq, batch, attn->kv_dim};
            plan.add(cache);
            kc::MegaInstruction attention{};
            attention.op = kc::MegaOp::Attention; attention.tasks = batch * attn->heads;
            attention.attention = {q, qg, seq, out, batch, attn->heads, attn->kv_heads, attn->key_length};
            plan.add(attention);
            if (!plan.linear(w.wo, out, post, {kc::Epilogue::Residual, x}))
                return fail(error, "unsupported attention output matrix");
            ++scratch->attention_group_calls;
        } else {
            const auto& w = *layers_[layer].gdn;
            auto& a = scratch->gdn_workspace;
            float* qkv = floats(a.qkv), *z = floats(a.gated), *beta = floats(a.beta);
            float* alpha = floats(a.alpha), *convolved = floats(a.convolved), *out = floats(a.o);
            plan.norm(x, floats(w.attn_norm), normed, batch, hidden, hidden, hidden, config_.rms_epsilon);
            if (!plan.linear(w.wqkv, normed, qkv) || !plan.linear(w.z, normed, z) ||
                !plan.linear(w.beta, normed, beta, {kc::Epilogue::Sigmoid}) ||
                !plan.linear(w.alpha, normed, alpha,
                    {kc::Epilogue::SoftplusAffine, nullptr, floats(w.dt_bias), floats(w.a)}))
                return fail(error, "unsupported recurrent projection matrix");
            kc::MegaInstruction conv{};
            conv.op = kc::MegaOp::Conv; conv.tasks = batch * blocks(gdn->conv_channels);
            conv.conv = {qkv, floats(w.conv1d), seq, convolved, batch, gdn->conv_channels, gdn->conv_kernel};
            plan.add(conv);
            plan.norm(convolved, nullptr, convolved, batch * 2 * gdn->n_k_heads,
                      gdn->head_k_dim, gdn->head_k_dim, gdn->head_k_dim, config_.rms_epsilon,
                      kc::MegaNorm::L2, nullptr, 2 * gdn->n_k_heads, gdn->conv_channels);
            kc::MegaInstruction scan{};
            scan.op = kc::MegaOp::Gdn;
            scan.tasks = batch * gdn->n_v_heads * ((gdn->head_v_dim + 31) / 32);
            scan.gdn = {convolved, alpha, beta, seq, out, batch, gdn->n_v_heads,
                        gdn->n_k_heads, gdn->head_k_dim, gdn->head_v_dim};
            plan.add(scan);
            plan.norm(out, floats(w.ssm_norm), out, batch * gdn->n_v_heads, gdn->head_v_dim,
                      gdn->head_v_dim, gdn->head_v_dim, config_.rms_epsilon, kc::MegaNorm::RmsSilu, z);
            if (!plan.linear(w.ssm_out, out, post, {kc::Epilogue::Residual, x}))
                return fail(error, "unsupported recurrent output matrix");
            ++scratch->gdn_group_calls;
        }
        const auto& mlp = layers_[layer].mlp;
        float* gate = floats(scratch->mega_gate), *up = floats(scratch->mlp_workspace.up);
        plan.norm(post, floats(mlp.norm), normed, batch, hidden, hidden, hidden, config_.rms_epsilon);
        if (!plan.linear(mlp.gate, normed, gate) ||
            !plan.linear(mlp.up, normed, up, {kc::Epilogue::SiluMul, gate}) ||
            !plan.linear(mlp.down, up, x, {kc::Epilogue::Residual, post}))
            return fail(error, "unsupported MLP matrix");
    }
    plan.norm(x, floats(output_norm_), normed, batch, hidden, hidden, hidden, config_.rms_epsilon);
    if (!plan.linear(output_, normed, floats(scratch->logits)))
        return fail(error, "unsupported output matrix");
    if (ids) {
        kc::MegaInstruction argmax{};
        argmax.op = kc::MegaOp::Argmax; argmax.tasks = batch;
        argmax.argmax = {floats(scratch->logits), static_cast<std::int32_t*>(scratch->argmax.data()), batch, vocab};
        plan.add(argmax);
    }
    const std::size_t program_bytes = plan.ops.size() * sizeof(kc::MegaInstruction);
    if (!scratch->mega_program.reserve(program_bytes) ||
        !scratch->mega_program.upload(plan.ops.data(), program_bytes) ||
        !scratch->mega_sequences.upload(sequences.data(), sequences.size() * sizeof(kc::MegaSequence)) ||
        !scratch->tokens.upload(tokens, token_bytes))
        return fail(error, "cannot upload megakernel program");
    const auto invalidate = [&] {
        for (int b = 0; b < batch; ++b) states[b]->failed = true;
        return fail(error, "megakernel execution/download failed");
    };
    const auto arena = decode_dispatch_ == DecodeDispatch::MegakernelReuse
        ? kc::MegaArena::Reuse : kc::MegaArena::Separate;
    if (scratch->mega_record_ops) {
        scratch->mega_op_codes.clear();
        for (const auto& op : plan.ops) scratch->mega_op_codes.push_back(static_cast<int>(op.op));
    }
    const int launched = scratch->mega_instruction_limit > 0
        ? std::min(scratch->mega_instruction_limit, static_cast<int>(plan.ops.size()))
        : static_cast<int>(plan.ops.size());
    if (kc::launch_megakernel(static_cast<const kc::MegaInstruction*>(scratch->mega_program.data()),
            launched, arena, &scratch->mega_launch) != kc::Status::Ok)
        return invalidate();
    if (ids ? !scratch->argmax.download(ids, token_bytes)
            : !scratch->logits.download(logits, bytes(vocab))) return invalidate();
    if (ids && std::any_of(ids, ids + batch, [](std::int32_t id) { return id < 0; }))
        return invalidate();
    for (int b = 0; b < batch; ++b) ++states[b]->length;
    return true;
}
}  // namespace instinct::models::qwen38::cuda
