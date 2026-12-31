#include "qwen3.8-27b/cuda/batch/batch.h"

#include "qwen3.8-27b/cuda/model.h"
#include "qwen3.8-27b/error.h"

#include "kernel/cuda/argmax.h"
#include "kernel/cuda/batch_limits.h"
#include "kernel/cuda/embedding.h"
#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/rms_norm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;

bool DeviceModel::decode_batch_impl(const std::int32_t* tokens, int batch,
                                    DeviceModelState* const* states,
                                    DeviceBatchState* scratch, float* logits,
                                    std::int32_t* ids,
                                    std::string* error,
                                    const DeviceBatchLead* lead) const {
    if (tokens == nullptr || states == nullptr || scratch == nullptr ||
        (logits == nullptr) == (ids == nullptr) || batch <= 0) {
        return fail(error, "invalid tokens, states, scratch, output, or batch");
    }
    if (layers_.empty()) return fail(error, "model has no layers");

    const int hidden = static_cast<int>(config_.embedding_length);
    const int ffn = static_cast<int>(config_.feed_forward_length);
    const int vocab = static_cast<int>(config_.vocab_size);
    const std::int64_t context = static_cast<std::int64_t>(config_.context_length);
    DevicePagedKvPool* paged_pool = nullptr;
    std::optional<std::size_t> paged_offset;
    int paged_count = 0;
    const int* paged_tables[kc::kBatchKernelMax] = {};
    for (int index = 0; index < batch; ++index) {
        const DeviceModelState* state = states[index];
        if (state == nullptr || state->failed) {
            return fail(error, "invalid or failed state at batch index " +
                                   std::to_string(index));
        }
        if (state->layers.size() != layers_.size()) {
            return fail(error, "state does not match model at batch index " +
                                   std::to_string(index));
        }
        if (state->length < 0 ||
            static_cast<std::int64_t>(state->length) + 1 > context) {
            return fail(error, "sequence exceeds context_length at batch index " +
                                   std::to_string(index));
        }
        if (tokens[index] < 0 || tokens[index] >= vocab) {
            return fail(error, "token out of range at batch index " +
                                   std::to_string(index));
        }
        if (!state->paged) continue;
        if (batch > kc::kBatchKernelMax) {
            return fail(error, "paged batch exceeds the group kernel cap");
        }
        const DevicePagedState& binding = *state->paged;
        if (!binding.covers(state->length, 1)) {
            return fail(error, "paged state table does not cover batch index " +
                                   std::to_string(index));
        }
        if (paged_pool == nullptr) {
            paged_pool = binding.pool;
        } else if (paged_pool != binding.pool) {
            return fail(error, "paged batch states must share one pool");
        }
        paged_tables[paged_count++] = binding.table();
        if (batch == 1) {
            paged_offset = binding.decode_offset(state->length);
            if (!paged_offset) return fail(error, "invalid paged KV row");
        }
    }

    if (lead != nullptr) {
        const DeviceModelState* state = lead->state;
        if (ids != nullptr || lead->tokens == nullptr || lead->seq <= 0 || state == nullptr ||
            state->failed || state->layers.size() != layers_.size() || !state->paged ||
            paged_count != batch || state->paged->pool != paged_pool ||
            static_cast<std::int64_t>(state->length) + lead->seq > context ||
            !state->paged->covers(state->length, lead->seq)) {
            return fail(error, "invalid prompt chunk for a mixed step");
        }
        for (int t = 0; t < lead->seq; ++t) {
            if (lead->tokens[t] < 0 || lead->tokens[t] >= vocab) {
                return fail(error, "token out of range in the prompt chunk");
            }
        }
        paged_offset.reset();
    }
    const int lead_rows = lead != nullptr ? lead->seq : 0;
    const int total_rows = lead_rows + batch;
    // lm_head also takes the chunk's last row, which sits just before the
    // decode rows.
    const int lead_output = lead != nullptr && lead->logits != nullptr ? 1 : 0;

    const int dense_count = batch - paged_count;
    const bool mixed = dense_count > 0 && paged_count > 0;
    DeviceModelState* grouped_states[kc::kBatchKernelMax];
    std::int32_t grouped_tokens[kc::kBatchKernelMax];
    int original_row[kc::kBatchKernelMax];
    if (mixed) {
        int next_dense = 0;
        int next_paged = dense_count;
        for (int index = 0; index < batch; ++index) {
            const int row = states[index]->paged ? next_paged++ : next_dense++;
            original_row[row] = index;
            grouped_states[row] = states[index];
            grouped_tokens[row] = tokens[index];
        }
        states = grouped_states;
        tokens = grouped_tokens;
    }

    const auto attention_shape = attention_geometry(config_);
    auto* attention_workspace = &scratch->attention_workspace;
    auto* gdn_workspace = &scratch->gdn_workspace;
    auto* mlp_workspace = &scratch->mlp_workspace;
    if (paged_offset && attention_shape && lead == nullptr) {
        auto& session = states[0]->paged->attention_workspace.attention;
        if (session.can_reuse_prefill_for_decode(*attention_shape)) {
            attention_workspace = &session;
            gdn_workspace = &states[0]->gdn_workspace;
            mlp_workspace = &states[0]->mlp_workspace;
        }
    }
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(total_rows) * hidden * sizeof(float);
    const std::size_t token_bytes =
        static_cast<std::size_t>(total_rows) * sizeof(std::int32_t);
    const std::size_t logits_bytes =
        static_cast<std::size_t>(batch) * vocab * sizeof(float);
    const std::size_t device_logits_bytes =
        static_cast<std::size_t>(batch + lead_output) * vocab * sizeof(float);
    if (!scratch->tokens.reserve(token_bytes) ||
        !scratch->hidden.reserve(hidden_bytes) ||
        !scratch->post_attn.reserve(hidden_bytes) ||
        !scratch->normed.reserve(hidden_bytes) ||
        !scratch->logits.reserve(device_logits_bytes) ||
        !mlp_workspace->reserve(total_rows, hidden, ffn)) {
        return fail(error, "cannot reserve batch buffers");
    }
    std::vector<std::int32_t> all_tokens;
    if (lead != nullptr) {
        all_tokens.assign(lead->tokens, lead->tokens + lead_rows);
        all_tokens.insert(all_tokens.end(), tokens, tokens + batch);
    }
    if (!scratch->tokens.upload(lead != nullptr ? all_tokens.data() : tokens, token_bytes)) {
        return fail(error, "cannot upload batch tokens");
    }

    // The chunk's rows come first; `hidden_rows` and `post_attn` are the decode rows.
    float* all_hidden = static_cast<float*>(scratch->hidden.data());
    float* all_post_attn = static_cast<float*>(scratch->post_attn.data());
    float* hidden_rows = all_hidden + static_cast<std::size_t>(lead_rows) * hidden;
    float* post_attn = all_post_attn + static_cast<std::size_t>(lead_rows) * hidden;
    float* normed = static_cast<float*>(scratch->normed.data());
    float* logits_dev = static_cast<float*>(scratch->logits.data());
    runtime::cuda::DeferredFreeScope deferred_frees;
    kc::DeferSync defer;
    const auto fail_batch = [&](std::string message) {
        // A failure may have advanced some sequences' KV/GDN state past the
        // point a retry could resume. Mark every state in the batch invalid.
        for (int index = 0; index < batch; ++index) states[index]->failed = true;
        if (lead != nullptr) lead->state->failed = true;
        (void)defer.finish(kc::Status::Error);
        runtime::cuda::flush_deferred_frees();
        return fail(error, std::move(message));
    };

    kc::Status status = kc::embedding_lookup(
        embedding_.data(), embedding_.type(),
        static_cast<const std::int32_t*>(scratch->tokens.data()), total_rows, hidden,
        all_hidden);
    if (status != kc::Status::Ok) return fail_batch("embedding lookup failed");

    scratch->gdn_states.resize(static_cast<std::size_t>(batch));
    scratch->attention_states.resize(static_cast<std::size_t>(batch));
    scratch->pasts.resize(static_cast<std::size_t>(batch));

    for (int index = 0; index < batch; ++index) {
        scratch->pasts[static_cast<std::size_t>(index)] = states[index]->length;
    }
    // The counters describe this step only; the composed parity case asserts
    // them so a per-sequence fallback inside a layer cannot hide behind
    // identical logits.
    scratch->gdn_group_calls = 0;
    scratch->attention_group_calls = 0;
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        if (lead != nullptr) {
            DeviceModelState& state = *lead->state;
#ifdef INSTINCT_LAYER_RELOAD
            if (state.paged->reload && !state.paged->reload->wait_layer(layer)) {
                return fail_batch("paged host layer reload failed");
            }
#endif
            status = layers_[layer].attention.has_value()
                         ? full_attention_block_paged(
                               config_, *layers_[layer].attention, rope_, all_hidden, lead_rows,
                               state.length, state.paged->pool,
                               static_cast<std::uint32_t>(layer), state.paged->table(),
                               &state.paged->attention_workspace, all_post_attn)
                         : gdn_block(config_, *layers_[layer].gdn, all_hidden, lead_rows,
                                     state.length, state.layers[layer].writable_gdn(),
                                     &state.gdn_workspace, all_post_attn);
            if (status != kc::Status::Ok) {
                return fail_batch("prompt chunk layer " + std::to_string(layer) + " failed");
            }
        }
        if (layers_[layer].attention.has_value()) {
            if (!attention_shape) return fail_batch("invalid attention shape");
            const AttentionGeometry& dims = *attention_shape;
            const auto kv = attention_kv_target(
                paged_pool, static_cast<std::uint32_t>(layer), paged_offset,
                batch, dims.kv_dim, scratch->attention_k, scratch->attention_v);
            if (!kv) return fail_batch("invalid attention KV target");
            status = attention_project(config_, *layers_[layer].attention,
                                       hidden_rows, batch, attention_workspace,
                                       kv->keys, kv->values);
            if (status != kc::Status::Ok) {
                return fail_batch("attention project layer " +
                                  std::to_string(layer) + " failed");
            }
            const float* qg =
                static_cast<const float*>(attention_workspace->qg.data());
            kc::Q4Activation attn_activation;
            auto* activation = mixed ? nullptr : &attn_activation;
            if (dense_count > 0) {
                std::vector<DeviceAttentionState*>& attention_states =
                    scratch->attention_states;
                for (int index = 0; index < dense_count; ++index) {
                    attention_states[static_cast<std::size_t>(index)] =
                        &states[index]->layers[layer].attention;
                }
                status = attention_core_batch(
                    config_, *layers_[layer].attention, rope_, qg, kv->keys,
                    kv->values, attention_states.data(), scratch->pasts.data(),
                    dense_count, attention_workspace, activation);
                ++scratch->attention_group_calls;
            }
            if (status == kc::Status::Ok && paged_count > 0) {
                status = attention_core_batch_paged(
                    config_, *layers_[layer].attention, rope_, qg, *kv,
                    paged_pool, static_cast<std::uint32_t>(layer),
                    paged_tables, scratch->pasts.data() + dense_count,
                    dense_count, paged_count, attention_workspace, activation);
                ++scratch->attention_group_calls;
            }
            if (status != kc::Status::Ok) {
                return fail_batch("attention core layer " +
                                  std::to_string(layer) + " failed");
            }
            float* attn_batch =
                static_cast<float*>(attention_workspace->attn.data());
            // wo is one group linear; rows are bitwise with per-sequence
            // calls, so the batch shares one weight read.
            status = attention_out(config_, *layers_[layer].attention, attn_batch,
                                   batch, hidden_rows, post_attn,
                                   activation);
            if (status != kc::Status::Ok) {
                return fail_batch("attention out layer " +
                                  std::to_string(layer) + " failed");
            }
        } else {
            // The four GDN projections are row-wise and bitwise across the
            // group; the conv/scan core and ssm_out run as group kernels.
            // L2/RMS have no cross-sequence term and run once over the group
            // rows.
            status = gdn_project(config_, *layers_[layer].gdn, hidden_rows,
                                 batch, gdn_workspace);
            if (status != kc::Status::Ok) {
                return fail_batch("gdn project layer " +
                                  std::to_string(layer) + " failed");
            }
            std::vector<DeviceGdnState*>& gdn_states = scratch->gdn_states;
            for (int index = 0; index < batch; ++index) {
                gdn_states[static_cast<std::size_t>(index)] =
                    states[index]->layers[layer].writable_gdn();
            }
            kc::Q4Activation ssm_activation;
            status = gdn_core_batch(config_, *layers_[layer].gdn,
                                    gdn_workspace, gdn_states.data(),
                                    scratch->pasts.data(), batch,
                                    &ssm_activation);
            if (status != kc::Status::Ok) {
                return fail_batch("gdn core layer " +
                                  std::to_string(layer) + " failed");
            }
            ++scratch->gdn_group_calls;
            float* o_batch = static_cast<float*>(gdn_workspace->o.data());
            // ssm_out is one group linear; every row is bitwise with a
            // per-sequence call (the Q5_K decode path stays on the lane
            // kernel), so the whole batch shares one weight read.
            status = gdn_out(config_, *layers_[layer].gdn, o_batch, batch,
                             hidden_rows, post_attn, &ssm_activation);
            if (status != kc::Status::Ok) {
                return fail_batch("gdn out layer " +
                                  std::to_string(layer) + " failed");
            }
        }
        // One weight pass serves the whole batch: the row-wise MLP is where
        // multi-session decode stops paying a full model read per sequence.
        status = swiglu_mlp_block(config_, layers_[layer].mlp, all_post_attn, total_rows,
                                  mlp_workspace, all_hidden);
        if (status != kc::Status::Ok) {
            return fail_batch("mlp layer " + std::to_string(layer) + " failed");
        }
    }

    status = kc::rms_norm(hidden_rows - static_cast<std::size_t>(lead_output) * hidden,
                          static_cast<const float*>(output_norm_.data()),
                          batch + lead_output, hidden, config_.rms_epsilon, normed);
    if (status != kc::Status::Ok) return fail_batch("output norm failed");
    status = lm_head(normed, batch + lead_output, logits_dev);
    if (status != kc::Status::Ok) return fail_batch("lm_head failed");
    std::size_t id_bytes = 0;
    if (ids != nullptr) {
        if (batch > kc::kBatchKernelMax) {
            return fail_batch("batch exceeds the greedy tail cap");
        }
        id_bytes = static_cast<std::size_t>(batch) * sizeof(std::int32_t);
        if (!scratch->argmax.reserve(id_bytes)) {
            return fail_batch("cannot reserve the argmax output");
        }
        auto* ids_dev = static_cast<std::int32_t*>(scratch->argmax.data());
        status = kc::argmax_rows(logits_dev, batch, vocab, ids_dev);
        if (status != kc::Status::Ok) return fail_batch("argmax failed");
    }
    status = defer.finish(status);
    runtime::cuda::flush_deferred_frees();
    if (status != kc::Status::Ok) return fail_batch("CUDA execution failed");
    if (ids != nullptr) {
        std::int32_t host[kc::kBatchKernelMax];
        if (!scratch->argmax.download(host, id_bytes)) {
            return fail_batch("cannot download batch argmax");
        }
        for (int index = 0; index < batch; ++index) {
            ids[mixed ? original_row[index] : index] = host[index];
        }
    } else if (lead_output != 0) {
        // Row 0 is the chunk's; its normed hidden is what a draft head reads next.
        const std::size_t width = static_cast<std::size_t>(vocab);
        std::vector<float> host((static_cast<std::size_t>(batch) + 1) * width);
        const std::size_t row_bytes = static_cast<std::size_t>(hidden) * sizeof(float);
        if (!scratch->logits.download(host.data(), device_logits_bytes) ||
            !lead->state->hidden_b.reserve(row_bytes) ||
            !lead->state->hidden_b.copy_range_from(scratch->normed, 0, row_bytes)) {
            return fail_batch("cannot download batch logits");
        }
        std::copy(host.begin(), host.begin() + width, lead->logits);
        std::copy(host.begin() + width, host.end(), logits);
    } else if (!scratch->logits.download(logits, logits_bytes)) {
        return fail_batch("cannot download batch logits");
    } else if (mixed) {
        const std::size_t width = static_cast<std::size_t>(vocab);
        for (int row = 0; row < batch; ++row) {
            float* begin = logits + row * width;
            while (original_row[row] != row) {
                const int target = original_row[row];
                std::swap_ranges(begin, begin + width, logits + target * width);
                std::swap(original_row[row], original_row[target]);
            }
        }
    }
    for (int index = 0; index < batch; ++index) ++states[index]->length;
    if (lead != nullptr) {
#ifdef INSTINCT_LAYER_RELOAD
        if (lead->state->paged->reload) {
            if (!lead->state->paged->reload->finish()) return fail_batch("layer reload failed");
            lead->state->paged->reload.reset();
        }
#endif
        lead->state->length += lead_rows;
        if (lead_output != 0) lead->state->last_hidden_position = lead->state->length - 1;
    }
    return true;
}
bool DeviceModel::decode_batch(const std::int32_t* tokens, int batch,
                               DeviceModelState* const* states,
                               DeviceBatchState* scratch, float* logits,
                               std::string* error) const {
    return decode_batch_impl(tokens, batch, states, scratch, logits, nullptr,
                             error);
}

bool DeviceModel::decode_batch_argmax(const std::int32_t* tokens, int batch,
                                      DeviceModelState* const* states,
                                      DeviceBatchState* scratch,
                                      std::int32_t* ids,
                                      std::string* error) const {
    return decode_batch_impl(tokens, batch, states, scratch, nullptr, ids,
                             error);
}

}  // namespace instinct::models::qwen38::cuda
