#include "qwen3.8-27b/cuda/batch/batch.h"

#include "qwen3.8-27b/cuda/model.h"
#include "qwen3.8-27b/error.h"

#include "kernel/cuda/embedding.h"
#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/rms_norm.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;

bool DeviceModel::decode_batch(const std::int32_t* tokens, int batch,
                               DeviceModelState* const* states,
                               DeviceBatchState* scratch, float* logits,
                               std::string* error) const {
    if (tokens == nullptr || states == nullptr || scratch == nullptr ||
        logits == nullptr || batch <= 0) {
        return fail(error, "invalid tokens, states, scratch, logits, or batch");
    }
    if (layers_.empty()) return fail(error, "model has no layers");

    const int hidden = static_cast<int>(config_.embedding_length);
    const int ffn = static_cast<int>(config_.feed_forward_length);
    const int vocab = static_cast<int>(config_.vocab_size);
    const std::int64_t context = static_cast<std::int64_t>(config_.context_length);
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
    }

    const std::size_t hidden_bytes =
        static_cast<std::size_t>(batch) * hidden * sizeof(float);
    const std::size_t token_bytes =
        static_cast<std::size_t>(batch) * sizeof(std::int32_t);
    const std::size_t logits_bytes =
        static_cast<std::size_t>(batch) * vocab * sizeof(float);
    if (!scratch->tokens.reserve(token_bytes) ||
        !scratch->hidden.reserve(hidden_bytes) ||
        !scratch->post_attn.reserve(hidden_bytes) ||
        !scratch->normed.reserve(hidden_bytes) ||
        !scratch->logits.reserve(logits_bytes) ||
        !scratch->mlp_workspace.reserve(batch, hidden, ffn)) {
        return fail(error, "cannot reserve batch buffers");
    }
    if (!scratch->tokens.upload(tokens, token_bytes)) {
        return fail(error, "cannot upload batch tokens");
    }

    float* hidden_rows = static_cast<float*>(scratch->hidden.data());
    float* post_attn = static_cast<float*>(scratch->post_attn.data());
    float* normed = static_cast<float*>(scratch->normed.data());
    float* logits_dev = static_cast<float*>(scratch->logits.data());
    kc::DeferSync defer;
    const auto fail_batch = [&](std::string message) {
        // A failure may have advanced some sequences' KV/GDN state past the
        // point a retry could resume. Mark every state in the batch invalid.
        for (int index = 0; index < batch; ++index) states[index]->failed = true;
        (void)defer.finish(kc::Status::Error);
        return fail(error, std::move(message));
    };

    kc::Status status = kc::embedding_lookup(
        embedding_.data(), embedding_.type(),
        static_cast<const std::int32_t*>(scratch->tokens.data()), batch, hidden,
        hidden_rows);
    if (status != kc::Status::Ok) return fail_batch("embedding lookup failed");

    std::optional<GdnStateShape> gdn_shape;
    std::optional<AttentionGeometry> attention_shape;
    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        if (layers_[layer].attention.has_value()) {
            if (!attention_shape) {
                attention_shape = attention_geometry(config_);
                if (!attention_shape) {
                    return fail_batch("invalid attention shape");
                }
            }
            const AttentionGeometry& dims = *attention_shape;
            const std::size_t kv_bytes =
                static_cast<std::size_t>(batch) *
                static_cast<std::size_t>(dims.kv_dim) * sizeof(float);
            if (!scratch->attention_k.reserve(kv_bytes) ||
                !scratch->attention_v.reserve(kv_bytes)) {
                return fail_batch("cannot reserve attention KV batch");
            }
            float* k_batch = static_cast<float*>(scratch->attention_k.data());
            float* v_batch = static_cast<float*>(scratch->attention_v.data());
            status = attention_project(config_, *layers_[layer].attention,
                                       hidden_rows, batch,
                                       &scratch->attention_workspace, k_batch,
                                       v_batch);
            if (status != kc::Status::Ok) {
                return fail_batch("attention project layer " +
                                  std::to_string(layer) + " failed");
            }
            const float* qg =
                static_cast<const float*>(scratch->attention_workspace.qg.data());
            for (int index = 0; index < batch; ++index) {
                DeviceModelState* state = states[index];
                const int past = state->length;
                DeviceAttentionState* attention =
                    &state->layers[layer].attention;
                if (!attention->reserve(past + 1, dims.kv_dim, past)) {
                    return fail_batch("attention state reserve layer " +
                                      std::to_string(layer) + " sequence " +
                                      std::to_string(index) + " failed");
                }
                float* k_cache = static_cast<float*>(attention->k.data());
                float* v_cache = static_cast<float*>(attention->v.data());
                const std::size_t row_bytes =
                    static_cast<std::size_t>(dims.kv_dim) * sizeof(float);
                if (cudaMemcpyAsync(
                        k_cache + static_cast<std::size_t>(past) * dims.kv_dim,
                        k_batch + static_cast<std::size_t>(index) * dims.kv_dim,
                        row_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess ||
                    cudaMemcpyAsync(
                        v_cache + static_cast<std::size_t>(past) * dims.kv_dim,
                        v_batch + static_cast<std::size_t>(index) * dims.kv_dim,
                        row_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                    return fail_batch("attention KV copy layer " +
                                      std::to_string(layer) + " sequence " +
                                      std::to_string(index) + " failed");
                }
                float* attn = static_cast<float*>(
                    state->attention_workspace.attn.data());
                status = attention_core(
                    config_, *layers_[layer].attention,
                    qg + static_cast<std::size_t>(index) * 2 * dims.q_dim, 1,
                    past, -1, attention, &state->attention_workspace, attn);
                if (status != kc::Status::Ok) {
                    return fail_batch("attention core layer " +
                                      std::to_string(layer) + " sequence " +
                                      std::to_string(index) + " failed");
                }
                status = attention_out(
                    config_, *layers_[layer].attention, attn, 1,
                    hidden_rows + static_cast<std::size_t>(index) * hidden,
                    post_attn + static_cast<std::size_t>(index) * hidden);
                if (status != kc::Status::Ok) {
                    return fail_batch("attention out layer " +
                                      std::to_string(layer) + " sequence " +
                                      std::to_string(index) + " failed");
                }
            }
        } else {
            // The four GDN projections are row-wise and bitwise across the
            // group; the recurrent core and ssm_out stay per sequence (their
            // batched forms change token parity).
            if (!gdn_shape) {
                gdn_shape = gdn_state_shape(config_);
                if (!gdn_shape) return fail_batch("invalid GDN shape");
            }
            const GdnStateShape& gdn = *gdn_shape;
            status = gdn_project(config_, *layers_[layer].gdn, hidden_rows,
                                 batch, &scratch->gdn_workspace);
            if (status != kc::Status::Ok) {
                return fail_batch("gdn project layer " +
                                  std::to_string(layer) + " failed");
            }
            const float* qkv =
                static_cast<const float*>(scratch->gdn_workspace.qkv.data());
            const float* gated =
                static_cast<const float*>(scratch->gdn_workspace.gated.data());
            const float* beta =
                static_cast<const float*>(scratch->gdn_workspace.beta.data());
            const float* alpha =
                static_cast<const float*>(scratch->gdn_workspace.alpha.data());
            float* o_batch =
                static_cast<float*>(scratch->gdn_workspace.o.data());
            for (int index = 0; index < batch; ++index) {
                DeviceModelState* state = states[index];
                status = gdn_core(
                    config_, *layers_[layer].gdn,
                    qkv + static_cast<std::size_t>(index) * gdn.conv_channels,
                    gated + static_cast<std::size_t>(index) * gdn.d_inner,
                    beta + static_cast<std::size_t>(index) * gdn.n_v_heads,
                    alpha + static_cast<std::size_t>(index) * gdn.n_v_heads,
                    1, state->length, &state->layers[layer].gdn,
                    &state->gdn_workspace,
                    o_batch + static_cast<std::size_t>(index) * gdn.d_inner);
                if (status != kc::Status::Ok) {
                    return fail_batch("gdn core layer " +
                                      std::to_string(layer) + " sequence " +
                                      std::to_string(index) + " failed");
                }
                status = gdn_out(
                    config_, *layers_[layer].gdn,
                    o_batch + static_cast<std::size_t>(index) * gdn.d_inner, 1,
                    hidden_rows + static_cast<std::size_t>(index) * hidden,
                    post_attn + static_cast<std::size_t>(index) * hidden);
                if (status != kc::Status::Ok) {
                    return fail_batch("gdn out layer " +
                                      std::to_string(layer) + " sequence " +
                                      std::to_string(index) + " failed");
                }
            }
        }
        // One weight pass serves the whole batch: the row-wise MLP is where
        // multi-session decode stops paying a full model read per sequence.
        status = swiglu_mlp_block(config_, layers_[layer].mlp, post_attn, batch,
                                  &scratch->mlp_workspace, hidden_rows);
        if (status != kc::Status::Ok) {
            return fail_batch("mlp layer " + std::to_string(layer) + " failed");
        }
    }

    status = kc::rms_norm(hidden_rows,
                          static_cast<const float*>(output_norm_.data()),
                          batch, hidden, config_.rms_epsilon, normed);
    if (status != kc::Status::Ok) return fail_batch("output norm failed");
    status = lm_head(normed, batch, logits_dev);
    if (status != kc::Status::Ok) return fail_batch("lm_head failed");
    status = defer.finish(status);
    if (status != kc::Status::Ok) return fail_batch("CUDA execution failed");
    if (!scratch->logits.download(logits, logits_bytes)) {
        for (int index = 0; index < batch; ++index) states[index]->failed = true;
        return fail(error, "cannot download batch logits");
    }
    for (int index = 0; index < batch; ++index) ++states[index]->length;
    return true;
}

}  // namespace instinct::models::qwen38::cuda
