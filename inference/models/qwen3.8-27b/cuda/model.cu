#include "qwen3.8-27b/cuda/model.h"

#include "qwen3.8-27b/error.h"
#include "qwen3.8-27b/weights.h"

#include "kernel/cuda/embedding.h"
#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/linear.h"
#include "kernel/cuda/rms_norm.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;
using detail::reject;

std::optional<DeviceModel> DeviceModel::load(const loader::GgufModel& model,
                                             const loader::MappedFile& file,
                                             std::string* error) {
    const auto config = parse_config(model, error);
    if (!config) return std::nullopt;
    if (config->nextn_predict_layers > config->block_count) {
        return reject(error, "nextn_predict_layers exceeds block_count");
    }
    const std::uint32_t main_layers = main_layer_count(*config);
    if (main_layers == 0) return reject(error, "no main layers");

    const auto tensors = resolve_model(model, *config, error);
    if (!tensors) return std::nullopt;
    const auto embedding = loader::tensor_data(model, *tensors->token_embd, file);
    const auto output_head = loader::tensor_data(model, *tensors->output, file);
    if (!embedding || !output_head) return reject(error, "model tensor out of range");
    const auto output_norm = materialize_output_norm(model, file, *tensors, error);
    if (!output_norm) return std::nullopt;

    DeviceModel result;
    result.config_ = *config;
    const int hidden = static_cast<int>(result.config_.embedding_length);
    const int vocab = static_cast<int>(result.config_.vocab_size);
    if (hidden <= 0 || vocab <= 0) return reject(error, "invalid model dimensions");
    if (!result.embedding_.upload(embedding->data, tensors->token_embd->type, vocab,
                                  hidden)) {
        return reject(error, "cannot upload embedding");
    }
    if (!result.output_.upload(output_head->data, tensors->output->type, vocab,
                              hidden)) {
        return reject(error, "cannot upload output head");
    }
    const std::size_t norm_bytes = static_cast<std::size_t>(hidden) * sizeof(float);
    if (!result.output_norm_.allocate(norm_bytes) ||
        !result.output_norm_.upload(output_norm->data(), norm_bytes)) {
        return reject(error, "cannot upload output norm");
    }

    result.layers_.reserve(main_layers);
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        const auto block = bind_block(model, file, result.config_, layer, error);
        if (!block) return std::nullopt;
        DeviceLayerWeights device_layer;
        auto mlp = upload_mlp_weights(result.config_, block->mlp_view(), error);
        if (!mlp) return std::nullopt;
        device_layer.mlp = std::move(*mlp);
        if (block->full_attention) {
            auto attention =
                upload_attention_weights(result.config_, block->attention_view(), error);
            if (!attention) return std::nullopt;
            device_layer.attention = std::move(*attention);
        } else {
            auto gdn = upload_gdn_weights(result.config_, block->gdn_view(), error);
            if (!gdn) return std::nullopt;
            device_layer.gdn = std::move(*gdn);
        }
        result.layers_.push_back(std::move(device_layer));
    }
    return result;
}

DeviceModelState DeviceModel::new_state() const {
    DeviceModelState state;
    state.layers.resize(layers_.size());
    return state;
}

bool DeviceModel::forward(const std::int32_t* tokens, int seq, DeviceModelState* state,
                          float* logits, std::string* error) const {
    if (tokens == nullptr || state == nullptr || seq <= 0) {
        return fail(error, "invalid tokens, sequence length, or state");
    }
    if (state->failed) return fail(error, "state is invalid after a failed forward");
    if (layers_.empty() || state->layers.size() != layers_.size()) {
        return fail(error, "state does not match model");
    }
    if (state->length < 0 ||
        static_cast<std::int64_t>(state->length) + seq >
            static_cast<std::int64_t>(config_.context_length)) {
        return fail(error, "sequence exceeds context_length");
    }
    const int hidden = static_cast<int>(config_.embedding_length);
    const int vocab = static_cast<int>(config_.vocab_size);
    for (int t = 0; t < seq; ++t) {
        if (tokens[t] < 0 || tokens[t] >= vocab) {
            return fail(error, "token out of range: " + std::to_string(tokens[t]));
        }
    }
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(seq) * hidden * sizeof(float);
    const std::size_t token_bytes =
        static_cast<std::size_t>(seq) * sizeof(std::int32_t);
    if (!state->hidden_a.reserve(hidden_bytes) ||
        !state->hidden_b.reserve(hidden_bytes) ||
        !state->tokens.reserve(token_bytes) ||
        (logits != nullptr &&
         !state->logits.reserve(static_cast<std::size_t>(vocab) * sizeof(float)))) {
        return fail(error, "cannot reserve forward buffers");
    }
    if (!state->tokens.upload(tokens, token_bytes)) {
        return fail(error, "cannot upload tokens");
    }
    float* current = static_cast<float*>(state->hidden_a.data());
    float* temporary = static_cast<float*>(state->hidden_b.data());
    kc::DeferSync defer;
    const auto fail_forward = [&](std::string message) {
        state->failed = true;
        (void)defer.finish(kc::Status::Error);
        return fail(error, std::move(message));
    };
    kc::Status status = kc::embedding_lookup(
        embedding_.data(), embedding_.type(),
        static_cast<const std::int32_t*>(state->tokens.data()), seq, hidden, current);
    if (status != kc::Status::Ok) return fail_forward("embedding lookup failed");

    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
        const DeviceLayerWeights& weights = layers_[layer];
        DeviceLayerState& layer_state = state->layers[layer];
        status = weights.attention.has_value()
                     ? full_attention_block(config_, *weights.attention, current, seq,
                                            state->length, &layer_state.attention,
                                            &state->attention_workspace, temporary)
                     : gdn_block(config_, *weights.gdn, current, seq, state->length,
                                 &layer_state.gdn, &state->gdn_workspace, temporary);
        if (status != kc::Status::Ok) {
            return fail_forward("layer " + std::to_string(layer) +
                                " block failed");
        }
        status = swiglu_mlp_block(config_, weights.mlp, temporary, seq,
                                  &state->mlp_workspace, current);
        if (status != kc::Status::Ok) {
            return fail_forward("layer " + std::to_string(layer) + " MLP failed");
        }
    }

    if (logits != nullptr) {
        const float* last =
            current + static_cast<std::size_t>(seq - 1) * hidden;
        status = kc::rms_norm(last, static_cast<const float*>(output_norm_.data()), 1,
                              hidden, config_.rms_epsilon, temporary);
        if (status != kc::Status::Ok) return fail_forward("output norm failed");
        status = kc::linear(output_.data(), output_.type(), temporary, 1, vocab,
                            hidden, static_cast<float*>(state->logits.data()));
        if (status != kc::Status::Ok) return fail_forward("lm_head failed");
    }
    status = defer.finish(status);
    if (status != kc::Status::Ok) {
        state->failed = true;
        return fail(error, "CUDA execution failed");
    }
    if (logits != nullptr &&
        !state->logits.download(logits,
                                static_cast<std::size_t>(vocab) * sizeof(float))) {
        state->failed = true;
        return fail(error, "cannot download logits");
    }
    state->length += seq;
    return true;
}

bool DeviceModel::decode(std::int32_t token, DeviceModelState* state, float* logits,
                         std::string* error) const {
    return forward(&token, 1, state, logits, error);
}
}  // namespace instinct::models::qwen38::cuda
