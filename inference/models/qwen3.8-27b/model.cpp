#include "qwen3.8-27b/model.h"

#include "error.h"

#include "kernel/ops.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>
namespace instinct::models::qwen38 {
using detail::fail;

void run_layer(const Config& config, const BlockWeights& weights, const float* x, int seq,
               int past, LayerState& state, float* scratch, float* out) {
    if (weights.full_attention) {
        full_attention_block(config, weights.attention_view(), x, seq, past, state.attention,
                             scratch);
    } else {
        gdn_block(config, weights.gdn_view(), x, seq, past, state.gdn, scratch);
    }
    swiglu_mlp_block(config, weights.mlp_view(), scratch, seq, out);
}

std::optional<Model> Model::load(const loader::GgufModel& model,
                                 const loader::MappedFile& file, std::string* error) {
    auto config = parse_config(model, error);
    if (!config) return std::nullopt;
    if (config->nextn_predict_layers > config->block_count) {
        fail(error, "nextn_predict_layers exceeds block_count");
        return std::nullopt;
    }
    const std::uint32_t main_layers = main_layer_count(*config);
    if (main_layers == 0) {
        fail(error, "no main layers");
        return std::nullopt;
    }

    const auto tensors = resolve_model(model, *config, error);
    if (!tensors) return std::nullopt;

    const auto embedding = loader::tensor_data(model, *tensors->token_embd, file);
    if (!embedding) {
        fail(error, "embedding tensor is out of range");
        return std::nullopt;
    }
    const auto output_head = loader::tensor_data(model, *tensors->output, file);
    if (!output_head) {
        fail(error, "output head is out of range");
        return std::nullopt;
    }

    // Metadata-only validation of every block, so a renamed or mis-shaped
    // tensor fails at load time. The plans are kept for forward().
    std::vector<BlockTensors> blocks;
    blocks.reserve(main_layers);
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        auto plan = resolve_block(model, *config, layer, error);
        if (!plan) return std::nullopt;
        blocks.push_back(*plan);
    }

    auto output_norm = materialize_output_norm(model, file, *tensors, error);
    if (!output_norm) return std::nullopt;

    Model result;
    result.model_ = &model;
    result.file_ = &file;
    result.config_ = std::move(*config);
    result.embedding_ = {embedding->data, tensors->token_embd->type};
    result.output_ = {output_head->data, tensors->output->type};
    result.blocks_ = std::move(blocks);
    result.output_norm_ = std::move(*output_norm);
    return result;
}

ModelState Model::new_state() const {
    ModelState state;
    state.layers.resize(blocks_.size());
    return state;
}

bool Model::forward(const std::int32_t* tokens, int seq, float* logits,
                    std::string* error) const {
    ModelState state = new_state();
    return run(tokens, seq, &state, false, logits, error);
}

bool Model::forward(const std::int32_t* tokens, int seq, ModelState* state, float* logits,
                    std::string* error) const {
    return run(tokens, seq, state, true, logits, error);
}

bool Model::run(const std::int32_t* tokens, int seq, ModelState* state, bool retain_state,
                float* logits, std::string* error) const {
    if (tokens == nullptr || seq <= 0 || state == nullptr) {
        return fail(error, "invalid tokens, sequence length, or state");
    }
    if (model_ == nullptr || file_ == nullptr || embedding_.data == nullptr ||
        output_.data == nullptr || blocks_.empty() || output_norm_.empty()) {
        return fail(error, "model is not loaded");
    }
    if (state->layers.size() != blocks_.size()) {
        return fail(error, "state does not match model");
    }
    if (state->length < 0) return fail(error, "negative state length");
    if (static_cast<std::int64_t>(state->length) + seq >
        static_cast<std::int64_t>(config_.context_length)) {
        return fail(error, "sequence exceeds context_length");
    }

    const int hidden = static_cast<int>(config_.embedding_length);
    const int vocab = static_cast<int>(config_.vocab_size);

    std::vector<float> current(static_cast<std::size_t>(seq) * hidden);
    std::vector<float> scratch(current.size());
    for (int t = 0; t < seq; ++t) {
        if (tokens[t] < 0 || tokens[t] >= vocab) {
            return fail(error, "token out of range: " + std::to_string(tokens[t]));
        }
        if (!kernel::embedding_lookup(embedding_.data, embedding_.type, tokens[t], hidden,
                                      current.data() + static_cast<std::size_t>(t) * hidden)) {
            return fail(error, "embedding lookup failed");
        }
    }

    BlockWeights weights;
    for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
        if (!materialize_block_into(*model_, *file_, blocks_[layer], &weights, error)) {
            return false;
        }
        LayerState& layer_state = state->layers[layer];
        run_layer(config_, weights, current.data(), seq, state->length, layer_state,
                  scratch.data(), current.data());
        if (!retain_state) {
            std::vector<float>().swap(layer_state.attention.k);
            std::vector<float>().swap(layer_state.attention.v);
            std::vector<float>().swap(layer_state.attention.scratch);
            std::vector<float>().swap(layer_state.gdn.window);
            std::vector<float>().swap(layer_state.gdn.recurrent);
        }
    }
    state->length += seq;

    if (logits == nullptr) return true;

    const float* last = current.data() + static_cast<std::size_t>(seq - 1) * hidden;
    std::vector<float> normed(static_cast<std::size_t>(hidden));
    kernel::rms_norm(last, output_norm_.data(), hidden, config_.rms_epsilon, normed.data());
    if (!kernel::linear(output_.data, output_.type, normed.data(), vocab, hidden, logits)) {
        return fail(error, "lm_head linear failed");
    }
    return true;
}

bool Model::decode(std::int32_t token, ModelState* state, float* logits,
                   std::string* error) const {
    return forward(&token, 1, state, logits, error);
}
}  // namespace instinct::models::qwen38
