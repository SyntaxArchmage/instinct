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

void run_layer(const Config& config, const BlockWeights& weights, const float* x,
               const int* positions, int seq, float* scratch, float* out) {
    if (weights.full_attention) {
        full_attention_block(config, weights.attention_view(), x, positions, seq, scratch);
    } else {
        gdn_block(config, weights.gdn_view(), x, seq, scratch);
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

    // Metadata-only validation of every block before the 5 GB lm_head is
    // materialized, so a renamed or mis-shaped tensor fails fast. The plans are
    // kept for forward().
    std::vector<BlockTensors> blocks;
    blocks.reserve(main_layers);
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        auto plan = resolve_block(model, *config, layer, error);
        if (!plan) return std::nullopt;
        blocks.push_back(*plan);
    }

    auto output = materialize_output(model, file, *tensors, error);
    if (!output) return std::nullopt;

    Model result;
    result.model_ = &model;
    result.file_ = &file;
    result.config_ = std::move(*config);
    result.model_tensors_ = *tensors;
    result.embedding_data_ = embedding->data;
    result.blocks_ = std::move(blocks);
    result.output_norm_ = std::move(output->norm);
    result.output_head_ = std::move(output->head);
    return result;
}

bool Model::forward(const std::int32_t* tokens, int seq, float* logits,
                    std::string* error) const {
    if (tokens == nullptr || logits == nullptr || seq <= 0) {
        return fail(error, "invalid tokens, sequence length, or logits buffer");
    }
    if (static_cast<std::int64_t>(seq) > static_cast<std::int64_t>(config_.context_length)) {
        return fail(error, "sequence exceeds context_length");
    }
    if (model_ == nullptr || file_ == nullptr || embedding_data_ == nullptr ||
        blocks_.empty() || output_norm_.empty() || output_head_.empty()) {
        return fail(error, "model is not loaded");
    }

    const int hidden = static_cast<int>(config_.embedding_length);
    const int vocab = static_cast<int>(config_.vocab_size);

    std::vector<float> current(static_cast<std::size_t>(seq) * hidden);
    std::vector<float> scratch(current.size());
    for (int t = 0; t < seq; ++t) {
        if (tokens[t] < 0 || tokens[t] >= vocab) {
            return fail(error, "token out of range: " + std::to_string(tokens[t]));
        }
        if (!kernel::embedding_lookup(embedding_data_, model_tensors_.token_embd->type,
                                      tokens[t], hidden,
                                      current.data() + static_cast<std::size_t>(t) * hidden)) {
            return fail(error, "embedding lookup failed");
        }
    }

    std::vector<int> positions(static_cast<std::size_t>(seq));
    for (int t = 0; t < seq; ++t) positions[t] = t;

    BlockWeights weights;
    for (std::size_t layer = 0; layer < blocks_.size(); ++layer) {
        if (!materialize_block_into(*model_, *file_, blocks_[layer], &weights, error)) {
            return false;
        }
        run_layer(config_, weights, current.data(), positions.data(), seq, scratch.data(),
                  current.data());
    }

    const float* last = current.data() + static_cast<std::size_t>(seq - 1) * hidden;
    std::vector<float> normed(static_cast<std::size_t>(hidden));
    kernel::rms_norm(last, output_norm_.data(), hidden, config_.rms_epsilon, normed.data());
    kernel::linear(output_head_.data(), normed.data(), vocab, hidden, logits);
    return true;
}
}  // namespace instinct::models::qwen38
