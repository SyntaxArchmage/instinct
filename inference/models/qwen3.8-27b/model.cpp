#include "qwen3.8-27b/model.h"

#include "block_utils.h"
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

namespace {
int argmax(const float* values, int count) {
    int best = 0;
    for (int i = 1; i < count; ++i) {
        if (values[i] > values[best]) best = i;
    }
    return best;
}
}  // namespace

void run_layer(const Config& config, const BlockWeights& weights, const float* x, int seq,
               int past, LayerState& state, float* scratch, float* out,
               int position) {
    if (weights.full_attention) {
        full_attention_block(config, weights.attention_view(), x, seq, past,
                             state.attention, scratch, position);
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
    if (config->nextn_predict_layers > 0) {
        result.mtp_ = bind_mtp(model, file, *config, error);
        if (!result.mtp_) return std::nullopt;
    }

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
    return run(tokens, seq, &state, false, logits != nullptr ? 1 : 0, logits, error);
}

bool Model::forward(const std::int32_t* tokens, int seq, ModelState* state, float* logits,
                    std::string* error) const {
    return run(tokens, seq, state, true, logits != nullptr ? 1 : 0, logits, error);
}

bool Model::run(const std::int32_t* tokens, int seq, ModelState* state, bool retain_state,
                int logit_rows, float* logits, std::string* error) const {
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
        if (!bind_block_into(*model_, *file_, blocks_[layer], &weights, error)) {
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
    if (logit_rows == 0) return true;
    if (logit_rows < 1 || logit_rows > seq || logits == nullptr) {
        return fail(error, "invalid logit rows");
    }

    // The reference captures h_nextn after the output norm, so MTP applies its
    // own hnorm on top of the normalized hidden state. Only logits-producing
    // calls refresh it; the final prefill chunk always requests logits.
    std::vector<float> normed(static_cast<std::size_t>(logit_rows) * hidden);
    const int first_row = seq - logit_rows;
    rms_norm_rows(current.data() + static_cast<std::size_t>(first_row) * hidden,
                  output_norm_.data(), logit_rows, hidden, config_.rms_epsilon,
                  normed.data());
    state->last_hidden.assign(
        normed.data() + static_cast<std::size_t>(logit_rows - 1) * hidden,
        normed.data() + static_cast<std::size_t>(logit_rows) * hidden);
    state->last_hidden_position = state->length - 1;
    if (!kernel::linear(output_.data, output_.type, normed.data(), logit_rows, vocab,
                        hidden, logits)) {
        return fail(error, "lm_head linear failed");
    }
    return true;
}

bool Model::save_state(const ModelState& state, ModelSnapshot* snapshot) const {
    if (snapshot == nullptr) return false;
    snapshot->length = state.length;
    snapshot->mtp_length = state.mtp_length;
    if (state.last_hidden_position == state.length - 1 &&
        !state.last_hidden.empty()) {
        snapshot->last_hidden = state.last_hidden;
    } else {
        snapshot->last_hidden.clear();
    }
    snapshot->gdn.resize(state.layers.size());
    for (std::size_t layer = 0; layer < state.layers.size(); ++layer) {
        snapshot->gdn[layer] = state.layers[layer].gdn;
    }
    return true;
}

bool Model::restore_state(ModelState* state, const ModelSnapshot& snapshot) const {
    if (state == nullptr || snapshot.gdn.size() != state->layers.size()) {
        return false;
    }
    if (snapshot.length < 0 || snapshot.length > state->length ||
        snapshot.mtp_length < 0 || snapshot.mtp_length > state->mtp_length) {
        return false;
    }
    for (std::size_t layer = 0; layer < state->layers.size(); ++layer) {
        state->layers[layer].gdn = snapshot.gdn[layer];
    }
    state->length = snapshot.length;
    state->mtp_length = snapshot.mtp_length;
    state->last_hidden = snapshot.last_hidden;
    state->last_hidden_position =
        snapshot.last_hidden.empty() ? -1 : snapshot.length - 1;
    return true;
}

bool Model::forward_all_logits(const std::int32_t* tokens, int seq, ModelState* state,
                               float* logits, std::string* error) const {
    return run(tokens, seq, state, true, seq, logits, error);
}

bool Model::speculative_step(const float* logits, ModelState* state,
                             ModelSnapshot* scratch, float* next_logits,
                             std::int32_t tokens[2], bool* accepted,
                             std::string* error) const {
    if (logits == nullptr || state == nullptr || scratch == nullptr ||
        next_logits == nullptr || tokens == nullptr || accepted == nullptr) {
        return fail(error, "invalid speculative arguments");
    }
    const int vocab = static_cast<int>(config_.vocab_size);
    // Fail before mtp_decode advances mtp_length; run() would reject too late.
    if (state->length + 2 > static_cast<int>(config_.context_length)) {
        return fail(error, "sequence exceeds context_length");
    }

    const std::int32_t next = argmax(logits, vocab);
    if (!save_state(*state, scratch)) return fail(error, "cannot snapshot state");
    std::vector<float> draft(static_cast<std::size_t>(vocab));
    if (!mtp_decode(next, state, draft.data(), error)) return false;
    const std::int32_t drafted = argmax(draft.data(), vocab);

    std::vector<float> verify(static_cast<std::size_t>(2) * vocab);
    const std::int32_t pair[2] = {next, drafted};
    if (!forward_all_logits(pair, 2, state, verify.data(), error)) return false;
    const std::int32_t main_first = argmax(verify.data(), vocab);
    tokens[0] = next;
    if (main_first != drafted) {
        // The verification forward consumed the wrong token at position L+1,
        // so rewind and replay the main model's own pair.
        if (!restore_state(state, *scratch)) {
            return fail(error, "cannot restore state");
        }
        const std::int32_t replay_pair[2] = {next, main_first};
        tokens[1] = main_first;
        *accepted = false;
        return forward(replay_pair, 2, state, next_logits, error);
    }
    tokens[1] = drafted;
    *accepted = true;
    for (int i = 0; i < vocab; ++i) next_logits[i] = verify[vocab + i];
    return true;
}

bool Model::lm_head(const float* normed, float* logits, std::string* error) const {
    if (!kernel::linear(output_.data, output_.type, normed,
                        static_cast<int>(config_.vocab_size),
                        static_cast<int>(config_.embedding_length), logits)) {
        return fail(error, "lm_head linear failed");
    }
    return true;
}

bool Model::decode(std::int32_t token, ModelState* state, float* logits,
                   std::string* error) const {
    return forward(&token, 1, state, logits, error);
}

bool Model::mtp_decode(std::int32_t token, ModelState* state, float* logits,
                       std::string* error) const {
    if (!mtp_) return fail(error, "MTP weights are not loaded");
    if (state == nullptr || logits == nullptr) {
        return fail(error, "invalid state or logits");
    }
    const int hidden = static_cast<int>(config_.embedding_length);
    const int vocab = static_cast<int>(config_.vocab_size);
    const int context = static_cast<int>(config_.context_length);
    if (token < 0 || token >= vocab) {
        return fail(error, "token out of range: " + std::to_string(token));
    }
    if (state->last_hidden.size() != static_cast<std::size_t>(hidden) ||
        state->last_hidden_position != state->length - 1) {
        return fail(error, "MTP needs the hidden state of the last token");
    }
    if (state->length >= context) {
        return fail(error, "sequence exceeds context_length");
    }
    if (state->mtp_length >= context) return fail(error, "MTP cache is full");

    std::vector<float> embedding(static_cast<std::size_t>(hidden));
    std::vector<float> concat(static_cast<std::size_t>(2) * hidden);
    std::vector<float> cur(static_cast<std::size_t>(hidden));
    std::vector<float> scratch(static_cast<std::size_t>(hidden));
    if (!kernel::embedding_lookup(embedding_.data, embedding_.type, token, hidden,
                                  embedding.data())) {
        return fail(error, "MTP embedding lookup failed");
    }
    // embedding-first concat, each half normalized by its own nextn norm.
    kernel::rms_norm(embedding.data(), mtp_->enorm.data(), hidden, config_.rms_epsilon,
                     concat.data());
    kernel::rms_norm(state->last_hidden.data(), mtp_->hnorm.data(), hidden,
                     config_.rms_epsilon, concat.data() + hidden);
    if (!kernel::linear(mtp_->eh_proj.data, mtp_->eh_proj.type, concat.data(), hidden,
                        2 * hidden, cur.data())) {
        return fail(error, "MTP eh_proj linear failed");
    }
    run_layer(config_, mtp_->block, cur.data(), 1, state->mtp_length, state->mtp,
              scratch.data(), cur.data(), state->length);
    kernel::rms_norm(cur.data(), mtp_->shared_head_norm.data(), hidden,
                     config_.rms_epsilon, embedding.data());
    if (!lm_head(embedding.data(), logits, error)) return false;
    ++state->mtp_length;
    return true;
}
}  // namespace instinct::models::qwen38
