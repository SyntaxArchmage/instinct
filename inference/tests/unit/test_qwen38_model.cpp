#include "qwen3.8-27b/model.h"

#include "gguf_fixture.h"
#include "qwen38_fixture.h"

#include "kernel/dequant.h"
#include "kernel/ops.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using instinct::loader::GgufError;
using instinct::loader::MappedFile;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::FullAttentionState;
using instinct::models::qwen38::Model;
using instinct::models::qwen38::ModelSnapshot;
using instinct::models::qwen38::ModelState;
using instinct::models::qwen38::MtpWeights;
using instinct::models::qwen38::bind_mtp;
using instinct::test::TempFile;
using instinct::test::TensorSpec;
using instinct::test::add;
using instinct::test::add_f32;
using instinct::test::erase_spec;
using instinct::test::make_file;
using instinct::test::q4_0_data;
using instinct::test::qwen38_metadata;
using instinct::test::tiny_config;
using instinct::test::tiny_model_specs;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)
using instinct::test::argmax;

std::vector<TensorSpec> make_specs(const Config& config) {
    return tiny_model_specs(config);
}

void check_forward(const Model& model, const Config& config) {
    const std::int32_t tokens[2] = {1, 2};
    std::vector<float> logits(config.vocab_size);
    std::string error;
    CHECK(model.forward(tokens, 2, logits.data(), &error));
    for (const float value : logits) CHECK(std::isfinite(value));

    std::vector<float> again(logits.size());
    CHECK(model.forward(tokens, 2, again.data(), &error));
    CHECK(again == logits);

    const std::int32_t bad_tokens[2] = {0, static_cast<std::int32_t>(config.vocab_size)};
    CHECK(!model.forward(bad_tokens, 2, logits.data(), &error));
    CHECK(error.find("out of range") != std::string::npos);
    CHECK(!model.forward(nullptr, 2, logits.data(), &error));

    std::vector<std::int32_t> too_long(config.context_length + 1, 0);
    CHECK(!model.forward(too_long.data(), static_cast<int>(too_long.size()), logits.data(),
                         &error));
    CHECK(error.find("context") != std::string::npos);
}

void check_decode(const Model& model, const Config& config) {
    const std::int32_t tokens[3] = {1, 2, 3};
    std::vector<float> full(config.vocab_size);
    std::string error;
    CHECK(model.forward(tokens, 3, full.data(), &error));

    auto state = model.new_state();
    std::vector<float> stepped(config.vocab_size);
    CHECK(model.forward(tokens, 2, &state, stepped.data(), &error));
    CHECK(model.decode(tokens[2], &state, stepped.data(), &error));
    CHECK(stepped == full);

    auto one_by_one = model.new_state();
    std::vector<float> step_logits(config.vocab_size);
    for (int t = 0; t < 3; ++t) {
        CHECK(model.decode(tokens[t], &one_by_one, step_logits.data(), &error));
    }
    CHECK(step_logits == full);

    // Chunked prefill with q_len > 1 and past > 0; the intermediate chunk skips
    // the lm_head by passing logits == nullptr.
    const std::int32_t four[4] = {1, 2, 3, 4};
    std::vector<float> full4(config.vocab_size);
    CHECK(model.forward(four, 4, full4.data(), &error));
    auto chunked = model.new_state();
    CHECK(model.forward(four, 2, &chunked, nullptr, &error));
    std::vector<float> tail(config.vocab_size);
    CHECK(model.forward(four + 2, 2, &chunked, tail.data(), &error));
    CHECK(tail == full4);

    auto bad_state = model.new_state();
    bad_state.layers.pop_back();
    CHECK(!model.decode(tokens[0], &bad_state, step_logits.data(), &error));
    CHECK(error.find("state") != std::string::npos);

    auto negative_state = model.new_state();
    negative_state.length = -1;
    CHECK(!model.decode(tokens[0], &negative_state, step_logits.data(), &error));
    CHECK(error.find("negative") != std::string::npos);

    CHECK(!model.decode(tokens[0], nullptr, step_logits.data(), &error));
    CHECK(error.find("state") != std::string::npos);

    auto long_state = model.new_state();
    long_state.length = static_cast<int>(config.context_length);
    CHECK(!model.decode(tokens[0], &long_state, step_logits.data(), &error));
    CHECK(error.find("context") != std::string::npos);
}

void expect_load_error(const std::vector<TensorSpec>& specs, const Config& config,
                       const std::string& needle) {
    TempFile temp(make_file(specs, qwen38_metadata(config)));
    GgufError parse_error;
    const auto gguf = instinct::loader::parse_gguf(temp.path, &parse_error);
    if (!gguf) throw std::runtime_error("fixture parse failed: " + parse_error.message);
    MappedFile file(temp.path);
    std::string error;
    CHECK(!Model::load(*gguf, file, &error).has_value());
    CHECK(error.find(needle) != std::string::npos);
}

// Mirrors the MTP glue through the constituent kernels: embed(token) and h get
// their own RMSNorm, concatenate embedding-first, project, run one full-attention
// block, then the shared head. This pins the wiring and weight pairing, not the
// numerics; the real-model draft match covers the h_nextn capture point.
std::vector<float> mtp_reference(const Config& config, const MtpWeights& mtp,
                                 const void* embedding, std::int32_t embedding_type,
                                 const void* head, std::int32_t head_type,
                                 const std::vector<float>& hidden, std::int32_t token,
                                 int position, FullAttentionState& attention_state,
                                 int past) {
    const int width = static_cast<int>(config.embedding_length);
    const int vocab = static_cast<int>(config.vocab_size);
    std::vector<float> e(width);
    std::vector<float> e_norm(width);
    std::vector<float> h_norm(width);
    std::vector<float> concat(2 * width);
    std::vector<float> cur(width);
    std::vector<float> scratch(width);
    std::vector<float> normed(width);
    CHECK(instinct::kernel::embedding_lookup(embedding, embedding_type, token, width,
                                             e.data()));
    instinct::kernel::rms_norm(e.data(), mtp.enorm.data(), width, config.rms_epsilon,
                               e_norm.data());
    instinct::kernel::rms_norm(hidden.data(), mtp.hnorm.data(), width,
                               config.rms_epsilon, h_norm.data());
    std::copy(e_norm.begin(), e_norm.end(), concat.begin());
    std::copy(h_norm.begin(), h_norm.end(), concat.begin() + width);
    CHECK(instinct::kernel::linear(mtp.eh_proj.data, mtp.eh_proj.type, concat.data(),
                                   width, 2 * width, cur.data()));
    instinct::models::qwen38::full_attention_block(config, mtp.block.attention_view(),
                                                   cur.data(), 1, past, attention_state,
                                                   scratch.data(), position);
    instinct::models::qwen38::swiglu_mlp_block(config, mtp.block.mlp_view(),
                                               scratch.data(), 1, cur.data());
    instinct::kernel::rms_norm(cur.data(), mtp.shared_head_norm.data(), width,
                               config.rms_epsilon, normed.data());
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    CHECK(instinct::kernel::linear(head, head_type, normed.data(), vocab, width,
                                   logits.data()));
    return logits;
}

// Test-side replay of the main graph over the prompt to get h_nextn without
// going through Model::run, so the capture point (after output_norm) is checked.
std::vector<float> reference_h_nextn(const Config& config,
                                     const instinct::loader::GgufModel& gguf,
                                     const MappedFile& file,
                                     const std::vector<std::int32_t>& tokens) {
    const int hidden = static_cast<int>(config.embedding_length);
    const std::size_t count = tokens.size();
    const auto* embedding_tensor = gguf.find_tensor("token_embd.weight");
    CHECK(embedding_tensor != nullptr);
    const auto embedding = instinct::loader::tensor_data(gguf, *embedding_tensor, file);
    CHECK(embedding.has_value());
    std::vector<float> current(count * static_cast<std::size_t>(hidden));
    std::vector<float> scratch(current.size());
    for (std::size_t t = 0; t < count; ++t) {
        CHECK(instinct::kernel::embedding_lookup(
            embedding->data, embedding_tensor->type, tokens[t], hidden,
            current.data() + t * static_cast<std::size_t>(hidden)));
    }
    const std::uint32_t layers = instinct::models::qwen38::main_layer_count(config);
    std::vector<instinct::models::qwen38::LayerState> states(layers);
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        std::string error;
        const auto weights =
            instinct::models::qwen38::bind_block(gguf, file, config, layer, &error);
        CHECK(weights.has_value());
        instinct::models::qwen38::run_layer(config, *weights, current.data(),
                                           static_cast<int>(count), 0, states[layer],
                                           scratch.data(), current.data());
    }
    const auto* norm_tensor = gguf.find_tensor("output_norm.weight");
    CHECK(norm_tensor != nullptr);
    const auto norm_data = instinct::loader::tensor_data(gguf, *norm_tensor, file);
    CHECK(norm_data.has_value());
    std::vector<float> norm(static_cast<std::size_t>(hidden));
    CHECK(instinct::kernel::dequantize(norm_tensor->type, norm_data->data, norm.size(),
                                       norm.data()));
    std::vector<float> result(static_cast<std::size_t>(hidden));
    instinct::kernel::rms_norm(
        current.data() + (count - 1) * static_cast<std::size_t>(hidden), norm.data(),
        hidden, config.rms_epsilon, result.data());
    return result;
}

void check_clone(const Model& model, const Config& config) {
    const std::int32_t prompt[3] = {1, 2, 3};
    std::string error;
    std::vector<float> prefill(config.vocab_size);
    auto source = model.new_state();
    CHECK(model.forward(prompt, 3, &source, prefill.data(), &error));

    auto clone = model.new_state();
    CHECK(model.clone_state(source, &clone));
    CHECK(clone.length == source.length);
    CHECK(clone.mtp_length == source.mtp_length);

    // Decoding the same token from the source and the clone must be identical.
    std::vector<float> from_source(config.vocab_size);
    std::vector<float> from_clone(config.vocab_size);
    CHECK(model.decode(4, &source, from_source.data(), &error));
    CHECK(model.decode(4, &clone, from_clone.data(), &error));
    CHECK(from_source == from_clone);

    // A destination that did not come from new_state() is rejected.
    ModelState empty;
    CHECK(!model.clone_state(source, &empty));
    CHECK(!model.clone_state(source, nullptr));
}

void check_mtp_forward(const Model& model, const Config& config,
                       const instinct::loader::GgufModel& gguf,
                       const MappedFile& file) {
    std::string error;
    const auto mtp = bind_mtp(gguf, file, config, &error);
    CHECK(mtp.has_value());
    const auto* embedding_tensor = gguf.find_tensor("token_embd.weight");
    const auto* head_tensor = gguf.find_tensor("output.weight");
    CHECK(embedding_tensor != nullptr && head_tensor != nullptr);
    const auto embedding = instinct::loader::tensor_data(gguf, *embedding_tensor, file);
    const auto head = instinct::loader::tensor_data(gguf, *head_tensor, file);
    CHECK(embedding.has_value() && head.has_value());

    const std::int32_t prompt[3] = {1, 2, 3};
    std::vector<float> logits(config.vocab_size);
    auto state = model.new_state();
    CHECK(model.forward(prompt, 3, &state, logits.data(), &error));
    CHECK(state.last_hidden == reference_h_nextn(config, gguf, file, {1, 2, 3}));
    CHECK(state.last_hidden_position == state.length - 1);

    FullAttentionState reference_state;
    std::vector<float> actual(config.vocab_size);
    const std::int32_t first = argmax(logits);
    CHECK(model.mtp_decode(first, &state, actual.data(), &error));
    CHECK(state.mtp_length == 1);
    CHECK(state.length == 3);  // drafting leaves the main sequence alone
    std::vector<float> expected =
        mtp_reference(config, *mtp, embedding->data, embedding_tensor->type, head->data,
                      head_tensor->type, state.last_hidden, first, state.length,
                      reference_state, 0);
    CHECK(actual == expected);

    std::vector<float> next_logits(config.vocab_size);
    CHECK(model.decode(first, &state, next_logits.data(), &error));
    const std::int32_t second = argmax(next_logits);
    CHECK(model.mtp_decode(second, &state, actual.data(), &error));
    CHECK(state.mtp_length == 2);
    expected = mtp_reference(config, *mtp, embedding->data, embedding_tensor->type,
                             head->data, head_tensor->type, state.last_hidden, second,
                             state.length, reference_state, 1);
    CHECK(actual == expected);
}

void check_restore_replay(const Model& model, ModelState& state,
                          const std::vector<float>& logits) {
    std::string error;
    ModelSnapshot snapshot;
    CHECK(model.save_state(state, &snapshot));
    std::vector<float> replayed(logits.size());
    const std::int32_t token = argmax(logits);
    CHECK(model.decode(token, &state, replayed.data(), &error));
    CHECK(model.restore_state(&state, snapshot));
    std::vector<float> again(logits.size());
    CHECK(model.decode(token, &state, again.data(), &error));
    CHECK(again == replayed);
}

void check_state_snapshot(const Model& model, const Config& config) {
    std::string error;
    const std::int32_t prompt[3] = {1, 2, 3};
    std::vector<float> logits(config.vocab_size);
    auto state = model.new_state();
    CHECK(model.forward(prompt, 3, &state, logits.data(), &error));
    ModelSnapshot snapshot;
    CHECK(model.save_state(state, &snapshot));

    // Advance two tokens with a draft before and after, then replay from the
    // snapshot. The first draft after restore also checks last_hidden recovery.
    const std::int32_t a = argmax(logits);
    std::vector<float> first(config.vocab_size);
    std::vector<float> second(config.vocab_size);
    std::vector<float> draft_first(config.vocab_size);
    std::vector<float> draft_second(config.vocab_size);
    CHECK(model.mtp_decode(a, &state, draft_first.data(), &error));
    CHECK(model.decode(a, &state, first.data(), &error));
    const std::int32_t b = argmax(first);
    CHECK(model.decode(b, &state, second.data(), &error));
    CHECK(model.mtp_decode(argmax(second), &state, draft_second.data(), &error));

    CHECK(model.restore_state(&state, snapshot));
    std::vector<float> first_again(config.vocab_size);
    std::vector<float> second_again(config.vocab_size);
    std::vector<float> draft_first_again(config.vocab_size);
    std::vector<float> draft_second_again(config.vocab_size);
    CHECK(model.mtp_decode(a, &state, draft_first_again.data(), &error));
    CHECK(draft_first_again == draft_first);
    CHECK(model.decode(a, &state, first_again.data(), &error));
    CHECK(first_again == first);
    CHECK(model.decode(b, &state, second_again.data(), &error));
    CHECK(second_again == second);
    CHECK(model.mtp_decode(argmax(second_again), &state, draft_second_again.data(),
                           &error));
    CHECK(draft_second_again == draft_second);

    ModelSnapshot ahead;
    CHECK(model.save_state(state, &ahead));
    ahead.length = state.length + 1;
    CHECK(!model.restore_state(&state, ahead));
    ModelSnapshot wrong = ahead;
    wrong.gdn.pop_back();
    CHECK(!model.restore_state(&state, wrong));
}

int check_speculative_step(const Model& model, const std::int32_t* prompt,
                           int prompt_len, int tokens, const char* label) {
    std::string error;
    const int vocab = static_cast<int>(model.config().vocab_size);
    auto plain_state = model.new_state();
    std::vector<float> plain_logits(vocab);
    CHECK(model.forward(prompt, prompt_len, &plain_state, plain_logits.data(), &error));
    std::vector<std::int32_t> plain;
    for (int i = 0; i < tokens; ++i) {
        const std::int32_t token = argmax(plain_logits);
        plain.push_back(token);
        CHECK(model.decode(token, &plain_state, plain_logits.data(), &error));
    }

    auto spec_state = model.new_state();
    ModelSnapshot spec_scratch;
    std::vector<float> spec_logits(vocab);
    CHECK(model.forward(prompt, prompt_len, &spec_state, spec_logits.data(), &error));
    std::vector<std::int32_t> spec;
    int accepted = 0;
    for (int step = 0; step < tokens / 2; ++step) {
        std::int32_t pair[2];
        bool hit = false;
        CHECK(model.speculative_step(spec_logits.data(), &spec_state, &spec_scratch,
                                     spec_logits.data(), pair, &hit, &error));
        spec.push_back(pair[0]);
        spec.push_back(pair[1]);
        accepted += hit;
    }
    CHECK(spec == plain);
    // The state after the speculative steps must match plain decoding exactly.
    CHECK(spec_logits == plain_logits);
    std::printf("%s speculative step: accepted %d/%d drafts\n", label, accepted,
                tokens / 2);
    return accepted;
}

void check_load_errors(const Config& config) {
    const std::uint64_t hidden = config.embedding_length;
    const std::uint64_t vocab = config.vocab_size;
    {
        std::vector<TensorSpec> specs;
        add(specs, "token_embd.weight", {hidden, vocab}, 2, q4_0_data(hidden * vocab));
        add_f32(specs, "output_norm.weight", {hidden}, 7, 3);
        expect_load_error(specs, config, "output.weight");
    }
    {
        std::vector<TensorSpec> specs;
        add(specs, "token_embd.weight", {hidden, 32}, 2, q4_0_data(hidden * 32));
        add_f32(specs, "output_norm.weight", {hidden}, 7, 3);
        add(specs, "output.weight", {hidden, vocab}, 2, q4_0_data(hidden * vocab));
        expect_load_error(specs, config, "token_embd.weight");
    }
    {
        std::vector<TensorSpec> specs = make_specs(config);
        erase_spec(specs, "blk.0.ffn_down.weight");
        expect_load_error(specs, config, "blk.0.ffn_down.weight");
    }
}

// Replace every quantized tensor with its exact f32 dequantization; the logits
// must stay bitwise identical. This pins the embedding, all block matrix views,
// the lm_head and the per-block accumulation order end to end.
void check_f32_weights(const Model& quantized, const Config& config) {
    std::vector<TensorSpec> specs = make_specs(config);
    for (TensorSpec& spec : specs) {
        if (spec.type != instinct::test::kQ4_0) continue;
        const std::uint64_t elements = instinct::test::elements_of(spec.dims);
        std::vector<float> values(static_cast<std::size_t>(elements));
        CHECK(instinct::kernel::dequantize(spec.type, spec.data.data(), values.size(),
                                           values.data()));
        instinct::test::Bytes data;
        data.reserve(values.size() * sizeof(float));
        for (const float value : values) instinct::test::f32(data, value);
        spec.type = instinct::kernel::kTypeF32;
        spec.data = std::move(data);
    }

    TempFile temp(make_file(specs, qwen38_metadata(config)));
    const auto gguf = instinct::loader::parse_gguf(temp.path);
    CHECK(gguf.has_value());
    MappedFile file(temp.path);
    std::string error;
    auto f32_model = Model::load(*gguf, file, &error);
    CHECK(f32_model.has_value());

    const std::int32_t tokens[2] = {1, 2};
    std::vector<float> quantized_logits(config.vocab_size);
    std::vector<float> f32_logits(config.vocab_size);
    CHECK(quantized.forward(tokens, 2, quantized_logits.data(), &error));
    CHECK(f32_model->forward(tokens, 2, f32_logits.data(), &error));
    CHECK(f32_logits == quantized_logits);
}

void check_real_model() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    if (path == nullptr) {
        std::cout << "real model forward skipped (set INSTINCT_TEST_MODEL)\n";
        return;
    }
    GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path), &gguf_error);
    CHECK(gguf.has_value());
    MappedFile file{std::filesystem::path(path)};
    std::string error;
    auto model = Model::load(*gguf, file, &error);
    CHECK(model.has_value());

    const std::int32_t token = 0;
    std::vector<float> logits(model->config().vocab_size);
    auto state = model->new_state();
    CHECK(model->forward(&token, 1, &state, logits.data(), &error));
    const std::int32_t next = 1;
    CHECK(model->decode(next, &state, logits.data(), &error));
    bool any_nonzero = false;
    for (const float value : logits) {
        CHECK(std::isfinite(value));
        any_nonzero = any_nonzero || value != 0.0f;
    }
    CHECK(any_nonzero);

    // MTP draft sanity: draft one token, then let the main model produce the
    // actual next token and count matches. The rate depends on the prompt; a
    // zero count means the draft head is wired wrong.
    if (model->config().nextn_predict_layers == 1) {
        std::vector<float> draft(model->config().vocab_size);
        std::vector<float> verify(model->config().vocab_size);
        int matched = 0;
        for (int step = 0; step < 8; ++step) {
            const std::int32_t next_token = argmax(logits);
            CHECK(model->mtp_decode(next_token, &state, draft.data(), &error));
            const std::int32_t draft_token = argmax(draft);
            CHECK(model->decode(next_token, &state, verify.data(), &error));
            matched += draft_token == argmax(verify);
            logits = verify;
        }
        std::cout << "real MTP draft matched " << matched << "/8 greedy tokens\n";
        CHECK(matched > 0);
    }

    // Snapshot/restore replay must be bitwise exact on the real weights too.
    check_restore_replay(*model, state, logits);
    std::cout << "real model snapshot restore passed\n";

    // Greedy speculative decoding must match plain greedy over the same prompt.
    if (model->has_draft_head()) {
        const std::int32_t spec_prompt[3] = {1000, 1001, 1002};
        const int accepted = check_speculative_step(*model, spec_prompt, 3, 8, "real");
        CHECK(accepted > 0);
    }
    std::cout << "real model forward passed (" << logits.size() << " logits)\n";
}
}  // namespace

int main() {
    try {
        const Config config = tiny_config();
        const std::vector<TensorSpec> specs = make_specs(config);
        TempFile temp(make_file(specs, qwen38_metadata(config)));
        const auto gguf = instinct::loader::parse_gguf(temp.path);
        CHECK(gguf.has_value());
        MappedFile file(temp.path);

        std::string error;
        auto model = Model::load(*gguf, file, &error);
        CHECK(model.has_value());
        CHECK(model->config().vocab_size == config.vocab_size);
        check_forward(*model, config);
        check_decode(*model, config);
        check_clone(*model, config);
        check_mtp_forward(*model, config, *gguf, file);
        check_state_snapshot(*model, config);
        const std::int32_t spec_prompt[3] = {1, 2, 3};
        (void)check_speculative_step(*model, spec_prompt, 3, 8, "synthetic");
        check_load_errors(config);
        check_f32_weights(*model, config);
        check_real_model();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "qwen38 model tests passed\n";
}
