#include "qwen3.8-27b/model.h"

#include "gguf_fixture.h"
#include "qwen38_fixture.h"

#include "loader/file.h"
#include "loader/gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::loader::GgufError;
using instinct::loader::MappedFile;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::Model;
using instinct::models::qwen38::main_layer_count;
using instinct::test::TempFile;
using instinct::test::TensorSpec;
using instinct::test::add;
using instinct::test::add_f32;
using instinct::test::add_layer;
using instinct::test::add_model_tensors;
using instinct::test::erase_spec;
using instinct::test::make_file;
using instinct::test::q4_0_data;
using instinct::test::qwen38_metadata;
using instinct::test::tiny_config;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

std::vector<TensorSpec> make_specs(const Config& config) {
    std::vector<TensorSpec> specs;
    add_model_tensors(specs, config);
    const std::uint32_t main_layers = main_layer_count(config);
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        add_layer(specs, config, layer, static_cast<int>(layer) * 13);
    }
    return specs;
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
    const auto gguf = instinct::loader::parse_gguf(temp.path);
    CHECK(gguf.has_value());
    MappedFile file(temp.path);
    std::string error;
    CHECK(!Model::load(*gguf, file, &error).has_value());
    CHECK(error.find(needle) != std::string::npos);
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
        check_load_errors(config);
        check_real_model();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "qwen38 model tests passed\n";
}
