#include "frontend/generate.h"

#include "gguf_fixture.h"
#include "qwen38_fixture.h"

#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::frontend::GenerateRequest;
using instinct::frontend::generate;
using instinct::loader::MappedFile;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::Model;
using instinct::test::TempFile;
using instinct::test::TensorSpec;
using instinct::test::make_file;
using instinct::test::qwen38_metadata;
using instinct::test::tiny_config;
using instinct::test::tiny_model_specs;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

int argmax(const std::vector<float>& logits) {
    const auto best = std::max_element(logits.begin(), logits.end());
    return static_cast<int>(best - logits.begin());
}

void check_greedy_decode_oracle(const Model& model, const Config& config) {
    const std::int32_t prompt[2] = {1, 2};
    const GenerateRequest request{prompt, 2, 4, -1, {0.0f, 0, 1.0f, 7}};
    std::string error;
    const auto result = generate(model, request, &error);
    CHECK(result.has_value());
    CHECK(result->tokens.size() == 4);
    CHECK(result->logprobs.size() == 4);
    CHECK(!result->hit_eos);
    for (const float logprob : result->logprobs) CHECK(logprob == 0.0f);

    // Each generated token must equal argmax(stateless forward(prompt + prefix)).
    // This exercises the decode path against the prefill path step by step.
    std::vector<std::int32_t> prefix(prompt, prompt + 2);
    for (const std::int32_t token : result->tokens) {
        std::vector<float> logits(config.vocab_size);
        CHECK(model.forward(prefix.data(), static_cast<int>(prefix.size()), logits.data(),
                            &error));
        CHECK(token == argmax(logits));
        prefix.push_back(token);
    }

    // EOS stops at its first occurrence and is included in the result.
    const std::int32_t eos = result->tokens[1];
    const auto first_eos = std::find(result->tokens.begin(), result->tokens.end(), eos);
    const std::vector<std::int32_t> expected(result->tokens.begin(), first_eos + 1);
    const GenerateRequest eos_request{prompt, 2, 5, eos, {0.0f, 0, 1.0f, 7}};
    const auto eos_result = generate(model, eos_request, &error);
    CHECK(eos_result.has_value());
    CHECK(eos_result->tokens == expected);
    CHECK(eos_result->logprobs.size() == expected.size());
    CHECK(eos_result->hit_eos);
}

void check_sampling(const Model& model) {
    const std::int32_t prompt[2] = {1, 2};
    const GenerateRequest request{prompt, 2, 3, -1, {1.0f, 0, 1.0f, 7}};
    std::string error;
    const auto result = generate(model, request, &error);
    CHECK(result.has_value());
    CHECK(result->tokens.size() == 3);
    CHECK(result->logprobs.size() == 3);
    for (const float logprob : result->logprobs) CHECK(std::isfinite(logprob));

    const auto again = generate(model, request, &error);
    CHECK(again.has_value());
    CHECK(again->tokens == result->tokens);
    CHECK(again->logprobs == result->logprobs);
}

void check_errors(const Model& model, const Config& config) {
    const std::int32_t prompt[2] = {1, 2};
    const GenerateRequest valid{prompt, 2, 1, -1, {1.0f, 0, 1.0f, 0}};
    std::string error;

    CHECK(!generate(model, GenerateRequest{nullptr, 2, 1, -1, {1.0f, 0, 1.0f, 0}}, &error));
    CHECK(!generate(model, GenerateRequest{prompt, 0, 1, -1, {1.0f, 0, 1.0f, 0}}, &error));
    CHECK(!generate(model, GenerateRequest{prompt, 2, 0, -1, {1.0f, 0, 1.0f, 0}}, &error));
    CHECK(!generate(model, GenerateRequest{prompt, 2, 1, -1, {-1.0f, 0, 1.0f, 0}}, &error));
    CHECK(error.find("temperature") != std::string::npos);

    const std::int32_t bad_prompt[2] = {1, static_cast<std::int32_t>(config.vocab_size)};
    CHECK(!generate(model, GenerateRequest{bad_prompt, 2, 1, -1, {1.0f, 0, 1.0f, 0}},
                    &error));
    CHECK(error.find("out of range") != std::string::npos);

    CHECK(generate(model, valid, &error).has_value());
}
}  // namespace

int main() {
    try {
        const Config config = tiny_config();
        const std::vector<TensorSpec> specs = tiny_model_specs(config);
        TempFile temp(make_file(specs, qwen38_metadata(config)));
        const auto gguf = instinct::loader::parse_gguf(temp.path);
        CHECK(gguf.has_value());
        MappedFile file(temp.path);

        std::string error;
        auto model = Model::load(*gguf, file, &error);
        CHECK(model.has_value());
        check_greedy_decode_oracle(*model, config);
        check_sampling(*model);
        check_errors(*model, config);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "generate tests passed\n";
}
