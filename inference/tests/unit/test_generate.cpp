#include "frontend/generate.h"

#include "gguf_fixture.h"
#include "qwen38_fixture.h"

#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/model.h"

#include <algorithm>
#include <unordered_map>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::frontend::FinishReason;
using instinct::frontend::GenerateRequest;
using instinct::frontend::generate;
using instinct::frontend::generate_samples;
using instinct::frontend::generate_stream;
using instinct::frontend::SamplingParams;
using instinct::frontend::Session;
using instinct::frontend::StepResult;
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
using instinct::test::argmax;

void check_greedy_decode_oracle(const Model& model, const Config& config) {
    const std::int32_t prompt[2] = {1, 2};
    const GenerateRequest request{prompt, 2, 4, -1, {0.0f, 0, 1.0f, 7}};
    std::string error;
    const auto result = generate(model, request, &error);
    CHECK(result.has_value());
    CHECK(result->tokens.size() == 4);
    CHECK(result->logprobs.size() == 4);
    CHECK(result->finish_reason == FinishReason::MaxTokens);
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
    CHECK(eos_result->finish_reason == FinishReason::Eos);

    // Logit bias reaches the sampler through SamplingParams -> SamplerConfig:
    // force a token that is not the stateless argmax.
    std::vector<float> base_logits(config.vocab_size);
    CHECK(model.forward(prompt, 2, base_logits.data(), &error));
    const std::int32_t best = argmax(base_logits);
    const std::int32_t forced =
        static_cast<std::int32_t>((best + 1) % config.vocab_size);
    const float max_logit = base_logits[best];
    SamplingParams biased_sampling = instinct::frontend::kGreedySampling;
    biased_sampling.logit_bias = {{forced, max_logit - base_logits[forced] + 1.0f}};
    const GenerateRequest biased_request{prompt, 2, 1, -1, biased_sampling};
    const auto biased_result = generate(model, biased_request, &error);
    CHECK(biased_result.has_value());
    CHECK(biased_result->tokens == std::vector<std::int32_t>({forced}));
}

struct FailingModel {
    struct State {};
    Config config() const {
        Config config;
        config.vocab_size = 4;
        return config;
    }
    State new_state() const { return {}; }
    bool forward(const std::int32_t*, int, State*, float*, std::string* error) const {
        if (error != nullptr) *error = "forward failed";
        return false;
    }
    bool decode(std::int32_t, State*, float*, std::string* error) const {
        if (error != nullptr) *error = "decode failed";
        return false;
    }
};

// Wraps the host Model with an ids-only decode tail (the trait Session looks
// for). Every call is counted so the test can tell which entry ran: a plain
// greedy session must take decode_argmax() and never decode()'s host-logits
// path, while sampled, penalized and logit-biased sessions must keep decode().
struct ArgmaxModel {
    using State = instinct::models::qwen38::ModelState;

    const Model* model = nullptr;
    mutable int argmax_calls = 0;
    mutable int logits_calls = 0;
    mutable bool non_finite = false;

    const Config& config() const { return model->config(); }
    State new_state() const { return model->new_state(); }
    bool forward(const std::int32_t* tokens, int seq, State* state, float* logits,
                 std::string* error) const {
        return model->forward(tokens, seq, state, logits, error);
    }
    bool decode(std::int32_t token, State* state, float* logits,
                std::string* error) const {
        ++logits_calls;
        return model->decode(token, state, logits, error);
    }
    bool decode_argmax(std::int32_t token, State* state, std::int32_t* id,
                       std::string* error) const {
        ++argmax_calls;
        if (non_finite) {
            *id = -1;  // the device argmax's non-finite row marker
            return true;
        }
        std::vector<float> logits(static_cast<std::size_t>(config().vocab_size));
        if (!model->decode(token, state, logits.data(), error)) return false;
        *id = instinct::test::argmax(logits);
        return true;
    }
};

// The serial greedy decode tail: a greedy Session takes ModelT::decode_argmax()
// instead of decode()'s host-logits path, and still produces the same token
// stream. The boundaries match Sampler::greedy(): sampled, penalized and
// logit-biased sessions keep decode(), and a non-finite row (-1) fails the
// session instead of emitting a token.
void check_decode_argmax_tail(const Model& model) {
    const std::int32_t prompt[3] = {1, 2, 3};
    std::string error;
    const GenerateRequest greedy{prompt, 3, 4, -1,
                                 instinct::frontend::kGreedySampling};
    const auto reference = generate(model, greedy, &error);
    CHECK(reference.has_value());

    ArgmaxModel argmax{&model};
    Session<ArgmaxModel> session(argmax, 4, -1,
                                 instinct::frontend::kGreedySampling);
    CHECK(session.prefill(prompt, 3, true, &error));
    std::vector<std::int32_t> tokens;
    while (!session.finished()) {
        StepResult step;
        CHECK(session.step(&step, &error));
        tokens.push_back(step.token);
    }
    CHECK(tokens == reference->tokens);
    CHECK(session.position() == 6);  // the final token is not decoded
    CHECK(argmax.argmax_calls == 3);
    CHECK(argmax.logits_calls == 0);

    const auto count_for = [&](const SamplingParams& params) {
        argmax.argmax_calls = 0;
        argmax.logits_calls = 0;
        Session<ArgmaxModel> host(argmax, 4, -1, params);
        CHECK(host.prefill(prompt, 3, true, &error));
        while (!host.finished()) {
            StepResult step;
            CHECK(host.step(&step, &error));
        }
        return std::pair<int, int>{argmax.argmax_calls, argmax.logits_calls};
    };
    const auto sampled = count_for(SamplingParams{0.7f, 0, 1.0f, 5});
    CHECK(sampled == std::make_pair(0, 3));
    SamplingParams penalized = instinct::frontend::kGreedySampling;
    penalized.penalty_last_n = 4;
    penalized.penalty_repeat = 2.0f;
    CHECK(count_for(penalized) == std::make_pair(0, 3));
    SamplingParams biased = instinct::frontend::kGreedySampling;
    biased.logit_bias = {{0, 1.0f}};
    CHECK(count_for(biased) == std::make_pair(0, 3));

    // The non-finite marker fails the session in the same step's decode and
    // leaves the position at the prefill (the failed decode did not advance it).
    argmax.non_finite = true;
    Session<ArgmaxModel> bad(argmax, 4, -1, instinct::frontend::kGreedySampling);
    CHECK(bad.prefill(prompt, 3, true, &error));
    StepResult step;
    CHECK(!bad.step(&step, &error));
    CHECK(bad.failed());
    CHECK(bad.finished());
    CHECK(error.find("non-finite") != std::string::npos);
    CHECK(bad.position() == 3);

    static_assert(
        instinct::frontend::detail::has_decode_argmax<ArgmaxModel>::value);
    static_assert(!instinct::frontend::detail::has_decode_argmax<Model>::value);
}

void check_session_failure() {
    const FailingModel model;
    const std::int32_t prompt[1] = {0};
    std::string error;
    Session<FailingModel> session(model, 2, -1, {0.0f, 0, 1.0f, 0});
    CHECK(!session.prefill(prompt, 1, true, &error));
    CHECK(session.failed());
    CHECK(session.finished());
    CHECK(session.error() == "forward failed");
    CHECK(session.position() == 0);
}

void check_chunked_prefill(const Model& model, const Config& config) {
    // prefill_prompt() feeds the prompt in chunks; only the last chunk computes
    // logits, and the result must equal a single forward.
    const std::int32_t prompt[5] = {1, 2, 3, 4, 5};
    std::string error;
    std::vector<float> expected(config.vocab_size);
    CHECK(model.forward(prompt, 5, expected.data(), &error));

    // 3 splits 3+2; 5 is the single-batch path.
    for (const int chunk : {1, 2, 3, 5}) {
        Session<Model> session(model, 1, -1, instinct::frontend::kGreedySampling);
        CHECK(instinct::frontend::prefill_prompt(session, prompt, 5, chunk, &error));
        CHECK(session.logits() == expected);
        CHECK(session.position() == 5);
    }

    // generate() carries the same chunk size, so the whole serving path (not
    // just prefill) is chunk-invariant.
    const GenerateRequest chunked{prompt, 5, 4, -1, instinct::frontend::kGreedySampling, 1};
    const GenerateRequest whole{prompt, 5, 4, -1, instinct::frontend::kGreedySampling, 64};
    const auto chunked_result = generate(model, chunked, &error);
    const auto whole_result = generate(model, whole, &error);
    CHECK(chunked_result.has_value());
    CHECK(whole_result.has_value());
    CHECK(chunked_result->tokens == whole_result->tokens);

    Session<Model> bad(model, 1, -1, instinct::frontend::kGreedySampling);
    CHECK(!bad.prefill(nullptr, 1, true, &error));
}

// Repetition penalties must be reproducible against the stateless forward:
// recompute the penalized logits here from the prompt+prefix and check that
// every generated token is its argmax.
void check_penalized_decode_oracle(const Model& model, const Config& config) {
    const std::int32_t prompt[2] = {1, 2};
    instinct::frontend::SamplingParams sampling = instinct::frontend::kGreedySampling;
    sampling.penalty_last_n = 6;
    sampling.penalty_repeat = 1.4f;
    sampling.penalty_freq = 0.2f;
    sampling.penalty_present = 0.2f;
    const GenerateRequest request{prompt, 2, 6, -1, sampling};
    std::string error;
    const auto result = generate(model, request, &error);
    CHECK(result.has_value());
    CHECK(result->tokens.size() == 6);

    std::vector<std::int32_t> prefix(prompt, prompt + 2);
    for (const std::int32_t token : result->tokens) {
        std::vector<float> logits(config.vocab_size);
        CHECK(model.forward(prefix.data(), static_cast<int>(prefix.size()), logits.data(),
                            &error));
        // Same window the Session maintains: the last 6 tokens of prompt+generated.
        const int window = std::min<int>(6, static_cast<int>(prefix.size()));
        std::unordered_map<std::int32_t, int> counts;
        for (int i = static_cast<int>(prefix.size()) - window;
             i < static_cast<int>(prefix.size()); ++i) {
            ++counts[prefix[static_cast<std::size_t>(i)]];
        }
        for (const auto& [index, count] : counts) {
            float& value = logits[static_cast<std::size_t>(index)];
            value = value <= 0.0f ? value * sampling.penalty_repeat
                                  : value / sampling.penalty_repeat;
            value -= static_cast<float>(count) * sampling.penalty_freq +
                     sampling.penalty_present;
        }
        CHECK(token == argmax(logits));
        prefix.push_back(token);
    }

    // Without penalties the fixture repeats the same token forever, so a
    // working penalty must change the stream.
    const GenerateRequest plain{prompt, 2, 6, -1, instinct::frontend::kGreedySampling};
    const auto plain_result = generate(model, plain, &error);
    CHECK(plain_result.has_value());
    CHECK(plain_result->tokens != result->tokens);
}

void check_session(const Model& model) {
    const std::int32_t prompt[2] = {1, 2};
    const SamplingParams sampling{0.0f, 0, 1.0f, 7};
    const GenerateRequest request{prompt, 2, 4, -1, sampling};
    std::string error;
    const auto expected = generate(model, request, &error);
    CHECK(expected.has_value());

    Session<Model> session(model, 4, -1, sampling);
    CHECK(session.prefill(prompt, 1, false, &error));
    CHECK(session.prefill(prompt + 1, 1, true, &error));
    std::vector<std::int32_t> tokens;
    std::vector<float> logprobs;
    while (!session.finished()) {
        StepResult step;
        CHECK(session.step(&step, &error));
        tokens.push_back(step.token);
        logprobs.push_back(step.logprob);
    }
    CHECK(tokens == expected->tokens);
    CHECK(logprobs == expected->logprobs);
    CHECK(session.tokens() == tokens);
    CHECK(session.generated() == 4);
    CHECK(session.position() == 5);  // the final token is not decoded
    CHECK(session.finish_reason() == FinishReason::MaxTokens);

    StepResult step;
    CHECK(!session.step(&step, &error));
    CHECK(error.find("finished") != std::string::npos);
    CHECK(!session.prefill(prompt, 1, true, &error));

    const auto throws_on = [&](int max_new_tokens, const SamplingParams& params) {
        try {
            Session<Model> session(model, max_new_tokens, -1, params);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(throws_on(0, sampling));

    // Request parameters reach the runtime sampler through sampler_config().
    SamplingParams bad_min_p = sampling;
    bad_min_p.min_p = 1.5f;
    CHECK(throws_on(4, bad_min_p));
}

void check_samples(const Model& model) {
    const std::int32_t prompt[2] = {1, 2};
    std::string error;
    const GenerateRequest greedy{prompt, 2, 3, -1,
                                 instinct::frontend::kGreedySampling};
    // Temperature 0 would repeat one deterministic sample.
    CHECK(!generate_samples(model, greedy, 3, &error));
    CHECK(error.find("temperature") != std::string::npos);

    // A fixed seed reproduces the whole group; each sample advances the seed.
    instinct::frontend::SamplingParams sampling{1.0f, 0, 1.0f, 123};
    sampling.penalty_last_n = 4;
    sampling.penalty_repeat = 1.3f;
    const GenerateRequest varied{prompt, 2, 4, -1, sampling};
    const auto first = generate_samples(model, varied, 3, &error);
    const auto again = generate_samples(model, varied, 3, &error);
    CHECK(first.has_value() && again.has_value());
    CHECK(first->size() == 3 && again->size() == 3);
    for (std::size_t i = 0; i < first->size(); ++i) {
        CHECK((*first)[i].tokens == (*again)[i].tokens);
        CHECK((*first)[i].logprobs == (*again)[i].logprobs);
        CHECK((*first)[i].prefill_ns > 0);
        CHECK((*first)[i].decode_ns > 0);
    }

    // A prefilled source can be reused for the group without another prefill.
    instinct::frontend::PrefillOutcome outcome =
        instinct::frontend::PrefillOutcome::Failed;
    auto source = instinct::frontend::prefill_source(model, varied, &outcome,
                                                     &error);
    CHECK(outcome == instinct::frontend::PrefillOutcome::Complete);
    CHECK(source.has_value());
    const auto cached = generate_samples(model, varied, 3, &error, &*source);
    CHECK(cached.has_value());
    for (std::size_t i = 0; i < cached->size(); ++i) {
        CHECK((*cached)[i].tokens == (*first)[i].tokens);
    }
    GenerateRequest single_request = varied;
    single_request.sampling.seed = varied.sampling.seed;
    const auto single_cached =
        generate_samples(model, single_request, 1, &error, &*source);
    CHECK(single_cached.has_value());
    CHECK((*single_cached)[0].tokens == (*first)[0].tokens);
    // Shared-prefill sampling must equal a fresh generate() with the same seed:
    // the clone copies the KV/GDN state and replays the prompt penalty window.
    for (std::size_t i = 0; i < first->size(); ++i) {
        GenerateRequest fresh = varied;
        fresh.sampling.seed =
            varied.sampling.seed + static_cast<std::uint64_t>(i);
        const auto expected = generate(model, fresh, &error);
        CHECK(expected.has_value());
        CHECK((*first)[i].tokens == expected->tokens);
        CHECK((*first)[i].logprobs == expected->logprobs);
    }

    // EOS applies per sample; top_k=1 with temperature > 0 stays deterministic.
    const instinct::frontend::SamplingParams argmax{1.0f, 1, 1.0f, 5};
    const auto single = generate(model, GenerateRequest{prompt, 2, 1, -1, argmax},
                                 &error);
    CHECK(single.has_value());
    const GenerateRequest eos_request{prompt, 2, 5, single->tokens[0], argmax};
    const auto eos_group = generate_samples(model, eos_request, 2, &error);
    CHECK(eos_group.has_value());
    for (const auto& result : *eos_group) {
        CHECK(result.tokens.size() == 1);
        CHECK(result.finish_reason == FinishReason::Eos);
    }

    // The cancel predicate reaches every sample.
    GenerateRequest cancelled = varied;
    cancelled.cancel = [] { return true; };
    const auto cancelled_group = generate_samples(model, cancelled, 2, &error);
    CHECK(cancelled_group.has_value());
    for (const auto& result : *cancelled_group) {
        CHECK(result.finish_reason == FinishReason::Cancelled);
    }

    CHECK(!generate_samples(model, varied, 0, &error));
    CHECK(error.find("samples") != std::string::npos);
}

void check_prefix_reuse(const Model& model) {
    const std::int32_t prefix[2] = {1, 2};
    const std::int32_t prompt[3] = {1, 2, 3};
    std::string error;
    const GenerateRequest prefix_request{prefix, 2, 2, -1,
                                         instinct::frontend::kGreedySampling};
    instinct::frontend::PrefillOutcome outcome =
        instinct::frontend::PrefillOutcome::Failed;
    std::uint32_t fed = 0;
    auto source = instinct::frontend::prefill_source(model, prefix_request,
                                                     &outcome, &error, &fed);
    CHECK(outcome == instinct::frontend::PrefillOutcome::Complete);
    CHECK(source.has_value());
    // A source prefilled from scratch fed its whole prompt, which is what the
    // server adds to request.prompt_len - reused_tokens.
    CHECK(fed == 2);
    const GenerateRequest full_request{prompt, 3, 2, -1,
                                       instinct::frontend::kGreedySampling};
    const auto expected = generate(model, full_request, &error);
    CHECK(expected.has_value());
    CHECK(expected->prompt_fed == 3);
    // A strict prefix is adopted, not re-fed: only the suffix token was
    // forwarded, so a server reports prompt_n=1, cache_n=2.
    const auto reused = instinct::frontend::generate_from_prefilled(
        model, full_request, *source, &error);
    CHECK(reused.has_value());
    CHECK(reused->tokens == expected->tokens);
    CHECK(reused->logprobs == expected->logprobs);
    CHECK(reused->prompt_fed == 1);

    instinct::frontend::PrefillOutcome extended_outcome =
        instinct::frontend::PrefillOutcome::Failed;
    std::uint32_t extended_fed = 0;
    auto extended = instinct::frontend::prefill_from_prefix(
        model, full_request, *source, &extended_outcome, &error, &extended_fed);
    CHECK(extended_outcome == instinct::frontend::PrefillOutcome::Complete);
    CHECK(extended.has_value());
    CHECK(extended_fed == 1);
    const auto extended_result = instinct::frontend::generate_from_prefilled(
        model, full_request, *extended, &error);
    CHECK(extended_result.has_value());
    CHECK(extended_result->tokens == expected->tokens);
    // An exact hit clones the completed prompt and forwards nothing.
    CHECK(extended_result->prompt_fed == 0);

    const std::int32_t wrong[2] = {1, 9};
    auto destination = instinct::frontend::make_session(
        model, full_request, full_request.sampling, &error);
    CHECK(destination.has_value());
    CHECK(!destination->adopt_prefix(*source, wrong, 2, &error));
}

void check_stream(const Model& model) {
    const std::int32_t prompt[2] = {1, 2};
    const GenerateRequest request{prompt, 2, 4, -1, {0.0f, 0, 1.0f, 7}};
    std::string error;
    const auto expected = generate(model, request, &error);
    CHECK(expected.has_value());

    std::vector<StepResult> steps;
    const auto streamed = generate_stream(
        model, request,
        [&](const StepResult& step) {
            steps.push_back(step);
            return true;
        },
        &error);
    CHECK(streamed.has_value());
    CHECK(streamed->tokens == expected->tokens);
    CHECK(streamed->logprobs == expected->logprobs);
    CHECK(streamed->finish_reason == expected->finish_reason);
    CHECK(streamed->finish_reason == FinishReason::MaxTokens);
    CHECK(steps.size() == expected->tokens.size());
    for (std::size_t i = 0; i < steps.size(); ++i) {
        CHECK(steps[i].token == expected->tokens[i]);
        CHECK(steps[i].done == (i + 1 == steps.size()));
    }

    int calls = 0;
    const auto stopped = generate_stream(
        model, request,
        [&](const StepResult&) {
            ++calls;
            return false;
        },
        &error);
    CHECK(stopped.has_value());
    CHECK(stopped->tokens.size() == 1);
    CHECK(stopped->logprobs.size() == 1);
    CHECK(stopped->finish_reason == FinishReason::Cancelled);
    CHECK(stopped->finish_reason != FinishReason::Eos);
    CHECK(calls == 1);
}

void check_cancel(const Model& model) {
    const std::int32_t prompt[2] = {1, 2};
    GenerateRequest request{prompt, 2, 4, -1, {0.0f, 0, 1.0f, 7}};
    std::string error;

    // Cancel before the first prefill chunk: no token is generated and the
    // predicate is consulted exactly once.
    int checks = 0;
    request.cancel = [&checks] {
        ++checks;
        return true;
    };
    const auto cancelled = generate_stream(
        model, request, [](const StepResult&) { return true; }, &error);
    CHECK(cancelled.has_value());
    CHECK(cancelled->tokens.empty());
    CHECK(cancelled->finish_reason == FinishReason::Cancelled);
    CHECK(cancelled->prefill_ns == 0);
    CHECK(cancelled->decode_ns == 0);
    CHECK(cancelled->decode_steps == 0);
    CHECK(cancelled->prompt_fed == 0);
    CHECK(checks == 1);

    // Cancel after two tokens: the predicate runs before each step, so exactly
    // two tokens were produced and delivered.
    int produced = 0;
    request.cancel = [&produced] { return produced >= 2; };
    const auto partial = generate_stream(
        model, request,
        [&](const StepResult&) {
            ++produced;
            return true;
        },
        &error);
    CHECK(partial.has_value());
    CHECK(partial->tokens.size() == 2);
    CHECK(partial->finish_reason == FinishReason::Cancelled);
    CHECK(partial->prefill_ns > 0);
    CHECK(partial->decode_ns > 0);
    CHECK(partial->decode_steps == 2);
    // The prompt was fed before the decode-phase cancel: a cancelled request
    // still reports the prefill it paid for.
    CHECK(partial->prompt_fed == 2);
    CHECK(produced == 2);

    // Cancelled between prompt chunks: only the chunks that ran are reported.
    // The predicate runs once before the prefill loop, then once per chunk, so
    // a third check lets one of the four one-token chunks through. This is the
    // case a caller cannot infer from the finish reason.
    const std::int32_t long_prompt[4] = {1, 2, 1, 2};
    GenerateRequest chunked{long_prompt, 4, 2, -1, {0.0f, 0, 1.0f, 7}};
    chunked.prefill_chunk = 1;
    int chunk_checks = 0;
    chunked.cancel = [&chunk_checks] { return ++chunk_checks > 2; };
    const auto partial_prefill = generate_stream(
        model, chunked, [](const StepResult&) { return true; }, &error);
    CHECK(partial_prefill.has_value());
    CHECK(partial_prefill->finish_reason == FinishReason::Cancelled);
    CHECK(partial_prefill->prompt_fed == 1);
    CHECK(partial_prefill->prefill_ns > 0);
}

void check_stop_tokens(const Model& model) {
    const std::int32_t prompt[2] = {1, 2};
    GenerateRequest base{prompt, 2, 4, -1, {0.0f, 0, 1.0f, 7}};
    std::string error;
    const auto reference = generate(model, base, &error);
    CHECK(reference.has_value());
    CHECK(reference->tokens.size() == 4);

    GenerateRequest request = base;
    request.stop_tokens = {reference->tokens[1]};
    const auto stopped = generate(model, request, &error);
    CHECK(stopped.has_value());
    CHECK(stopped->tokens.size() == 2);
    CHECK(stopped->tokens[1] == reference->tokens[1]);
    CHECK(stopped->finish_reason == FinishReason::Stop);

    // EOS wins when the same token is configured as both.
    request.eos_token = reference->tokens[1];
    const auto eos = generate(model, request, &error);
    CHECK(eos.has_value());
    CHECK(eos->tokens.size() == 2);
    CHECK(eos->finish_reason == FinishReason::Eos);

    // The streaming driver stops at the same token.
    request.eos_token = -1;
    int steps = 0;
    const auto streamed = generate_stream(
        model, request,
        [&](const StepResult&) {
            ++steps;
            return true;
        },
        &error);
    CHECK(streamed.has_value());
    CHECK(streamed->tokens.size() == 2);
    CHECK(streamed->finish_reason == FinishReason::Stop);
    CHECK(steps == 2);

    GenerateRequest invalid = base;
    invalid.stop_tokens = {9999};
    CHECK(!generate(model, invalid, &error).has_value());

    // The speculative driver must agree on the stop token and on the final
    // StepResult.done flag.
    {
        const auto plain = instinct::frontend::generate_speculative(model, base, &error);
        CHECK(plain.has_value());
        CHECK(plain->tokens.size() == 4);
        GenerateRequest spec = base;
        spec.stop_tokens = {plain->tokens[1]};
        int steps = 0;
        bool last_done = false;
        const auto spec_result = instinct::frontend::generate_speculative_stream(
            model, spec,
            [&](const StepResult& step) {
                ++steps;
                last_done = step.done;
                return true;
            },
            &error);
        CHECK(spec_result.has_value());
        CHECK(spec_result->tokens.size() == 2);
        CHECK(spec_result->finish_reason == FinishReason::Stop);
        CHECK(steps == 2);
        CHECK(last_done);
    }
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

    SamplingParams biased = instinct::frontend::kGreedySampling;
    biased.logit_bias = {{0, 1.0f}};
    CHECK(!instinct::frontend::is_greedy(biased));

    SamplingParams typical = instinct::frontend::kGreedySampling;
    typical.typical_p = 0.5f;
    CHECK(!instinct::frontend::is_greedy(typical));
    CHECK(!instinct::frontend::is_greedy_truncation(typical));
}

// A prompt-only source (a cache fill for /score) is never decoded, so it may
// fill the whole context: the generation budget does not apply to it. This is
// the split that keeps a full-context score request legal on a cache miss.
void check_prefill_contract(const Model& model, const Config& config) {
    std::vector<std::int32_t> tokens(
        static_cast<std::size_t>(config.context_length), 0);
    const GenerateRequest request{tokens.data(),
                                 static_cast<int>(tokens.size()), 1, -1,
                                 instinct::frontend::kGreedySampling, 1};
    std::string error;
    CHECK(instinct::frontend::validate_prefill_request(model, request, &error));
    CHECK(!instinct::frontend::validate_request(model, request, &error));
    CHECK(error.find("exceeds context_length") != std::string::npos);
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
    CHECK(!generate(model, GenerateRequest{prompt, 2, 1, -1, instinct::frontend::kGreedySampling, 0},
                    &error));
    CHECK(error.find("prefill_chunk") != std::string::npos);

    // The context bound is part of the shared frontend contract, checked
    // before a Session reserves for the budget.
    CHECK(!generate(model, GenerateRequest{prompt, 2,
                                           static_cast<int>(config.context_length),
                                           -1, {1.0f, 0, 1.0f, 0}},
                    &error));
    CHECK(error.find("exceeds context_length") != std::string::npos);

    const std::int32_t bad_prompt[2] = {1, static_cast<std::int32_t>(config.vocab_size)};
    CHECK(!generate(model, GenerateRequest{bad_prompt, 2, 1, -1, {1.0f, 0, 1.0f, 0}},
                    &error));
    CHECK(error.find("out of range") != std::string::npos);

    // A bias on an out-of-vocab token fails Session construction, which
    // generate() reports through its error channel.
    instinct::frontend::SamplingParams bad_bias = instinct::frontend::kGreedySampling;
    bad_bias.logit_bias = {{static_cast<std::int32_t>(config.vocab_size), 1.0f}};
    CHECK(!generate(model, GenerateRequest{prompt, 2, 1, -1, bad_bias}, &error));
    CHECK(error.find("logit bias token is out of range") != std::string::npos);

    CHECK(generate(model, valid, &error).has_value());
}

// A checkpoint without a draft head must refuse the request in validation, not
// fail inside the first decode: the client can act on a 400, not on a 500.
void check_speculative_requires_mtp(const Model& model_with_mtp) {
    CHECK(model_with_mtp.has_draft_head());
    Config config = tiny_config();
    config.nextn_predict_layers = 0;
    config.block_count = 4;
    const std::vector<TensorSpec> specs = tiny_model_specs(config);
    TempFile temp(make_file(specs, qwen38_metadata(config)));
    const auto gguf = instinct::loader::parse_gguf(temp.path);
    CHECK(gguf.has_value());
    MappedFile file(temp.path);
    std::string error;
    auto model = Model::load(*gguf, file, &error);
    CHECK(model.has_value());
    CHECK(model->config().nextn_predict_layers == 0);
    CHECK(!model->has_draft_head());

    const std::int32_t prompt[2] = {1, 2};
    instinct::frontend::GenerateRequest request{
        prompt, 2, 4, -1, instinct::frontend::kGreedySampling};
    request.speculative = true;
    CHECK(!instinct::frontend::generate(*model, request, &error));
    CHECK(error == instinct::frontend::kNoDraftHeadError);
    // The same request without speculative still runs on the plain path.
    request.speculative = false;
    CHECK(instinct::frontend::generate(*model, request, &error).has_value());
}

void check_speculative_generate(const Model& model) {
    std::string error;
    const std::int32_t prompt[3] = {1, 2, 3};
    const instinct::frontend::GenerateRequest plain_request{
        prompt, 3, 4, -1, instinct::frontend::kGreedySampling};
    const auto plain = instinct::frontend::generate(model, plain_request, &error);
    CHECK(plain.has_value());
    CHECK(plain->prefill_ns > 0);
    CHECK(plain->decode_ns > 0);
    CHECK(plain->decode_steps == plain->tokens.size() - 1);
    instinct::frontend::PrefillOutcome outcome =
        instinct::frontend::PrefillOutcome::Failed;
    auto source = instinct::frontend::prefill_source(model, plain_request,
                                                     &outcome, &error);
    CHECK(outcome == instinct::frontend::PrefillOutcome::Complete);
    CHECK(source.has_value());
    const auto reused = instinct::frontend::generate_from_prefilled(
        model, plain_request, *source, &error);
    CHECK(reused.has_value());
    CHECK(reused->tokens == plain->tokens);

    const std::int32_t wrong_prompt[3] = {1, 2, 4};
    auto destination = instinct::frontend::make_session(
        model, plain_request, plain_request.sampling, &error);
    CHECK(destination.has_value());
    CHECK(!destination->adopt_prefilled(*source, wrong_prompt, 3, &error));
    CHECK(error.find("prompt") != std::string::npos);

    const auto spec =
        instinct::frontend::generate_speculative(model, plain_request, &error);
    CHECK(spec.has_value());
    CHECK(spec->tokens == plain->tokens);
    CHECK(spec->finish_reason == plain->finish_reason);
    CHECK(!plain->speculative.has_value());
    CHECK(spec->speculative.has_value());
    CHECK(spec->speculative->drafts == 2);
    CHECK(spec->prefill_ns > 0);
    CHECK(spec->decode_ns > 0);
    CHECK(spec->decode_steps == spec->speculative->drafts);

    // GenerateRequest::speculative routes the shared wrappers to the MTP path.
    auto routed = plain_request;
    routed.speculative = true;
    const auto routed_result = instinct::frontend::generate(model, routed, &error);
    CHECK(routed_result.has_value());
    CHECK(routed_result->tokens == spec->tokens);
    CHECK(routed_result->speculative.has_value());
    CHECK(routed_result->speculative->drafts == spec->speculative->drafts);
    CHECK(routed_result->speculative->accepted == spec->speculative->accepted);
    int routed_calls = 0;
    const auto routed_stream = instinct::frontend::generate_stream(
        model, routed,
        [&](const instinct::frontend::StepResult&) {
            ++routed_calls;
            return true;
        },
        &error);
    CHECK(routed_stream.has_value());
    CHECK(routed_calls == static_cast<int>(spec->tokens.size()));

    // A cached exact prompt source skips prefill and yields the same drafts.
    const auto spec_reused =
        instinct::frontend::generate_from_prefilled(model, routed, *source, &error);
    CHECK(spec_reused.has_value());
    CHECK(spec_reused->tokens == spec->tokens);
    CHECK(spec_reused->speculative.has_value());
    CHECK(spec_reused->speculative->drafts == spec->speculative->drafts);
    CHECK(spec_reused->speculative->accepted == spec->speculative->accepted);

    int reused_steps = 0;
    const auto reused_stream = instinct::frontend::generate_from_prefilled_stream(
        model, routed, *source,
        [&](const instinct::frontend::StepResult&) {
            ++reused_steps;
            return true;
        },
        &error);
    CHECK(reused_stream.has_value());
    CHECK(reused_stream->tokens == spec->tokens);
    CHECK(reused_steps == static_cast<int>(spec->tokens.size()));

    // A strict prefix source prefills only the suffix before drafting.
    auto prefix_request = plain_request;
    prefix_request.prompt_len = 2;
    instinct::frontend::PrefillOutcome prefix_outcome =
        instinct::frontend::PrefillOutcome::Failed;
    auto prefix_source = instinct::frontend::prefill_source(
        model, prefix_request, &prefix_outcome, &error);
    CHECK(prefix_outcome == instinct::frontend::PrefillOutcome::Complete);
    CHECK(prefix_source.has_value());
    const auto from_prefix = instinct::frontend::generate_from_prefilled(
        model, routed, *prefix_source, &error);
    CHECK(from_prefix.has_value());
    CHECK(from_prefix->tokens == spec->tokens);

    // A source that is not a request prefix is rejected.
    const std::int32_t other_prompt[2] = {9, 8};
    auto other_request = prefix_request;
    other_request.prompt = other_prompt;
    instinct::frontend::PrefillOutcome other_outcome =
        instinct::frontend::PrefillOutcome::Failed;
    auto other_source = instinct::frontend::prefill_source(
        model, other_request, &other_outcome, &error);
    CHECK(other_outcome == instinct::frontend::PrefillOutcome::Complete);
    CHECK(other_source.has_value());
    CHECK(!instinct::frontend::generate_from_prefilled(
        model, routed, *other_source, &error));
    CHECK(error.find("cached prompt") != std::string::npos);

    // Odd max_new_tokens takes the final single-token path.
    auto odd_request = plain_request;
    odd_request.max_new_tokens = 3;
    const auto plain_odd = instinct::frontend::generate(model, odd_request, &error);
    const auto spec_odd =
        instinct::frontend::generate_speculative(model, odd_request, &error);
    CHECK(plain_odd.has_value() && spec_odd.has_value());
    CHECK(spec_odd->tokens == plain_odd->tokens);
    CHECK(spec_odd->speculative.has_value());
    CHECK(spec_odd->speculative->drafts == 1);

    // Logit bias changes greedy output, so speculative rejects it.
    auto biased_request = plain_request;
    biased_request.sampling.logit_bias = {{0, 1.0f}};
    CHECK(!instinct::frontend::generate_speculative(model, biased_request, &error));

    // Non-greedy sampling is rejected rather than silently changed.
    auto sampling_request = plain_request;
    sampling_request.sampling.temperature = 0.7f;
    CHECK(!instinct::frontend::generate_speculative(model, sampling_request, &error));
    CHECK(error.find("greedy") != std::string::npos);
    sampling_request.speculative = true;
    CHECK(!instinct::frontend::generate_samples(model, sampling_request, 2, &error));
    CHECK(error.find("speculative") != std::string::npos);

    // EOS is included and stops the step; a cancelled callback is not EOS.
    auto eos_request = plain_request;
    eos_request.max_new_tokens = 4;
    eos_request.eos_token = plain->tokens[0];
    const auto eos_result =
        instinct::frontend::generate_speculative(model, eos_request, &error);
    CHECK(eos_result.has_value());
    CHECK(eos_result->tokens.size() == 1);
    CHECK(eos_result->tokens[0] == plain->tokens[0]);
    CHECK(eos_result->finish_reason == instinct::frontend::FinishReason::Eos);

    int calls = 0;
    const auto cancelled = instinct::frontend::generate_speculative_stream(
        model, plain_request,
        [&](const instinct::frontend::StepResult&) {
            ++calls;
            return false;
        },
        &error);
    CHECK(cancelled.has_value());
    CHECK(calls == 1);
    CHECK(cancelled->finish_reason == instinct::frontend::FinishReason::Cancelled);
}

// The batched step splits sampling from the model decode; a driver that
// samples a group and decodes it together must reproduce the serial step token
// for token and logits for logits.
void check_batched_step(const Model& model, const Config& config) {
    const std::int32_t prompt_a[3] = {1, 2, 3};
    const std::int32_t prompt_b[3] = {4, 5, 6};
    std::string error;
    Session<Model> batched_a(model, 4, -1, instinct::frontend::kGreedySampling);
    Session<Model> batched_b(model, 4, -1, instinct::frontend::kGreedySampling);
    Session<Model> serial_a(model, 4, -1, instinct::frontend::kGreedySampling);
    Session<Model> serial_b(model, 4, -1, instinct::frontend::kGreedySampling);
    CHECK(batched_a.prefill(prompt_a, 3, true, &error));
    CHECK(batched_b.prefill(prompt_b, 3, true, &error));
    CHECK(serial_a.prefill(prompt_a, 3, true, &error));
    CHECK(serial_b.prefill(prompt_b, 3, true, &error));
    std::vector<float> rows(2 * static_cast<std::size_t>(config.vocab_size));
    for (int step = 0; step < 4; ++step) {
        StepResult a;
        StepResult b;
        StepResult expected_a;
        StepResult expected_b;
        CHECK(batched_a.sample_next(&a, &error));
        CHECK(batched_b.sample_next(&b, &error));
        CHECK(serial_a.step(&expected_a, &error));
        CHECK(serial_b.step(&expected_b, &error));
        CHECK(a.token == expected_a.token);
        CHECK(b.token == expected_b.token);
        CHECK(a.logprob == expected_a.logprob);
        CHECK(b.logprob == expected_b.logprob);
        CHECK(a.done == expected_a.done);
        CHECK(b.done == expected_b.done);
        if (!a.done) {
            CHECK(batched_a.state() != nullptr);
            CHECK(model.decode(a.token, batched_a.state(), rows.data(), &error));
            CHECK(batched_a.accept_decoded(rows.data(), &error));
        }
        if (!b.done) {
            CHECK(batched_b.state() != nullptr);
            CHECK(model.decode(b.token, batched_b.state(),
                               rows.data() + config.vocab_size, &error));
            CHECK(batched_b.accept_decoded(rows.data() + config.vocab_size,
                                           &error));
        }
        CHECK(batched_a.tokens() == serial_a.tokens());
        CHECK(batched_b.tokens() == serial_b.tokens());
        CHECK(batched_a.logits() == serial_a.logits());
        CHECK(batched_b.logits() == serial_b.logits());
        if (a.done && b.done) break;
    }

    // The split API refuses an unpaired accept and a second sample before the
    // first token's decode, and a failed batch decode marks the session failed.
    Session<Model> strict(model, 2, -1, instinct::frontend::kGreedySampling);
    CHECK(strict.prefill(prompt_a, 3, true, &error));
    CHECK(strict.state() == nullptr);
    CHECK(!strict.accept_decoded(rows.data(), &error));
    StepResult first;
    CHECK(strict.sample_next(&first, &error));
    CHECK(!first.done);
    CHECK(strict.state() != nullptr);
    CHECK(!strict.sample_next(&first, &error));
    CHECK(strict.reject_decoded("batch decode failed", &error));
    CHECK(strict.failed());
    CHECK(strict.error() == "batch decode failed");
    CHECK(strict.state() == nullptr);
    CHECK(!strict.accept_decoded(rows.data(), &error));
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
        check_session_failure();
        check_chunked_prefill(*model, config);
        check_penalized_decode_oracle(*model, config);
        check_session(*model);
        check_decode_argmax_tail(*model);
        check_batched_step(*model, config);
        check_samples(*model);
        check_prefix_reuse(*model);
        check_stream(*model);
        check_cancel(*model);
        check_stop_tokens(*model);
        check_sampling(*model);
        check_speculative_generate(*model);
        check_speculative_requires_mtp(*model);
        check_errors(*model, config);
        check_prefill_contract(*model, config);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "generate tests passed\n";
}
