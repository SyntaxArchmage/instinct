#include "frontend/score.h"

#include "gguf_fixture.h"
#include "qwen38_fixture.h"

#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/model.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::frontend::score_continuation;
using instinct::frontend::ScoreRequest;
using instinct::loader::MappedFile;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::Model;
using instinct::test::make_file;
using instinct::test::qwen38_metadata;
using instinct::test::TempFile;
using instinct::test::TensorSpec;
using instinct::test::tiny_config;
using instinct::test::tiny_model_specs;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

// Independent log-softmax of a stateless forward over `prefix`.
float reference_logprob(const Model& model, const Config& config,
                        const std::vector<std::int32_t>& prefix,
                        std::int32_t token, std::string* error) {
    std::vector<float> logits(config.vocab_size);
    CHECK(model.forward(prefix.data(), static_cast<int>(prefix.size()),
                        logits.data(), error));
    double max_logit = logits[0];
    for (const float value : logits) {
        if (value > max_logit) max_logit = value;
    }
    double sum = 0.0;
    for (const float value : logits) sum += std::exp(value - max_logit);
    return static_cast<float>((logits[token] - max_logit) - std::log(sum));
}

void check_scoring(const Model& model, const Config& config) {
    const std::int32_t prompt[] = {1, 2};
    const std::int32_t continuation[] = {3, 4, 5};
    const ScoreRequest request{prompt, 2, continuation, 3};
    std::string error;
    const auto result = score_continuation(model, request, &error);
    CHECK(result.has_value());
    CHECK(result->logprobs.size() == 3);
    CHECK(result->total_logprob() <= 0.0f);
    CHECK(result->prefill_ns > 0);
    CHECK(result->score_ns > 0);
    CHECK(result->forwarded_tokens == 2);

    std::vector<std::int32_t> prefix(prompt, prompt + 2);
    double total = 0.0;
    for (std::size_t i = 0; i < result->logprobs.size(); ++i) {
        const float expected =
            reference_logprob(model, config, prefix, continuation[i], &error);
        CHECK(std::fabs(result->logprobs[i] - expected) < 1e-3f);
        total += expected;
        prefix.push_back(continuation[i]);
    }
    CHECK(std::fabs(result->total_logprob() - total) < 3e-3);

    // Chunked prefill must not change the scores.
    const ScoreRequest one_token{prompt, 2, continuation, 3, 1};
    const ScoreRequest whole{prompt, 2, continuation, 3, 8};
    const auto chunked = score_continuation(model, one_token, &error);
    const auto single = score_continuation(model, whole, &error);
    CHECK(chunked.has_value() && single.has_value());
    for (std::size_t i = 0; i < chunked->logprobs.size(); ++i) {
        CHECK(std::fabs(chunked->logprobs[i] - single->logprobs[i]) < 1e-6f);
    }
    CHECK(std::fabs(chunked->total_logprob() - single->total_logprob()) < 1e-6f);

    // A one-token continuation scores without any decode step; its prompt is
    // the full scored prefix.
    const std::int32_t extended_prompt[] = {1, 2, 3, 4};
    const ScoreRequest last_only{extended_prompt, 4, continuation + 2, 1};
    const auto tail = score_continuation(model, last_only, &error);
    CHECK(tail.has_value());
    CHECK(tail->logprobs.size() == 1);
    CHECK(std::fabs(tail->logprobs[0] - result->logprobs[2]) < 1e-3f);

    // Exercise the scoring chunk boundary: a continuation longer than
    // kScoreChunk must match the per-prefix reference across chunks.
    std::vector<std::int32_t> long_continuation(20);
    for (std::size_t i = 0; i < long_continuation.size(); ++i) {
        long_continuation[i] = static_cast<std::int32_t>(i % config.vocab_size);
    }
    const ScoreRequest long_request{prompt, 2, long_continuation.data(),
                                    static_cast<int>(long_continuation.size())};
    const auto long_result = score_continuation(model, long_request, &error);
    CHECK(long_result.has_value());
    CHECK(long_result->logprobs.size() == long_continuation.size());
    std::vector<std::int32_t> long_prefix(prompt, prompt + 2);
    double long_total = 0.0;
    for (std::size_t i = 0; i < long_continuation.size(); ++i) {
        const float expected =
            reference_logprob(model, config, long_prefix, long_continuation[i],
                              &error);
        CHECK(std::fabs(long_result->logprobs[i] - expected) < 1e-3f);
        long_total += expected;
        long_prefix.push_back(long_continuation[i]);
    }
    CHECK(std::fabs(long_result->total_logprob() - long_total) < 2e-2);
}

void check_batch(const Model& model, const Config& config) {
    const std::int32_t prompt[] = {1, 2};
    const std::int32_t first[] = {3, 4, 5};
    std::vector<std::int32_t> long_continuation(20);
    for (std::size_t i = 0; i < long_continuation.size(); ++i) {
        long_continuation[i] = static_cast<std::int32_t>(i % config.vocab_size);
    }
    const instinct::frontend::ScoreContinuation continuations[] = {
        {first, 3},
        {long_continuation.data(), static_cast<int>(long_continuation.size())}};
    std::string error;
    const instinct::frontend::ScoreBatchRequest batch{prompt, 2, continuations, 2};
    const auto results =
        instinct::frontend::score_continuations(model, batch, &error);
    CHECK(results.has_value());
    CHECK(results->size() == 2);
    CHECK(results->front().prefill_ns > 0);   // shared prompt prefill
    CHECK((*results)[1].prefill_ns == 0);
    for (const auto& scored : *results) CHECK(scored.score_ns > 0);
    CHECK((*results)[0].forwarded_tokens == 2);
    CHECK((*results)[1].forwarded_tokens == 19);

    // Every batch entry must equal the standalone scorer for that continuation.
    for (std::size_t i = 0; i < results->size(); ++i) {
        const instinct::frontend::ScoreRequest single{
            prompt, 2, continuations[i].tokens, continuations[i].length};
        const auto expected = score_continuation(model, single, &error);
        CHECK(expected.has_value());
        CHECK((*results)[i].logprobs == expected->logprobs);
        CHECK((*results)[i].total_logprob() == expected->total_logprob());
    }

    CHECK(!instinct::frontend::score_continuations(
        model, instinct::frontend::ScoreBatchRequest{prompt, 2, nullptr, 0},
        &error));
    CHECK(!error.empty());

    const std::int32_t bad[] = {
        static_cast<std::int32_t>(config.vocab_size)};
    const instinct::frontend::ScoreContinuation invalid[] = {{first, 3}, {bad, 1}};
    CHECK(!instinct::frontend::score_continuations(
        model, instinct::frontend::ScoreBatchRequest{prompt, 2, invalid, 2},
        &error));
    CHECK(error.find("out of range") != std::string::npos);

    // Request-level continuation count is capped.
    std::vector<instinct::frontend::ScoreContinuation> too_many(
        instinct::frontend::kMaxScoreContinuations + 1, {first, 3});
    CHECK(!instinct::frontend::score_continuations(
        model,
        instinct::frontend::ScoreBatchRequest{
            prompt, 2, too_many.data(), static_cast<int>(too_many.size())},
        &error));
    CHECK(error.find("too many continuations") != std::string::npos);
}

void check_prefilled_source(const Model& model, const Config& config) {
    (void)config;
    const std::int32_t prompt[] = {1, 2};
    const std::int32_t continuation[] = {3, 4, 5};
    const ScoreRequest request{prompt, 2, continuation, 3};
    std::string error;
    const auto expected = score_continuation(model, request, &error);
    CHECK(expected.has_value());

    const auto source_for = [&](const std::int32_t* tokens, int length) {
        const instinct::frontend::GenerateRequest prefill_request{
            tokens, length, 1, -1, instinct::frontend::kGreedySampling};
        instinct::frontend::PrefillOutcome outcome =
            instinct::frontend::PrefillOutcome::Failed;
        auto prefilled = instinct::frontend::prefill_source(
            model, prefill_request, &outcome, &error);
        CHECK(outcome == instinct::frontend::PrefillOutcome::Complete);
        CHECK(prefilled.has_value());
        return prefilled;
    };
    auto source = source_for(prompt, 2);

    // An exact cached prompt clones state/logits instead of prefilling.
    const auto reused = score_continuation(model, request, &error, &*source);
    CHECK(reused.has_value());
    CHECK(reused->logprobs == expected->logprobs);
    CHECK(reused->prefill_ns > 0);
    CHECK(reused->score_ns > 0);
    // An exact hit clones the prompt: nothing was forwarded here, which is what
    // a server reports as cache_n = 2, prompt_n = 0.
    CHECK(reused->prompt_fed == 0);
    CHECK(expected->prompt_fed == 2);
    CHECK(source->position() == 2);
    CHECK(source->tokens().empty());

    // Batch scoring shares the same source.
    const instinct::frontend::ScoreContinuation continuations[] = {
        {continuation, 3}, {continuation, 2}};
    const instinct::frontend::ScoreBatchRequest batch{prompt, 2, continuations, 2};
    const auto batched =
        instinct::frontend::score_continuations(model, batch, &error, &*source);
    CHECK(batched.has_value());
    for (std::size_t i = 0; i < batched->size(); ++i) {
        const ScoreRequest single{prompt, 2, continuations[i].tokens,
                                  continuations[i].length};
        const auto reference = score_continuation(model, single, &error);
        CHECK(reference.has_value());
        CHECK((*batched)[i].logprobs == reference->logprobs);
    }

    // A strict prefix source clones the prefix and prefills the suffix.
    auto prefix_source = source_for(prompt, 1);
    const auto from_prefix =
        score_continuation(model, request, &error, &*prefix_source);
    CHECK(from_prefix.has_value());
    CHECK(from_prefix->logprobs == expected->logprobs);

    // A source that is not a request prefix is rejected.
    const std::int32_t other_prompt[] = {9, 8};
    auto other_source = source_for(other_prompt, 2);
    CHECK(!score_continuation(model, request, &error, &*other_source));
    CHECK(error.find("cached prompt") != std::string::npos);
}

void check_cancel(const Model& model, const Config& config) {
    const std::int32_t prompt[] = {1, 2};
    std::vector<std::int32_t> long_continuation(40);
    for (std::size_t i = 0; i < long_continuation.size(); ++i) {
        long_continuation[i] = static_cast<std::int32_t>(i % config.vocab_size);
    }
    std::string error;

    // Cancellation before the first prefill chunk yields an empty result.
    const auto immediate = score_continuation(
        model, instinct::frontend::ScoreRequest{
                   prompt, 2, long_continuation.data(),
                   static_cast<int>(long_continuation.size()),
                   instinct::frontend::kDefaultPrefillChunk, [] { return true; }},
        &error);
    CHECK(immediate.has_value());
    CHECK(immediate->cancelled);
    CHECK(immediate->logprobs.empty());

    // Cancellation between scoring chunks returns the partial prefix.
    int calls = 0;
    const auto partial = score_continuation(
        model, instinct::frontend::ScoreRequest{
                   prompt, 2, long_continuation.data(),
                   static_cast<int>(long_continuation.size()),
                   instinct::frontend::kDefaultPrefillChunk,
                   [&calls] { return ++calls >= 4; }},
        &error);
    CHECK(partial.has_value());
    CHECK(partial->cancelled);
    CHECK(!partial->logprobs.empty());
    CHECK(partial->logprobs.size() < long_continuation.size());

    // A batch stops at the cancelled candidate and returns partial results.
    int batch_calls = 0;
    const std::int32_t first[] = {3, 4, 5};
    const instinct::frontend::ScoreContinuation candidates[] = {{first, 3},
                                                                {first, 3}};
    const auto batch = instinct::frontend::score_continuations(
        model, instinct::frontend::ScoreBatchRequest{
                   prompt, 2, candidates, 2,
                   instinct::frontend::kDefaultPrefillChunk,
                   [&batch_calls] { return ++batch_calls >= 5; }},
        &error);
    CHECK(batch.has_value());
    CHECK(batch->size() == 2);  // one result per candidate even when cancelled
    CHECK(batch->front().cancelled == false);
    CHECK(batch->front().logprobs.size() == 3);
    CHECK(batch->back().cancelled);
    CHECK(batch->back().logprobs.empty());

    // Cancellation before any candidate yields one cancelled entry per input.
    const auto cancelled_batch = instinct::frontend::score_continuations(
        model, instinct::frontend::ScoreBatchRequest{
                   prompt, 2, candidates, 2,
                   instinct::frontend::kDefaultPrefillChunk,
                   [] { return true; }},
        &error);
    CHECK(cancelled_batch.has_value());
    CHECK(cancelled_batch->size() == 2);
    for (const auto& result : *cancelled_batch) {
        CHECK(result.cancelled);
        CHECK(result.logprobs.empty());
    }

    // The single-candidate batch shortcut must forward the cancel predicate.
    const instinct::frontend::ScoreContinuation one[] = {{first, 3}};
    const auto single_batch = instinct::frontend::score_continuations(
        model, instinct::frontend::ScoreBatchRequest{
                   prompt, 2, one, 1, instinct::frontend::kDefaultPrefillChunk,
                   [] { return true; }},
        &error);
    CHECK(single_batch.has_value());
    CHECK(single_batch->size() == 1);
    CHECK(single_batch->front().cancelled);
}

void check_errors(const Model& model, const Config& config) {
    const std::int32_t prompt[] = {1, 2};
    const std::int32_t continuation[] = {3};
    std::string error;
    CHECK(!score_continuation(model, ScoreRequest{nullptr, 2, continuation, 1}, &error));
    CHECK(!score_continuation(model, ScoreRequest{prompt, 0, continuation, 1}, &error));
    CHECK(!score_continuation(model, ScoreRequest{prompt, 2, nullptr, 1}, &error));
    CHECK(!score_continuation(model, ScoreRequest{prompt, 2, continuation, 0}, &error));
    CHECK(!score_continuation(model, ScoreRequest{prompt, 2, continuation, 1, 0}, &error));

    const std::int32_t bad_prompt[] = {1,
                                       static_cast<std::int32_t>(config.vocab_size)};
    CHECK(!score_continuation(model,
                              ScoreRequest{bad_prompt, 2, continuation, 1}, &error));
    CHECK(error.find("out of range") != std::string::npos);
    const std::int32_t bad_continuation[] = {
        static_cast<std::int32_t>(config.vocab_size)};
    CHECK(!score_continuation(
        model, ScoreRequest{prompt, 2, bad_continuation, 1}, &error));
    CHECK(error.find("out of range") != std::string::npos);

    // The final continuation token is scored but not consumed; one token past
    // the context limit must fail.
    std::vector<std::int32_t> long_continuation(
        static_cast<std::size_t>(config.context_length));
    CHECK(!score_continuation(
        model,
        ScoreRequest{prompt, 2, long_continuation.data(),
                     static_cast<int>(long_continuation.size())},
        &error));
    CHECK(error.find("context_length") != std::string::npos);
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
        check_scoring(*model, config);
        check_batch(*model, config);
        check_prefilled_source(*model, config);
        check_cancel(*model, config);
        check_errors(*model, config);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "score tests passed\n";
}
