#pragma once

#include "frontend/session.h"
#include "frontend/types.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace instinct::frontend {
// 128 keeps the per-chunk activation buffers small (~5 MB) while cutting the
// forward-boundary overhead: a 128-token prompt is 0.375 s vs 0.397 s at 64,
// and a 256-token prompt 0.751 s vs 0.791 s.
inline constexpr int kDefaultPrefillChunk = 128;

enum class PrefillOutcome { Complete, Cancelled, Failed };

// Feeds a prompt through chunked prefill; the final chunk computes logits.
// `cancel` is checked before each chunk, so an abandoned request stops within
// one chunk instead of after the whole prompt.
template <typename ModelT>
PrefillOutcome prefill_prompt_cancellable(Session<ModelT>& session,
                                          const std::int32_t* prompt, int prompt_len,
                                          int chunk,
                                          const std::function<bool()>& cancel = {},
                                          std::string* error = nullptr) {
    for (int begin = 0; begin < prompt_len; begin += chunk) {
        if (cancel && cancel()) return PrefillOutcome::Cancelled;
        const int count = std::min(chunk, prompt_len - begin);
        const bool last = begin + count == prompt_len;
        if (!session.prefill(prompt + begin, count, last, error)) {
            return PrefillOutcome::Failed;
        }
    }
    return PrefillOutcome::Complete;
}

template <typename ModelT>
bool prefill_prompt(Session<ModelT>& session, const std::int32_t* prompt, int prompt_len,
                    int chunk, std::string* error = nullptr) {
    return prefill_prompt_cancellable(session, prompt, prompt_len, chunk, {}, error) ==
           PrefillOutcome::Complete;
}

struct GenerateRequest {
    const std::int32_t* prompt = nullptr;
    int prompt_len = 0;
    int max_new_tokens = 1;       // must be >= 1
    std::int32_t eos_token = -1;  // < 0 disables; EOS is included in the result
    SamplingParams sampling;
    int prefill_chunk = kDefaultPrefillChunk;  // must be >= 1
    // Optional request-level cancellation. Checked before each prefill chunk
    // and before each decode step; true stops the request and reports
    // FinishReason::Cancelled. Must not throw.
    std::function<bool()> cancel{};
    // Extra stop tokens; the matching token is included in the result and
    // reports FinishReason::Stop (EOS wins when both match).
    std::vector<std::int32_t> stop_tokens{};
};

inline bool validate_request(const GenerateRequest& request, std::string* error) {
    if (request.prompt == nullptr || request.prompt_len <= 0 ||
        request.max_new_tokens <= 0 || request.prefill_chunk <= 0) {
        if (error != nullptr) *error = "invalid prompt, max_new_tokens, or prefill_chunk";
        return false;
    }
    return true;
}

// Chunked prefill into a raw model state; only the last chunk computes logits.
template <typename ModelT, typename StateT>
PrefillOutcome prefill_forward_cancellable(const ModelT& model, StateT* state,
                                           const std::int32_t* prompt, int prompt_len,
                                           int chunk, float* logits,
                                           const std::function<bool()>& cancel = {},
                                           std::string* error = nullptr) {
    for (int begin = 0; begin < prompt_len; begin += chunk) {
        if (cancel && cancel()) return PrefillOutcome::Cancelled;
        const int count = std::min(chunk, prompt_len - begin);
        const bool last = begin + count == prompt_len;
        if (!model.forward(prompt + begin, count, state, last ? logits : nullptr,
                           error)) {
            return PrefillOutcome::Failed;
        }
    }
    return PrefillOutcome::Complete;
}

template <typename ModelT, typename StateT>
bool prefill_forward(const ModelT& model, StateT* state, const std::int32_t* prompt,
                     int prompt_len, int chunk, float* logits,
                     std::string* error = nullptr) {
    return prefill_forward_cancellable(model, state, prompt, prompt_len, chunk, logits,
                                       {}, error) == PrefillOutcome::Complete;
}

// Streams each generated token through on_token as soon as it is sampled.
// Returning false from the callback stops generation; the result's
// finish_reason is Cancelled unless the token also ended the sequence.
// Exceptions thrown by the callback propagate to the caller. This is the core
// loop; generate() below disables streaming.
template <typename ModelT, typename OnToken>
std::optional<GenerateResult> generate_stream(const ModelT& model,
                                              const GenerateRequest& request,
                                              OnToken&& on_token,
                                              std::string* error = nullptr) {
    if (!validate_request(request, error)) return std::nullopt;
    std::optional<Session<ModelT>> session;
    try {
        session.emplace(model, request.max_new_tokens, request.eos_token,
                        request.sampling, request.stop_tokens);
    } catch (const std::exception& exception) {
        if (error != nullptr) *error = exception.what();
        return std::nullopt;
    }
    // Intermediate prompt chunks skip the final norm and lm_head. A cancel
    // during prefill returns the (possibly empty) result marked Cancelled.
    const auto prefill = prefill_prompt_cancellable(
        *session, request.prompt, request.prompt_len, request.prefill_chunk,
        request.cancel, error);
    if (prefill == PrefillOutcome::Failed) return std::nullopt;

    if (prefill == PrefillOutcome::Complete) {
        while (!session->finished()) {
            if (request.cancel && request.cancel()) break;
            StepResult step;
            if (!session->step(&step, error)) return std::nullopt;
            if (!on_token(step)) break;
        }
    }

    GenerateResult result;
    result.tokens = session->tokens();
    result.logprobs = session->logprobs();
    result.finish_reason = session->finished() ? session->finish_reason()
                                               : FinishReason::Cancelled;
    return result;
}

// Greedy-only speculative generation with the MTP draft head. The model must
// expose Snapshot plus forward/speculative_step; Model and DeviceModel do. Raw
// argmax: no sampler or penalties. EOS is included in the result and the
// callback runs per emitted token; returning false cancels unless the token
// also ended the sequence (same contract as generate_stream).
template <typename ModelT, typename OnToken>
std::optional<GenerateResult> generate_speculative_stream(
    const ModelT& model, const GenerateRequest& request, OnToken&& on_token,
    std::string* error = nullptr) {
    if (!validate_request(request, error)) return std::nullopt;
    if (!is_greedy(request.sampling)) {
        if (error != nullptr) {
            *error =
                "speculative generation requires raw greedy sampling "
                "(no truncation knobs or logit processors)";
        }
        return std::nullopt;
    }

    const int vocab = static_cast<int>(model.config().vocab_size);
    if (request.eos_token >= vocab) {
        if (error != nullptr) *error = "eos_token is out of range";
        return std::nullopt;
    }
    if (!token_ids_in_range(request.stop_tokens, vocab)) {
        if (error != nullptr) *error = "stop token is out of range";
        return std::nullopt;
    }
    auto state = model.new_state();
    typename ModelT::Snapshot scratch;
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    const auto prefill = prefill_forward_cancellable(
        model, &state, request.prompt, request.prompt_len, request.prefill_chunk,
        logits.data(), request.cancel, error);
    if (prefill == PrefillOutcome::Failed) return std::nullopt;
    if (prefill == PrefillOutcome::Cancelled) {
        return GenerateResult{{}, {}, FinishReason::Cancelled};
    }

    const auto argmax = [vocab](const float* values) {
        return static_cast<std::int32_t>(
            std::max_element(values, values + vocab) - values);
    };
    std::vector<std::int32_t> generated;
    std::vector<float> logprobs;
    generated.reserve(static_cast<std::size_t>(request.max_new_tokens));
    logprobs.reserve(static_cast<std::size_t>(request.max_new_tokens));
    FinishReason finish = FinishReason::MaxTokens;
    bool stop = false;
    while (!stop && static_cast<int>(generated.size()) < request.max_new_tokens) {
        if (request.cancel && request.cancel()) {
            finish = FinishReason::Cancelled;
            break;
        }
        std::int32_t tokens[2];
        int count = 2;
        if (request.max_new_tokens - static_cast<int>(generated.size()) == 1) {
            tokens[0] = argmax(logits.data());
            count = 1;
        } else {
            bool accepted = false;
            if (!model.speculative_step(logits.data(), &state, &scratch, logits.data(),
                                        tokens, &accepted, error)) {
                return std::nullopt;
            }
        }
        for (int i = 0; i < count; ++i) {
            const std::int32_t token = tokens[i];
            generated.push_back(token);
            logprobs.push_back(0.0f);
            const bool eos = token == request.eos_token;
            const bool stopped = is_stop_token(request.stop_tokens, token);
            const bool maxed =
                static_cast<int>(generated.size()) == request.max_new_tokens;
            const FinishReason terminal =
                eos ? FinishReason::Eos
                    : (stopped ? FinishReason::Stop
                               : (maxed ? FinishReason::MaxTokens
                                        : FinishReason::None));
            const StepResult step{token, 0.0f, eos,
                                  terminal != FinishReason::None};
            if (!on_token(step)) {
                finish = terminal == FinishReason::None ? FinishReason::Cancelled
                                                        : terminal;
                stop = true;
                break;
            }
            if (terminal != FinishReason::None) {
                finish = terminal;
                stop = true;
                break;
            }
        }
    }

    GenerateResult result;
    result.tokens = std::move(generated);
    result.logprobs = std::move(logprobs);
    result.finish_reason = finish;
    return result;
}

template <typename ModelT>
std::optional<GenerateResult> generate_speculative(
    const ModelT& model, const GenerateRequest& request, std::string* error = nullptr) {
    return generate_speculative_stream(
        model, request, [](const StepResult&) { return true; }, error);
}

// Request validation and SamplingParams -> SamplerConfig mapping live here.
// One-shot wrapper over generate_stream with a callback that never stops; used
// by the CLI, tests and the server's non-stream path, which still gets
// prefill/decode cancellation through GenerateRequest::cancel.
template <typename ModelT>
std::optional<GenerateResult> generate(const ModelT& model, const GenerateRequest& request,
                                       std::string* error = nullptr) {
    return generate_stream(
        model, request, [](const StepResult&) { return true; }, error);
}

// Runs `samples` independent generations of the same request (best-of-n /
// group sampling). Sample i uses seed + i, so a fixed seed reproduces the whole
// group. Temperature 0 is rejected: it would repeat one deterministic output.
// Samples run sequentially and each re-prefills the prompt because a Session
// owns its KV/GDN state; shared prefilling is an OPEN in the batching topic.
// Cancellation is checked per chunk/step as in generate(); a cancelled sample
// ends that sample, and later samples still run (they observe the same
// predicate).
template <typename ModelT>
std::optional<std::vector<GenerateResult>> generate_samples(
    const ModelT& model, const GenerateRequest& request, int samples,
    std::string* error = nullptr) {
    if (samples <= 0) {
        if (error != nullptr) *error = "samples must be positive";
        return std::nullopt;
    }
    if (samples > 1 && !supports_group_sampling(request.sampling)) {
        if (error != nullptr) *error = "samples > 1 requires temperature > 0";
        return std::nullopt;
    }
    std::vector<GenerateResult> results;
    results.reserve(static_cast<std::size_t>(samples));
    GenerateRequest sample = request;
    for (int i = 0; i < samples; ++i) {
        sample.sampling.seed =
            request.sampling.seed + static_cast<std::uint64_t>(i);
        auto result = generate(model, sample, error);
        if (!result) return std::nullopt;
        results.push_back(std::move(*result));
    }
    return results;
}
}  // namespace instinct::frontend
