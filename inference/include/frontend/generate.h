#pragma once

#include "frontend/session.h"
#include "frontend/types.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

namespace instinct::frontend {
inline constexpr int kDefaultPrefillChunk = 64;

// Feeds a prompt through chunked prefill; the final chunk computes logits.
template <typename ModelT>
bool prefill_prompt(Session<ModelT>& session, const std::int32_t* prompt, int prompt_len,
                    int chunk, std::string* error = nullptr) {
    for (int begin = 0; begin < prompt_len; begin += chunk) {
        const int count = std::min(chunk, prompt_len - begin);
        const bool last = begin + count == prompt_len;
        if (!session.prefill(prompt + begin, count, last, error)) return false;
    }
    return true;
}

struct GenerateRequest {
    const std::int32_t* prompt = nullptr;
    int prompt_len = 0;
    int max_new_tokens = 1;       // must be >= 1
    std::int32_t eos_token = -1;  // < 0 disables; EOS is included in the result
    SamplingParams sampling;
    int prefill_chunk = kDefaultPrefillChunk;  // must be >= 1
};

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
    if (request.prompt == nullptr || request.prompt_len <= 0 ||
        request.max_new_tokens <= 0 || request.prefill_chunk <= 0) {
        if (error != nullptr) *error = "invalid prompt, max_new_tokens, or prefill_chunk";
        return std::nullopt;
    }
    std::optional<Session<ModelT>> session;
    try {
        session.emplace(model, request.max_new_tokens, request.eos_token,
                        request.sampling);
    } catch (const std::exception& exception) {
        if (error != nullptr) *error = exception.what();
        return std::nullopt;
    }
    // Intermediate prompt chunks skip the final norm and lm_head.
    if (!prefill_prompt(*session, request.prompt, request.prompt_len,
                        request.prefill_chunk, error)) {
        return std::nullopt;
    }

    while (!session->finished()) {
        StepResult step;
        if (!session->step(&step, error)) return std::nullopt;
        if (!on_token(step)) break;
    }

    GenerateResult result;
    result.tokens = session->tokens();
    result.logprobs = session->logprobs();
    if (session->hit_eos()) {
        result.finish_reason = FinishReason::Eos;
    } else if (session->finished()) {
        result.finish_reason = FinishReason::MaxTokens;
    } else {
        result.finish_reason = FinishReason::Cancelled;
    }
    return result;
}

// Request validation and SamplingParams -> SamplerConfig mapping live here.
// This one-shot path is for the CLI/tests; a server can hold a Session per
// request to use chunked prefill and step-level control.
template <typename ModelT>
std::optional<GenerateResult> generate(const ModelT& model, const GenerateRequest& request,
                                       std::string* error = nullptr) {
    return generate_stream(
        model, request, [](const StepResult&) { return true; }, error);
}
}  // namespace instinct::frontend
