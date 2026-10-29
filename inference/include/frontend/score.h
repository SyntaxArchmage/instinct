#pragma once

#include "frontend/generate.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace instinct::frontend {
namespace detail {
// Log probability of `token` under the raw model distribution. Values are
// reduced with a max subtraction; the sum is accumulated in double while each
// exponential is evaluated in float.
inline float log_softmax_token(const float* logits, int vocab, std::int32_t token) {
    float max_logit = logits[0];
    for (int i = 1; i < vocab; ++i) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        sum += static_cast<double>(std::exp(logits[i] - max_logit));
    }
    return static_cast<float>((static_cast<double>(logits[token]) - max_logit) -
                              std::log(sum));
}
}  // namespace detail

// Teacher-forced scoring of a fixed continuation after a prompt.
struct ScoreRequest {
    const std::int32_t* prompt = nullptr;
    int prompt_len = 0;
    const std::int32_t* continuation = nullptr;
    int continuation_len = 0;
    int prefill_chunk = kDefaultPrefillChunk;
};

struct ScoreResult {
    std::vector<float> logprobs;  // one per continuation token

    // Sum in double, so callers see the same value the scorer accumulated.
    float total_logprob() const {
        double total = 0.0;
        for (const float logprob : logprobs) total += logprob;
        return static_cast<float>(total);
    }
};

// Chunk size for per-position scoring; 16 rows of 248k logits is ~16 MB.
inline constexpr int kScoreChunk = 16;

// Shared request validation for the frontend scorer and the HTTP adapter.
// The final continuation token is scored but never consumed, so the context
// requirement is prompt_len + continuation_len - 1.
inline bool validate_score_request(const ScoreRequest& request, std::int64_t vocab,
                                   std::int64_t context, std::string* error) {
    const auto fail = [error](const char* message) {
        if (error != nullptr) *error = message;
        return false;
    };
    if (request.prompt == nullptr || request.prompt_len <= 0 ||
        request.continuation == nullptr || request.continuation_len <= 0 ||
        request.prefill_chunk <= 0) {
        return fail("invalid prompt, continuation, or prefill_chunk");
    }
    if (vocab <= 0) return fail("vocab_size must be positive");
    if (!token_ids_in_range(request.prompt, request.prompt_len, vocab)) {
        return fail("prompt token is out of range");
    }
    if (!token_ids_in_range(request.continuation, request.continuation_len, vocab)) {
        return fail("continuation token is out of range");
    }
    if (static_cast<std::int64_t>(request.prompt_len) +
            static_cast<std::int64_t>(request.continuation_len) - 1 >
        context) {
        return fail("prompt + continuation exceeds context_length");
    }
    return true;
}

// Prefills the prompt (chunked) and scores every continuation token under the
// raw model distribution (temperature 1, no truncation, penalties or logit
// bias). The first token uses the prompt's last-token logits; the remaining
// tokens are scored from chunked forward_all_logits() rows, and the final
// token is never consumed. Returns nullopt on invalid input or model failure.
template <typename ModelT>
std::optional<ScoreResult> score_continuation(const ModelT& model,
                                              const ScoreRequest& request,
                                              std::string* error = nullptr) {
    const auto fail = [error](const char* message) {
        if (error != nullptr) *error = message;
        return std::nullopt;
    };
    const auto& config = model.config();
    if (!validate_score_request(request, static_cast<std::int64_t>(config.vocab_size),
                                static_cast<std::int64_t>(config.context_length),
                                error)) {
        return std::nullopt;
    }
    const int vocab = static_cast<int>(config.vocab_size);

    auto state = model.new_state();
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    if (!prefill_forward(model, &state, request.prompt, request.prompt_len,
                         request.prefill_chunk, logits.data(), error)) {
        return std::nullopt;
    }

    ScoreResult result;
    result.logprobs.reserve(static_cast<std::size_t>(request.continuation_len));
    result.logprobs.push_back(
        detail::log_softmax_token(logits.data(), vocab, request.continuation[0]));

    // Feed continuation[0 .. len-2]; each row scores the token after it.
    std::vector<float> rows;
    for (int start = 0; start < request.continuation_len - 1; start += kScoreChunk) {
        const int count =
            std::min(kScoreChunk, request.continuation_len - 1 - start);
        rows.resize(static_cast<std::size_t>(count) * vocab);
        if (!model.forward_all_logits(request.continuation + start, count, &state,
                                      rows.data(), error)) {
            return std::nullopt;
        }
        for (int row = 0; row < count; ++row) {
            const float logprob = detail::log_softmax_token(
                rows.data() + static_cast<std::size_t>(row) * vocab, vocab,
                request.continuation[start + row + 1]);
            if (!std::isfinite(logprob)) return fail("logprob is not finite");
            result.logprobs.push_back(logprob);
        }
    }
    if (!std::isfinite(result.logprobs[0])) return fail("logprob is not finite");
    return result;
}
}  // namespace instinct::frontend
