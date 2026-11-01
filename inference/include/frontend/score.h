#pragma once

#include "frontend/generate.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace instinct::frontend {
namespace detail {
// Prompt-row normalization shared by every continuation in a batch. The sum is
// accumulated in double while each exponential is evaluated in float.
struct LogSoftmax {
    float max_logit = 0.0f;
    double log_sum = 0.0;
};

inline LogSoftmax log_softmax_stats(const float* logits, int vocab) {
    LogSoftmax stats;
    stats.max_logit = logits[0];
    for (int i = 1; i < vocab; ++i) {
        if (logits[i] > stats.max_logit) stats.max_logit = logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        sum += static_cast<double>(std::exp(logits[i] - stats.max_logit));
    }
    stats.log_sum = std::log(sum);
    return stats;
}

inline float log_softmax_token(const float* logits, int vocab, std::int32_t token,
                               const LogSoftmax& stats) {
    (void)vocab;
    return static_cast<float>((static_cast<double>(logits[token]) - stats.max_logit) -
                              stats.log_sum);
}
}  // namespace detail

// Teacher-forced scoring of a fixed continuation after a prompt.
struct ScoreRequest {
    const std::int32_t* prompt = nullptr;
    int prompt_len = 0;
    const std::int32_t* continuation = nullptr;
    int continuation_len = 0;
    int prefill_chunk = kDefaultPrefillChunk;
    // Checked before prefill chunks and between scoring chunks. True stops
    // scoring and returns a partial ScoreResult with cancelled=true.
    std::function<bool()> cancel{};
};

// Chunk size for per-position scoring; 16 rows of 248k logits is ~16 MB.
inline constexpr int kScoreChunk = 16;

// Batch form: one prompt scored against several continuations. The prompt is
// prefilled once and its state is rewound with save_state/restore_state between
// continuations.
struct ScoreContinuation {
    const std::int32_t* tokens = nullptr;
    int length = 0;
};

struct ScoreBatchRequest {
    const std::int32_t* prompt = nullptr;
    int prompt_len = 0;
    const ScoreContinuation* continuations = nullptr;
    int continuation_count = 0;
    int prefill_chunk = kDefaultPrefillChunk;
    std::function<bool()> cancel{};
};

// Shared request validation for the frontend scorer and the HTTP adapter.
// The prompt is checked once; each continuation checks only its own tokens and
// the prompt+continuation context bound (the final continuation token is
// scored but never consumed).
inline bool validate_score_batch_request(const ScoreBatchRequest& request,
                                         std::int64_t vocab,
                                         std::int64_t context,
                                         std::string* error) {
    const auto fail = [error](const char* message) {
        if (error != nullptr) *error = message;
        return false;
    };
    if (request.continuation_count <= 0 || request.continuations == nullptr) {
        return fail("continuations must be positive");
    }
    if (request.continuation_count > kMaxScoreContinuations) {
        return fail("too many continuations");
    }
    if (request.prompt == nullptr || request.prompt_len <= 0 ||
        request.prefill_chunk <= 0) {
        return fail("invalid prompt or prefill_chunk");
    }
    if (vocab <= 0) return fail("vocab_size must be positive");
    if (!token_ids_in_range(request.prompt, request.prompt_len, vocab)) {
        return fail("prompt token is out of range");
    }
    for (int i = 0; i < request.continuation_count; ++i) {
        const ScoreContinuation& continuation = request.continuations[i];
        if (continuation.tokens == nullptr || continuation.length <= 0) {
            return fail("invalid continuation");
        }
        if (!token_ids_in_range(continuation.tokens, continuation.length, vocab)) {
            return fail("continuation token is out of range");
        }
        if (static_cast<std::int64_t>(request.prompt_len) +
                static_cast<std::int64_t>(continuation.length) - 1 >
            context) {
            return fail("prompt + continuation exceeds context_length");
        }
    }
    return true;
}

inline bool validate_score_request(const ScoreRequest& request, std::int64_t vocab,
                                   std::int64_t context, std::string* error) {
    const ScoreContinuation continuation{request.continuation,
                                         request.continuation_len};
    const ScoreBatchRequest batch{request.prompt, request.prompt_len,
                                  &continuation, 1, request.prefill_chunk};
    return validate_score_batch_request(batch, vocab, context, error);
}

// Optional-source adapter for prepare_prompt_state(). `fed` is the prompt
// tokens that were forwarded here, so a caller can report them without
// re-deriving what a cache hit skipped.
template <typename ModelT, typename StateT>
PrefillOutcome prepare_scoring_state(
    const ModelT& model, const std::int32_t* prompt, int prompt_len,
    int prefill_chunk, const Session<ModelT>* source, bool need_state,
    StateT* state, std::vector<float>* logits,
    const std::function<bool()>& cancel, std::string* error = nullptr,
    std::uint32_t* fed = nullptr) {
    if (source == nullptr) {
        return prepare_prompt_state(model, prompt, prompt_len, prefill_chunk,
                                    state, logits, cancel, error, fed);
    }
    return prepare_prompt_state(model, prompt, prompt_len, prefill_chunk,
                                *source, need_state, state, logits, cancel,
                                error, fed);
}

// Scores one continuation from a state positioned after the prompt. Consumes
// the state; callers own the state and rewind or clone it for the next
// continuation. `rows` is reused scratch for forward_all_logits output.
template <typename ModelT, typename StateT>
std::optional<ScoreResult> score_with_state(
    const ModelT& model, StateT* state, const float* prompt_logits,
    const detail::LogSoftmax& prompt_norm, const std::int32_t* continuation,
    int continuation_len, std::vector<float>* rows,
    const std::function<bool()>& cancel, std::string* error = nullptr) {
    const auto fail = [error](const char* message) {
        if (error != nullptr) *error = message;
        return std::nullopt;
    };
    const int vocab = static_cast<int>(model.config().vocab_size);
    ScoreResult result;
    std::uint64_t score_ns = 0;
    std::uint32_t forwarded = 0;
    if (cancel && cancel()) return cancelled_score_result();
    result.logprobs.reserve(static_cast<std::size_t>(continuation_len));
    result.logprobs.push_back(detail::log_softmax_token(
        prompt_logits, vocab, continuation[0], prompt_norm));
    if (!std::isfinite(result.logprobs[0])) return fail("logprob is not finite");

    // Feed continuation[0 .. len-2]; each row scores the token after it.
    for (int start = 0; start < continuation_len - 1; start += kScoreChunk) {
        if (cancel && cancel()) {
            result.cancelled = true;
            break;
        }
        const int count = std::min(kScoreChunk, continuation_len - 1 - start);
        rows->resize(static_cast<std::size_t>(count) * vocab);
        const auto started = std::chrono::steady_clock::now();
        if (!model.forward_all_logits(continuation + start, count, state,
                                      rows->data(), error)) {
            return std::nullopt;
        }
        score_ns += elapsed_ns(started);
        forwarded += static_cast<std::uint32_t>(count);
        for (int row = 0; row < count; ++row) {
            const float* row_logits =
                rows->data() + static_cast<std::size_t>(row) * vocab;
            const auto row_norm = detail::log_softmax_stats(row_logits, vocab);
            const float logprob = detail::log_softmax_token(
                row_logits, vocab, continuation[start + row + 1], row_norm);
            if (!std::isfinite(logprob)) return fail("logprob is not finite");
            result.logprobs.push_back(logprob);
        }
    }
    result.score_ns = score_ns;
    result.forwarded_tokens = forwarded;
    return result;
}

// Prefills the prompt (chunked) and scores every continuation token under the
// raw model distribution (temperature 1, no truncation, penalties or logit
// bias). With `prefilled_source` the prompt state/logits are cloned (or a
// strict prefix is cloned and its suffix prefilled) instead. The first token
// uses the prompt's last-token logits; the remaining tokens are scored from
// chunked forward_all_logits() rows, and the final token is never consumed.
// Returns nullopt on invalid input or model failure.
template <typename ModelT>
std::optional<ScoreResult> score_continuation(
    const ModelT& model, const ScoreRequest& request,
    std::string* error = nullptr,
    const Session<ModelT>* prefilled_source = nullptr) {
    const auto& config = model.config();
    if (!validate_score_request(request, static_cast<std::int64_t>(config.vocab_size),
                                static_cast<std::int64_t>(config.context_length),
                                error)) {
        return std::nullopt;
    }
    const int vocab = static_cast<int>(config.vocab_size);
    auto state = model.new_state();
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    const auto prefill_started = std::chrono::steady_clock::now();
    std::uint32_t fed = 0;
    const auto prefill = prepare_scoring_state(
        model, request.prompt, request.prompt_len, request.prefill_chunk,
        prefilled_source, request.continuation_len > 1, &state, &logits,
        request.cancel, error, &fed);
    const std::uint64_t prefill_ns = elapsed_ns(prefill_started);
    if (prefill == PrefillOutcome::Failed) return std::nullopt;
    if (prefill == PrefillOutcome::Cancelled) {
        return cancelled_score_result(prefill_ns, fed);
    }
    const auto prompt_norm = detail::log_softmax_stats(logits.data(), vocab);
    std::vector<float> rows;
    return with_prompt_work(
        score_with_state(model, &state, logits.data(), prompt_norm,
                         request.continuation, request.continuation_len, &rows,
                         request.cancel, error),
        prefill_ns, fed);
}

// Batch scoring: one prompt state, then (when any continuation is longer than
// one token) save_state once and restore_state before each continuation. With
// `prefilled_source` the prompt state/logits
// are cloned (or a strict prefix is cloned and its suffix prefilled) instead
// of prefilled. Restoring only rewinds the counters and restores GDN; the
// prompt KV rows stay valid and rows past the prompt are overwritten.
template <typename ModelT>
std::optional<std::vector<ScoreResult>> score_continuations(
    const ModelT& model, const ScoreBatchRequest& request,
    std::string* error = nullptr,
    const Session<ModelT>* prefilled_source = nullptr) {
    const auto fail = [error](const char* message) {
        if (error != nullptr) *error = message;
        return std::nullopt;
    };
    const auto& config = model.config();
    if (!validate_score_batch_request(request,
                                      static_cast<std::int64_t>(config.vocab_size),
                                      static_cast<std::int64_t>(config.context_length),
                                      error)) {
        return std::nullopt;
    }
    if (request.continuation_count == 1) {
        const ScoreRequest single{request.prompt, request.prompt_len,
                                  request.continuations[0].tokens,
                                  request.continuations[0].length,
                                  request.prefill_chunk, request.cancel};
        auto result = score_continuation(model, single, error, prefilled_source);
        if (!result) return std::nullopt;
        return std::vector<ScoreResult>{std::move(*result)};
    }

    // A one-token continuation is scored from the prompt logits alone, so the
    // state clone/save/restore is skipped when no continuation needs it.
    bool needs_state = false;
    for (int i = 0; i < request.continuation_count; ++i) {
        if (request.continuations[i].length > 1) {
            needs_state = true;
            break;
        }
    }
    const int vocab = static_cast<int>(config.vocab_size);
    auto state = model.new_state();
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    const auto prefill_started = std::chrono::steady_clock::now();
    std::uint32_t fed = 0;
    const auto prefill = prepare_scoring_state(
        model, request.prompt, request.prompt_len, request.prefill_chunk,
        prefilled_source, needs_state, &state, &logits, request.cancel, error,
        &fed);
    const std::uint64_t shared_prefill_ns = elapsed_ns(prefill_started);
    if (prefill == PrefillOutcome::Failed) return std::nullopt;
    if (prefill == PrefillOutcome::Cancelled) {
        std::vector<ScoreResult> cancelled(
            static_cast<std::size_t>(request.continuation_count),
            cancelled_score_result());
        add_shared_prompt_work(cancelled, shared_prefill_ns, fed);
        return cancelled;
    }
    const auto prompt_norm = detail::log_softmax_stats(logits.data(), vocab);
    typename ModelT::Snapshot snapshot;
    if (needs_state && !model.save_state(state, &snapshot)) {
        return fail("save_state failed");
    }

    std::vector<ScoreResult> results;
    results.reserve(static_cast<std::size_t>(request.continuation_count));
    std::vector<float> rows;
    for (int i = 0; i < request.continuation_count; ++i) {
        if (i > 0) {
            if (request.cancel && request.cancel()) {
                for (int j = i; j < request.continuation_count; ++j) {
                    results.push_back(cancelled_score_result());
                }
                add_shared_prompt_work(results, shared_prefill_ns, fed);
                return results;
            }
            if (needs_state && !model.restore_state(&state, snapshot)) {
                return fail("restore_state failed");
            }
        }
        auto result = score_with_state(
            model, &state, logits.data(), prompt_norm,
            request.continuations[i].tokens, request.continuations[i].length,
            &rows, request.cancel, error);
        if (!result) return std::nullopt;
        const bool cancelled = result->cancelled;
        results.push_back(std::move(*result));
        if (cancelled) {
            for (int j = i + 1; j < request.continuation_count; ++j) {
                results.push_back(cancelled_score_result());
            }
            add_shared_prompt_work(results, shared_prefill_ns, fed);
            return results;
        }
    }
    add_shared_prompt_work(results, shared_prefill_ns, fed);
    return results;
}
}  // namespace instinct::frontend
