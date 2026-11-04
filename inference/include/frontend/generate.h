#pragma once

#include "frontend/session.h"
#include "frontend/types.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace instinct::frontend {
// 128 keeps the per-chunk activation buffers small (~5 MB) while cutting the
// forward-boundary overhead: a 128-token prompt is 0.375 s vs 0.397 s at 64,
// and a 256-token prompt 0.751 s vs 0.791 s.
inline constexpr int kDefaultPrefillChunk = 128;

enum class PrefillOutcome { Complete, Cancelled, Failed };

// Elapsed steady-clock time, used for GenerateResult's prefill/decode split.
inline std::uint64_t elapsed_ns(std::chrono::steady_clock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
}

// The one tail both chunked-prefill loops end on: report what was accepted and
// decide the outcome from it. Shared so the rule (a failed chunk reports the
// chunks before it; anything short of the prompt is a cancellation) cannot be
// changed in one loop and missed in the other.
inline PrefillOutcome finish_prefill(int forwarded, int prompt_len, bool failed,
                                     std::uint32_t* fed) {
    if (fed != nullptr) *fed = static_cast<std::uint32_t>(forwarded);
    if (failed) return PrefillOutcome::Failed;
    return forwarded == prompt_len ? PrefillOutcome::Complete
                                   : PrefillOutcome::Cancelled;
}

// Feeds a prompt through chunked prefill; the final chunk computes logits.
// `cancel` is checked before each chunk, so an abandoned request stops within
// one chunk instead of after the whole prompt. `fed`, when given, receives the
// prompt tokens this call forwarded on every return path: the whole prompt on
// completion, the accepted chunks before a cancellation or a failure.
template <typename ModelT>
PrefillOutcome prefill_prompt_cancellable(Session<ModelT>& session,
                                          const std::int32_t* prompt, int prompt_len,
                                          int chunk,
                                          const std::function<bool()>& cancel = {},
                                          std::string* error = nullptr,
                                          std::uint32_t* fed = nullptr) {
    const int start = session.position();
    bool failed = false;
    for (int begin = 0; begin < prompt_len; begin += chunk) {
        if (cancel && cancel()) break;
        const int count = std::min(chunk, prompt_len - begin);
        const bool last = begin + count == prompt_len;
        if (!session.prefill(prompt + begin, count, last, error)) {
            failed = true;
            break;
        }
    }
    // The session's own position is what was fed, so the count cannot claim a
    // chunk the model never accepted.
    return finish_prefill(session.position() - start, prompt_len, failed, fed);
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
    // Greedy MTP draft strategy. generate_stream and
    // generate_from_prefilled_stream dispatch it; group sampling rejects it
    // because every sample would follow the same draft.
    bool speculative = false;
};

// The request contract: fields that must be present and positive, and the
// prompt plus generation budget fitting the model's context -- that is what a
// session reserves and the KV cache grows into. The generation drivers take the
// model, so the budget bound lives with them rather than in each front door;
// the CLI's generate paths therefore refuse exactly what a server client does.
template <typename ModelT>
bool validate_request(const ModelT& model, const GenerateRequest& request,
                      std::string* error = nullptr) {
    if (request.prompt == nullptr || request.prompt_len <= 0 ||
        request.max_new_tokens <= 0 || request.prefill_chunk <= 0) {
        if (error != nullptr) *error = "invalid prompt, max_new_tokens, or prefill_chunk";
        return false;
    }
    if (static_cast<std::int64_t>(request.prompt_len) + request.max_new_tokens >
        static_cast<std::int64_t>(model.config().context_length)) {
        if (error != nullptr) *error = "prompt + max_new_tokens exceeds context_length";
        return false;
    }
    return true;
}

// Prompt-only entry points (a cache fill whose source is never decoded) have no
// generation budget: only the prompt itself must fit. Score legitimately fills
// the whole context, so the bound is `prompt <= context`, not
// `prompt + max_new_tokens <= context`.
template <typename ModelT>
bool validate_prefill_request(const ModelT& model,
                              const GenerateRequest& request,
                              std::string* error = nullptr) {
    if (request.prompt == nullptr || request.prompt_len <= 0 ||
        request.prefill_chunk <= 0) {
        if (error != nullptr) *error = "invalid prompt or prefill_chunk";
        return false;
    }
    if (static_cast<std::int64_t>(request.prompt_len) >
        static_cast<std::int64_t>(model.config().context_length)) {
        if (error != nullptr) *error = "prompt exceeds context_length";
        return false;
    }
    return true;
}

inline bool always_continue(const StepResult&) { return true; }

// The request contract for n > 1, in one place because both drivers enforce it
// (generate_samples on the serial path, InterleavedSessions' submit). Refused
// here rather than at the HTTP layer, so a caller of the frontend gets the same
// answer as a client of the server.
inline bool validate_samples(const GenerateRequest& request, int samples,
                             std::string* error) {
    const auto refuse = [&](const char* message) {
        if (error != nullptr) *error = message;
        return false;
    };
    if (samples <= 0) return refuse("samples must be positive");
    // Temperature 0 would repeat one deterministic output, and speculative
    // drafting would give every sample the same draft.
    if (samples > 1 && !supports_group_sampling(request.sampling)) {
        return refuse("samples > 1 requires temperature > 0");
    }
    if (samples > 1 && request.speculative) {
        return refuse("speculative does not support samples > 1");
    }
    return true;
}

// Sample i's sampling: the group's parameters with the seed offset, so a fixed
// seed reproduces the whole group and every sample is independent.
inline SamplingParams sample_params(const GenerateRequest& request, int index) {
    SamplingParams sampling = request.sampling;
    sampling.seed += static_cast<std::uint64_t>(index);
    return sampling;
}

inline GenerateResult cancelled_result(std::uint64_t prefill_ns = 0,
                                       std::uint32_t prompt_fed = 0) {
    GenerateResult result{{}, {}, FinishReason::Cancelled, std::nullopt};
    result.prefill_ns = prefill_ns;
    result.prompt_fed = prompt_fed;
    return result;
}

inline GenerateResult cancelled_speculative_result(std::uint64_t prefill_ns = 0,
                                                  std::uint32_t prompt_fed = 0) {
    GenerateResult result = cancelled_result(prefill_ns, prompt_fed);
    result.speculative = SpeculativeCounts{};
    return result;
}

// Stamps prompt-preparation work onto a decode result, if it has one.
template <typename Result>
std::optional<Result> with_prompt_work(std::optional<Result> result,
                                       std::uint64_t prefill_ns,
                                       std::uint32_t prompt_fed) {
    if (result) {
        result->prefill_ns = prefill_ns;
        result->prompt_fed = prompt_fed;
    }
    return result;
}

// Attributes request-level prompt work (a shared cache fill or group prefill)
// to the first result; summing results then gives the request's prompt work.
template <typename Result>
void add_shared_prompt_work(std::vector<Result>& results,
                            std::uint64_t prefill_ns,
                            std::uint32_t prompt_fed) {
    if (results.empty()) return;
    results.front().prefill_ns += prefill_ns;
    results.front().prompt_fed += prompt_fed;
}

// Constructs the Session for one sampling configuration, mapping constructor
// validation errors to the request error channel.
template <typename ModelT>
std::optional<Session<ModelT>> make_session(const ModelT& model,
                                            const GenerateRequest& request,
                                            const SamplingParams& sampling,
                                            std::string* error = nullptr) {
    try {
        return Session<ModelT>(model, request.max_new_tokens, request.eos_token,
                               sampling, request.stop_tokens);
    } catch (const std::exception& exception) {
        if (error != nullptr) *error = exception.what();
        return std::nullopt;
    }
}

// Creates a Session and prefills the request prompt. The returned session has
// an empty generated history and is reusable as an adopt_prefilled source.
// `outcome` lets callers distinguish failure from cancellation; `fed` receives
// the prompt tokens this call forwarded (fewer than the prompt when a
// cancellation stopped it partway).
template <typename ModelT>
std::optional<Session<ModelT>> prefill_source(
    const ModelT& model, const GenerateRequest& request,
    PrefillOutcome* outcome, std::string* error = nullptr,
    std::uint32_t* fed = nullptr) {
    *outcome = PrefillOutcome::Failed;
    if (fed != nullptr) *fed = 0;
    if (!validate_prefill_request(model, request, error)) return std::nullopt;
    if (request.cancel && request.cancel()) {
        *outcome = PrefillOutcome::Cancelled;
        return std::nullopt;
    }
    auto session = make_session(model, request, request.sampling, error);
    if (!session) return std::nullopt;
    const PrefillOutcome prefill = prefill_prompt_cancellable(
        *session, request.prompt, request.prompt_len, request.prefill_chunk,
        request.cancel, error, fed);
    *outcome = prefill;
    if (prefill != PrefillOutcome::Complete) return std::nullopt;
    return session;
}

// Clones a cached prompt prefix into a new source session and prefills the
// request's remaining suffix, returning a full-prompt source. Used by the
// server to write extended prompts back into its LRU cache. `fed` receives the
// suffix tokens forwarded here (the adopted prefix was not).
template <typename ModelT>
std::optional<Session<ModelT>> prefill_from_prefix(
    const ModelT& model, const GenerateRequest& request,
    const Session<ModelT>& source, PrefillOutcome* outcome,
    std::string* error = nullptr, std::uint32_t* fed = nullptr) {
    *outcome = PrefillOutcome::Failed;
    if (fed != nullptr) *fed = 0;
    if (!validate_prefill_request(model, request, error)) return std::nullopt;
    const int prefix_len = source.position();
    if (prefix_len <= 0 || prefix_len >= request.prompt_len) {
        if (error != nullptr) *error = "cached prompt is not a strict prefix";
        return std::nullopt;
    }
    if (request.cancel && request.cancel()) {
        *outcome = PrefillOutcome::Cancelled;
        return std::nullopt;
    }
    auto session = make_session(model, request, request.sampling, error);
    if (!session) return std::nullopt;
    if (!session->adopt_prefix(source, request.prompt, prefix_len, error)) {
        return std::nullopt;
    }
    const PrefillOutcome prefill = prefill_prompt_cancellable(
        *session, request.prompt + prefix_len, request.prompt_len - prefix_len,
        request.prefill_chunk, request.cancel, error, fed);
    *outcome = prefill;
    if (prefill != PrefillOutcome::Complete) return std::nullopt;
    return session;
}

// Chunked prefill into a raw model state; only the last chunk computes logits.
// `fed`, when given, receives the prompt tokens this call forwarded on every
// return path. The state has no position counter of its own, so the loop keeps
// one.
template <typename ModelT, typename StateT>
PrefillOutcome prefill_forward_cancellable(const ModelT& model, StateT* state,
                                           const std::int32_t* prompt, int prompt_len,
                                           int chunk, float* logits,
                                           const std::function<bool()>& cancel = {},
                                           std::string* error = nullptr,
                                           std::uint32_t* fed = nullptr) {
    int forwarded = 0;
    bool failed = false;
    for (int begin = 0; begin < prompt_len; begin += chunk) {
        if (cancel && cancel()) break;
        const int count = std::min(chunk, prompt_len - begin);
        const bool last = begin + count == prompt_len;
        if (!model.forward(prompt + begin, count, state, last ? logits : nullptr,
                           error)) {
            failed = true;
            break;
        }
        forwarded += count;
    }
    return finish_prefill(forwarded, prompt_len, failed, fed);
}

template <typename ModelT, typename StateT>
bool prefill_forward(const ModelT& model, StateT* state, const std::int32_t* prompt,
                     int prompt_len, int chunk, float* logits,
                     std::string* error = nullptr) {
    return prefill_forward_cancellable(model, state, prompt, prompt_len, chunk, logits,
                                       {}, error) == PrefillOutcome::Complete;
}

// Prepares a raw prompt state and its last-token logits by prefilling. `fed`,
// when given, receives the prompt tokens this call forwarded.
template <typename ModelT, typename StateT>
PrefillOutcome prepare_prompt_state(
    const ModelT& model, const std::int32_t* prompt, int prompt_len,
    int prefill_chunk, StateT* state, std::vector<float>* logits,
    const std::function<bool()>& cancel, std::string* error = nullptr,
    std::uint32_t* fed = nullptr) {
    if (fed != nullptr) *fed = 0;
    if (cancel && cancel()) return PrefillOutcome::Cancelled;
    logits->resize(static_cast<std::size_t>(model.config().vocab_size));
    return prefill_forward_cancellable(model, state, prompt, prompt_len,
                                       prefill_chunk, logits->data(), cancel,
                                       error, fed);
}

// Same, from a prefilled source: clones an exact prompt's state/logits, or
// clones the prefix and prefills its suffix. need_state == false skips the
// clone when an exact source only has to provide logits. `logits` ends up
// sized to the vocabulary. `fed` receives the prompt tokens forwarded here, so
// an exact clone reports 0 and a prefix hit reports its suffix.
template <typename ModelT, typename StateT>
PrefillOutcome prepare_prompt_state(
    const ModelT& model, const std::int32_t* prompt, int prompt_len,
    int prefill_chunk, const Session<ModelT>& source, bool need_state,
    StateT* state, std::vector<float>* logits,
    const std::function<bool()>& cancel, std::string* error = nullptr,
    std::uint32_t* fed = nullptr) {
    if (fed != nullptr) *fed = 0;
    if (cancel && cancel()) return PrefillOutcome::Cancelled;
    const int prefix_len = source.position();
    if (prefix_len > prompt_len ||
        !source.matches_prompt(prompt, prefix_len)) {
        if (error != nullptr) *error = "cached prompt is not a request prefix";
        return PrefillOutcome::Failed;
    }
    const bool exact = prefix_len == prompt_len;
    if (exact && !need_state) {
        *logits = source.logits();
        return PrefillOutcome::Complete;
    }
    if (!source.clone_prefilled(state, exact ? logits : nullptr, error)) {
        return PrefillOutcome::Failed;
    }
    if (exact) return PrefillOutcome::Complete;
    logits->resize(static_cast<std::size_t>(model.config().vocab_size));
    return prefill_forward_cancellable(model, state, prompt + prefix_len,
                                       prompt_len - prefix_len, prefill_chunk,
                                       logits->data(), cancel, error, fed);
}

// Decode loop shared by generate_stream() and group sampling. The session must
// already hold a completed prompt; a cancel breaks before the next step and
// yields FinishReason::Cancelled. on_token returning false also stops.
template <typename ModelT, typename OnToken>
std::optional<GenerateResult> decode_prefilled(Session<ModelT>& session,
                                               const std::function<bool()>& cancel,
                                               OnToken&& on_token,
                                               std::string* error = nullptr) {
    std::uint64_t decode_ns = 0;
    std::uint32_t decode_steps = 0;
    while (!session.finished()) {
        if (cancel && cancel()) break;
        StepResult step;
        const auto started = std::chrono::steady_clock::now();
        if (!session.step(&step, error)) return std::nullopt;
        decode_ns += elapsed_ns(started);
        // A terminal token is sampled from the current logits and not decoded.
        if (!step.done) ++decode_steps;
        if (!on_token(step)) break;
    }
    GenerateResult result;
    result.tokens = session.tokens();
    result.logprobs = session.logprobs();
    result.finish_reason = session.finished() ? session.finish_reason()
                                               : FinishReason::Cancelled;
    result.decode_ns = decode_ns;
    result.decode_steps = decode_steps;
    return result;
}

template <typename ModelT, typename OnToken>
std::optional<GenerateResult> generate_speculative_stream(
    const ModelT& model, const GenerateRequest& request, OnToken&& on_token,
    std::string* error = nullptr);

// Same driver starting from a cached, fully prefilled prompt source.
template <typename ModelT, typename OnToken>
std::optional<GenerateResult> generate_speculative_stream(
    const ModelT& model, const GenerateRequest& request,
    const Session<ModelT>& source, OnToken&& on_token,
    std::string* error = nullptr);

// Adopts a completed prompt from a previously prefilled source session and
// decodes with this request's sampler. If source.position() equals prompt_len
// the source prompt must match exactly; if it is shorter, it must be an exact
// token prefix and the remaining suffix is prefilled here. Both paths verify
// the token fingerprint. With request.speculative the MTP driver clones the
// source state/logits instead of using the sampler; n>1 requests cannot take
// this path. on_token follows generate_stream's contract: returning false
// stops, exceptions propagate, and the result is Cancelled unless the token
// also ended the sequence.
template <typename ModelT, typename OnToken>
std::optional<GenerateResult> generate_from_prefilled_stream(
    const ModelT& model, const GenerateRequest& request,
    const Session<ModelT>& source, OnToken&& on_token,
    std::string* error = nullptr) {
    if (request.speculative) {
        return generate_speculative_stream(
            model, request, source, std::forward<OnToken>(on_token), error);
    }
    if (!validate_request(model, request, error)) return std::nullopt;
    const int prefix_len = source.position();
    if (prefix_len <= 0 || prefix_len > request.prompt_len) {
        if (error != nullptr) *error = "cached prompt is not a request prefix";
        return std::nullopt;
    }
    if (request.cancel && request.cancel()) return cancelled_result();
    auto session = make_session(model, request, request.sampling, error);
    if (!session) return std::nullopt;
    const auto prefill_started = std::chrono::steady_clock::now();
    PrefillOutcome prefill = PrefillOutcome::Complete;
    std::uint32_t fed = 0;
    if (prefix_len == request.prompt_len) {
        if (!session->adopt_prefilled(source, request.prompt, prefix_len, error)) {
            return std::nullopt;
        }
    } else {
        if (!session->adopt_prefix(source, request.prompt, prefix_len, error)) {
            return std::nullopt;
        }
        prefill = prefill_prompt_cancellable(
            *session, request.prompt + prefix_len, request.prompt_len - prefix_len,
            request.prefill_chunk, request.cancel, error, &fed);
        if (prefill == PrefillOutcome::Failed) return std::nullopt;
    }
    const std::uint64_t prefill_ns = elapsed_ns(prefill_started);
    if (prefill == PrefillOutcome::Cancelled) {
        return cancelled_result(prefill_ns, fed);
    }
    return with_prompt_work(
        decode_prefilled(*session, request.cancel,
                         std::forward<OnToken>(on_token), error),
        prefill_ns, fed);
}

template <typename ModelT>
std::optional<GenerateResult> generate_from_prefilled(
    const ModelT& model, const GenerateRequest& request,
    const Session<ModelT>& source, std::string* error = nullptr) {
    return generate_from_prefilled_stream(
        model, request, source, always_continue, error);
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
    if (request.speculative) {
        return generate_speculative_stream(
            model, request, std::forward<OnToken>(on_token), error);
    }
    if (!validate_request(model, request, error)) return std::nullopt;
    if (request.cancel && request.cancel()) return cancelled_result();
    auto session = make_session(model, request, request.sampling, error);
    if (!session) return std::nullopt;
    // Intermediate prompt chunks skip the final norm and lm_head. A cancel
    // during prefill returns the (possibly empty) result marked Cancelled.
    const auto prefill_started = std::chrono::steady_clock::now();
    std::uint32_t fed = 0;
    const auto prefill = prefill_prompt_cancellable(
        *session, request.prompt, request.prompt_len, request.prefill_chunk,
        request.cancel, error, &fed);
    const std::uint64_t prefill_ns = elapsed_ns(prefill_started);
    if (prefill == PrefillOutcome::Failed) return std::nullopt;
    if (prefill == PrefillOutcome::Cancelled) {
        return cancelled_result(prefill_ns, fed);
    }
    return with_prompt_work(
        decode_prefilled(*session, request.cancel,
                         std::forward<OnToken>(on_token), error),
        prefill_ns, fed);
}

// The one wording for "this checkpoint has no draft head": the frontend and the
// server's parse-time mirror both report it, and a client may branch on the
// text, so the two cannot drift apart.
inline constexpr std::string_view kNoDraftHeadError = "model has no MTP draft head";

// Validation shared by the raw and cached-prompt MTP entry points. Raw argmax
// requires the sampler configuration to be exactly greedy. The model must also
// carry a draft head: without one every step would fail inside the first
// decode, far past the point where a client could act on it.
template <typename ModelT>
bool validate_speculative_request(const ModelT& model, const GenerateRequest& request,
                                  std::string* error) {
    if (!validate_request(model, request, error)) return false;
    if (!model.has_draft_head()) {
        if (error != nullptr) *error = kNoDraftHeadError;
        return false;
    }
    if (!is_greedy(request.sampling)) {
        if (error != nullptr) {
            *error =
                "speculative generation requires raw greedy sampling "
                "(no truncation knobs or logit processors)";
        }
        return false;
    }
    const int vocab = static_cast<int>(model.config().vocab_size);
    if (request.eos_token >= vocab) {
        if (error != nullptr) *error = "eos_token is out of range";
        return false;
    }
    if (!token_ids_in_range(request.stop_tokens, vocab)) {
        if (error != nullptr) *error = "stop token is out of range";
        return false;
    }
    return true;
}

// Greedy K=1 decode loop shared by both entry points. `logits` is the
// next-token distribution for `state` and is overwritten in place. `state` is
// only touched when a speculative step runs (max_new_tokens > 1). EOS is
// included in the result and the callback runs per emitted token; returning
// false cancels unless the token also ended the sequence (same contract as
// generate_stream).
template <typename ModelT, typename StateT, typename OnToken>
std::optional<GenerateResult> speculative_decode(
    const ModelT& model, const GenerateRequest& request, StateT* state,
    float* logits, OnToken&& on_token, std::string* error) {
    const int vocab = static_cast<int>(model.config().vocab_size);
    typename ModelT::Snapshot scratch;
    const auto argmax = [vocab](const float* values) {
        return static_cast<std::int32_t>(
            std::max_element(values, values + vocab) - values);
    };
    std::vector<std::int32_t> generated;
    std::vector<float> logprobs;
    std::size_t drafts = 0;
    std::size_t accepted_drafts = 0;
    std::uint64_t decode_ns = 0;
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
        const auto started = std::chrono::steady_clock::now();
        if (request.max_new_tokens - static_cast<int>(generated.size()) == 1) {
            tokens[0] = argmax(logits);
            count = 1;
        } else {
            bool accepted = false;
            if (!model.speculative_step(logits, state, &scratch, logits, tokens,
                                        &accepted, error)) {
                return std::nullopt;
            }
            ++drafts;
            if (accepted) ++accepted_drafts;
        }
        decode_ns += elapsed_ns(started);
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
    result.speculative = SpeculativeCounts{drafts, accepted_drafts};
    result.decode_ns = decode_ns;
    result.decode_steps = static_cast<std::uint32_t>(drafts);
    return result;
}

// Greedy-only speculative generation with the MTP draft head. The model must
// expose Snapshot plus forward/speculative_step; Model and DeviceModel do.
template <typename ModelT, typename OnToken>
std::optional<GenerateResult> generate_speculative_stream(
    const ModelT& model, const GenerateRequest& request, OnToken&& on_token,
    std::string* error) {
    if (!validate_speculative_request(model, request, error)) return std::nullopt;
    auto state = model.new_state();
    std::vector<float> logits;
    const auto prefill_started = std::chrono::steady_clock::now();
    std::uint32_t fed = 0;
    const auto prefill = prepare_prompt_state(
        model, request.prompt, request.prompt_len, request.prefill_chunk,
        &state, &logits, request.cancel, error, &fed);
    const std::uint64_t prefill_ns = elapsed_ns(prefill_started);
    if (prefill == PrefillOutcome::Failed) return std::nullopt;
    if (prefill == PrefillOutcome::Cancelled) {
        return cancelled_speculative_result(prefill_ns, fed);
    }
    return with_prompt_work(
        speculative_decode(model, request, &state, logits.data(),
                           std::forward<OnToken>(on_token), error),
        prefill_ns, fed);
}

// Cached-prompt variant: clones the source state/logits and prefills only the
// suffix when the source is a strict prefix. The source fingerprint must match
// the request tokens it covers.
template <typename ModelT, typename OnToken>
std::optional<GenerateResult> generate_speculative_stream(
    const ModelT& model, const GenerateRequest& request,
    const Session<ModelT>& source, OnToken&& on_token, std::string* error) {
    if (!validate_speculative_request(model, request, error)) return std::nullopt;
    auto state = model.new_state();
    std::vector<float> logits;
    const auto prefill_started = std::chrono::steady_clock::now();
    std::uint32_t fed = 0;
    const auto prefill = prepare_prompt_state(
        model, request.prompt, request.prompt_len, request.prefill_chunk,
        source, request.max_new_tokens > 1, &state, &logits, request.cancel,
        error, &fed);
    const std::uint64_t prefill_ns = elapsed_ns(prefill_started);
    if (prefill == PrefillOutcome::Failed) return std::nullopt;
    if (prefill == PrefillOutcome::Cancelled) {
        return cancelled_speculative_result(prefill_ns, fed);
    }
    return with_prompt_work(
        speculative_decode(model, request, &state, logits.data(),
                           std::forward<OnToken>(on_token), error),
        prefill_ns, fed);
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
// If prefilled_source is non-null it must have been prefilled with exactly
// request.prompt; it is borrowed, never mutated, and skips prefill (adopt
// verifies the prompt fingerprint per sample). Otherwise the prompt is
// prefilled once internally. Samples > 1 clone the source state per sample;
// samples == 1 stays on the plain generate() path when no source is supplied.
// Cancellation is checked before each sample and per decode step; a cancelled
// sample ends early and later samples return an empty Cancelled result.
template <typename ModelT>
std::optional<std::vector<GenerateResult>> generate_samples(
    const ModelT& model, const GenerateRequest& request, int samples,
    std::string* error = nullptr,
    const Session<ModelT>* prefilled_source = nullptr) {
    if (!validate_samples(request, samples, error)) return std::nullopt;
    if (!validate_request(model, request, error)) return std::nullopt;
    if (request.cancel && request.cancel()) {
        std::vector<GenerateResult> cancelled(
            static_cast<std::size_t>(samples), cancelled_result());
        return cancelled;
    }
    if (samples == 1) {
        auto result = prefilled_source != nullptr
                          ? generate_from_prefilled(model, request,
                                                    *prefilled_source, error)
                          : generate(model, request, error);
        if (!result) return std::nullopt;
        return std::vector<GenerateResult>{std::move(*result)};
    }

    std::optional<Session<ModelT>> local_source;
    const Session<ModelT>* source = prefilled_source;
    std::uint64_t shared_prefill_ns = 0;
    std::uint32_t shared_prompt_fed = 0;
    if (source == nullptr) {
        PrefillOutcome prefill = PrefillOutcome::Failed;
        const auto prefill_started = std::chrono::steady_clock::now();
        auto prefilled = prefill_source(model, request, &prefill, error,
                                        &shared_prompt_fed);
        shared_prefill_ns = elapsed_ns(prefill_started);
        if (prefill == PrefillOutcome::Failed) return std::nullopt;
        if (prefill == PrefillOutcome::Cancelled) {
            std::vector<GenerateResult> cancelled(
                static_cast<std::size_t>(samples), cancelled_result());
            add_shared_prompt_work(cancelled, shared_prefill_ns, shared_prompt_fed);
            return cancelled;
        }
        local_source.emplace(std::move(*prefilled));
        source = &*local_source;
    }

    std::vector<GenerateResult> results;
    results.reserve(static_cast<std::size_t>(samples));
    GenerateRequest sample = request;
    for (int i = 0; i < samples; ++i) {
        sample.sampling = sample_params(request, i);
        if (request.cancel && request.cancel()) {
            results.push_back(cancelled_result());
            continue;
        }
        auto result = generate_from_prefilled(model, sample, *source, error);
        if (!result) return std::nullopt;
        results.push_back(std::move(*result));
    }
    // The internally shared prefill is request-level work; attribute it to the
    // first sample so summing results gives the request's prompt work.
    add_shared_prompt_work(results, shared_prefill_ns, shared_prompt_fed);
    return results;
}
}  // namespace instinct::frontend
