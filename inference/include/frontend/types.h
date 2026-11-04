#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace instinct::frontend {
// Upper bound on request-level samples; each one is a full generation.
inline constexpr int kMaxGenerateSamples = 16;
// Upper bound on continuations scored against one prompt.
inline constexpr int kMaxScoreContinuations = 16;
// Upper bound on request-level timeouts (24 hours); 0 disables.
inline constexpr int kMaxTimeoutMs = 86400000;
// The request-head cap, terminator included. Fixed for the transport rather
// than derived from the model: the parser needs one bounded buffer whatever the
// context length, and a client reads the number from /model instead of guessing
// it. It bounds the head only -- a token list belongs in a POST body, which is
// capped separately by request_body_limit.
inline constexpr std::size_t kMaxHeaderBytes = 64 * 1024;

struct SamplingParams {
    float temperature = 1.0f;
    int top_k = 0;
    float top_p = 1.0f;
    std::uint64_t seed = 0;
    // Repetition penalties; see runtime::SamplerConfig for the definitions.
    int penalty_last_n = 0;      // 0 disables
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    // Min-p truncation; see runtime::SamplerConfig for the definition.
    float min_p = 0.0f;
    // Per-token logit additions; see runtime::SamplerConfig.
    std::vector<std::pair<std::int32_t, float>> logit_bias{};
    // Typical sampling; see runtime::SamplerConfig. 1 disables.
    float typical_p = 1.0f;
};

// Deterministic argmax: the sampler keeps only the highest logit.
inline const SamplingParams kGreedySampling{0.0f, 0, 1.0f, 0};

// True when temperature and truncation make the sampler a deterministic argmax
// (temperature 0 ignores top-k/top-p/min-p and the seed).
inline bool is_greedy_truncation(const SamplingParams& params) {
    return params.temperature == 0.0f && params.top_k == 0 && params.top_p == 1.0f &&
           params.min_p == 0.0f && params.typical_p == 1.0f;
}

// True when penalties or logit bias alter the logits.
inline bool has_logit_processors(const SamplingParams& params) {
    return params.penalty_last_n != 0 || params.penalty_repeat != 1.0f ||
           params.penalty_freq != 0.0f || params.penalty_present != 0.0f ||
           !params.logit_bias.empty();
}

// True when the parameters select kGreedySampling's behavior (seed ignored).
inline bool is_greedy(const SamplingParams& params) {
    return is_greedy_truncation(params) && !has_logit_processors(params);
}

// Group sampling needs a stochastic stream; temperature 0 repeats one argmax.
inline bool supports_group_sampling(const SamplingParams& params) {
    return params.temperature > 0.0f;
}

// True when `token` appears in a request's stop-token list.
inline bool is_stop_token(const std::vector<std::int32_t>& tokens,
                          std::int32_t token) {
    return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

// True when every token ID fits in [0, vocab).
inline bool token_ids_in_range(const std::vector<std::int32_t>& tokens,
                               std::int64_t vocab) {
    return std::all_of(tokens.begin(), tokens.end(), [vocab](std::int32_t token) {
        return token >= 0 && token < vocab;
    });
}

inline bool token_ids_in_range(const std::int32_t* tokens, int count,
                               std::int64_t vocab) {
    for (int i = 0; i < count; ++i) {
        if (tokens[i] < 0 || tokens[i] >= vocab) return false;
    }
    return true;
}

// True when every logit-bias token ID fits in [0, vocab).
inline bool logit_bias_in_range(
    const std::vector<std::pair<std::int32_t, float>>& biases, std::int64_t vocab) {
    return std::all_of(biases.begin(), biases.end(), [vocab](const auto& entry) {
        return entry.first >= 0 && entry.first < vocab;
    });
}

// One sampled token plus whether it terminated the sequence.
struct StepResult {
    std::int32_t token = 0;
    float logprob = 0.0f;
    bool hit_eos = false;  // this token is the configured EOS
    bool done = false;     // hit_eos, a stop token, or max_new_tokens reached
};

enum class FinishReason {
    None,
    Eos,
    Stop,  // a request-specified stop token
    MaxTokens,
    Cancelled,
};

struct SpeculativeCounts {
    std::size_t drafts = 0;    // K=1: one draft token per attempt
    std::size_t accepted = 0;  // draft argmax matched the main model
};

struct GenerateResult {
    std::vector<std::int32_t> tokens;  // generated only; equals logprobs in size
    std::vector<float> logprobs;
    FinishReason finish_reason = FinishReason::None;
    // Engaged by the MTP driver, including a speculative request that ends
    // before its first draft step; nullopt for the plain sampler.
    std::optional<SpeculativeCounts> speculative;
    // Wall-clock prompt-preparation and decode time for this result.
    // prefill_ns covers chunked prefill, a cache clone plus any suffix
    // prefill, or the cache fill on a miss. Callback and network time are
    // excluded. Both stay 0 when the request is cancelled before that phase.
    std::uint64_t prefill_ns = 0;
    std::uint64_t decode_ns = 0;
    // Model forward iterations run during decode. One speculative verify step
    // counts once even though it runs MTP plus a two-token verify.
    std::uint32_t decode_steps = 0;
    // Prompt tokens this result's own model calls forwarded: the whole prompt,
    // a prefix hit's suffix, or the chunks that ran before a cancellation
    // stopped the prompt partway. 0 for an exact cache hit, and for a group
    // sample that cloned its predecessor's completed prompt. Summed over a
    // request's results it is the prompt work that request did -- which is why
    // the counter lives here instead of being inferred by the caller, who
    // cannot see a decode-phase cancellation that still fed the whole prompt.
    std::uint32_t prompt_fed = 0;
};

// Request-level timing and token counts for one /generate response. Prompt
// work includes cache fill, clone, and suffix prefill; n>1 sums the per-sample
// decode work. Counts are exact once prompt preparation completes; a prompt
// cancelled mid-prefill may leave prompt_n/cache_n at 0 while prompt_ns still
// records the elapsed work.
struct RequestTimings {
    std::uint32_t prompt_n = 0;     // prompt tokens forwarded this request
    std::uint32_t cache_n = 0;      // prompt tokens reused without forwarding
    std::uint32_t predicted_n = 0;  // generated tokens across all results
    std::uint32_t decode_steps = 0;
    std::uint64_t queue_ns = 0;  // admission -> executor start
    std::uint64_t prompt_ns = 0;
    std::uint64_t predicted_ns = 0;
};

struct ScoreResult {
    std::vector<float> logprobs;  // one per scored continuation token
    // True when request cancellation stopped scoring; logprobs are partial.
    bool cancelled = false;
    // Prompt preparation (plain prefill or cache clone plus suffix prefill) and
    // teacher-forced forward time for this continuation. A batch's shared
    // prompt prefill is attributed to the first result.
    std::uint64_t prefill_ns = 0;
    std::uint64_t score_ns = 0;
    // Continuation tokens fed through forward_all_logits (rows). The first
    // token of each continuation is scored from prompt logits without a
    // forward; chunks that completed before a cancel still count.
    std::uint32_t forwarded_tokens = 0;
    // Prompt tokens this result's own model calls forwarded, on the same terms
    // as GenerateResult::prompt_fed. A batch's shared prompt prefill lands on
    // the first result.
    std::uint32_t prompt_fed = 0;

    // Sum in double, so callers see the same value the scorer accumulated.
    float total_logprob() const {
        double total = 0.0;
        for (const float logprob : logprobs) total += logprob;
        return static_cast<float>(total);
    }
};

// Request-level timing and counts for one /score response. Prompt work includes
// cache fill, clone, and suffix prefill; scored_n/scored_ns sum all candidates.
// scored_n includes the first token scored from prompt logits without a
// forward, and scored_ns excludes the per-row log-softmax, so the pair is not a
// throughput rate. A prompt cancelled mid-prefill may leave prompt_n/cache_n at
// 0 while prompt_ns still records the elapsed work.
struct ScoreTimings {
    std::uint32_t prompt_n = 0;  // prompt tokens forwarded this request
    std::uint32_t cache_n = 0;   // prompt tokens reused without forwarding
    std::uint32_t scored_n = 0;  // continuation tokens scored (first is free)
    std::uint32_t forwarded_n = 0;  // continuation rows fed through forward
    std::uint64_t queue_ns = 0;  // admission -> executor start
    std::uint64_t prompt_ns = 0;
    std::uint64_t scored_ns = 0;  // forward_all_logits time, no log-softmax
};

inline ScoreResult cancelled_score_result(std::uint64_t prefill_ns = 0,
                                          std::uint32_t prompt_fed = 0) {
    ScoreResult result;
    result.cancelled = true;
    result.prefill_ns = prefill_ns;
    result.prompt_fed = prompt_fed;
    return result;
}

// Prompt tokens a request's results forwarded: the samples' own counts summed.
// A group feeds its prompt once, so only the sample that ran the prefill
// contributes; the padded results of a cancelled group contribute nothing.
template <typename Result>
inline std::uint32_t total_prompt_fed(const std::vector<Result>& results) {
    std::uint32_t fed = 0;
    for (const Result& result : results) fed += result.prompt_fed;
    return fed;
}

inline const char* finish_reason_name(FinishReason reason) {
    switch (reason) {
        case FinishReason::Eos: return "eos";
        case FinishReason::Stop: return "stop";
        case FinishReason::MaxTokens: return "max_tokens";
        case FinishReason::Cancelled: return "cancelled";
        case FinishReason::None: break;
    }
    return "none";
}
}  // namespace instinct::frontend
