#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace instinct::frontend {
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
};

// Deterministic argmax: the sampler keeps only the highest logit.
inline constexpr SamplingParams kGreedySampling{0.0f, 0, 1.0f, 0};

// True when the parameters select kGreedySampling's behavior (seed ignored).
inline bool is_greedy(const SamplingParams& params) {
    return params.temperature == 0.0f && params.top_k == 0 && params.top_p == 1.0f &&
           params.penalty_last_n == 0 && params.penalty_repeat == 1.0f &&
           params.penalty_freq == 0.0f && params.penalty_present == 0.0f &&
           params.min_p == 0.0f;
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

struct GenerateResult {
    std::vector<std::int32_t> tokens;  // generated only; equals logprobs in size
    std::vector<float> logprobs;
    FinishReason finish_reason = FinishReason::None;
};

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
