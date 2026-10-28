#pragma once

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
};

// Deterministic argmax: the sampler keeps only the highest logit.
inline constexpr SamplingParams kGreedySampling{0.0f, 0, 1.0f, 0};

// True when the parameters select kGreedySampling's behavior (seed ignored).
inline bool is_greedy(const SamplingParams& params) {
    return params.temperature == 0.0f && params.top_k == 0 && params.top_p == 1.0f &&
           params.penalty_last_n == 0 && params.penalty_repeat == 1.0f &&
           params.penalty_freq == 0.0f && params.penalty_present == 0.0f;
}

// One sampled token plus whether it terminated the sequence.
struct StepResult {
    std::int32_t token = 0;
    float logprob = 0.0f;
    bool hit_eos = false;  // this token is the configured EOS
    bool done = false;     // hit_eos or max_new_tokens reached
};

enum class FinishReason {
    None,
    Eos,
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
        case FinishReason::MaxTokens: return "max_tokens";
        case FinishReason::Cancelled: return "cancelled";
        case FinishReason::None: break;
    }
    return "none";
}
}  // namespace instinct::frontend
