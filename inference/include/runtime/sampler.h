#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace instinct::runtime {
// Token sampler for one sequence. Temperature 0 is greedy; otherwise logits are
// scaled by 1/temperature, truncated by top-k and top-p, and sampled from the
// resulting categorical distribution. Ties are broken by the lower token index.
struct SamplerConfig {
    float temperature = 1.0f;  // 0 = greedy; finite and >= 0
    int top_k = 0;             // 0 disables
    float top_p = 1.0f;        // (0, 1]; 1 disables
    std::uint64_t seed = 0;    // consumed by the constructor
};

struct SampleResult {
    std::int32_t token = 0;
    // Log probability under the sampling distribution after temperature and
    // truncation. Greedy returns 0 because its policy is deterministic.
    float logprob = 0.0f;
};

class Sampler {
public:
    // Throws std::invalid_argument when the config is out of range.
    explicit Sampler(SamplerConfig config);

    // Returns a token in [0, vocab). Throws std::invalid_argument for a null
    // buffer, non-positive vocab, or non-finite logits. Not thread-safe; use one
    // Sampler per sequence. The RNG state belongs to this sequence and is moved,
    // not copied.
    SampleResult sample(const float* logits, int vocab);

    Sampler(Sampler&&) noexcept = default;
    Sampler& operator=(Sampler&&) noexcept = default;
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

private:
    struct Candidate {
        float logit;
        std::int32_t index;
    };

    SamplerConfig config_;
    std::mt19937_64 rng_;
    std::vector<Candidate> candidates_;
};
}  // namespace instinct::runtime
