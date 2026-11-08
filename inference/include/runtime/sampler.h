#pragma once

#include <cstdint>
#include <deque>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instinct::runtime {
// Token sampler for one sequence. Temperature 0 is greedy; otherwise logits are
// scaled by 1/temperature, truncated by top-k, top-p and min-p, and sampled
// from the resulting categorical distribution. Ties are broken by the lower
// token index.
struct SamplerConfig {
    float temperature = 1.0f;  // 0 = greedy; finite and >= 0
    int top_k = 0;             // 0 disables
    float top_p = 1.0f;        // (0, 1]; 1 disables
    std::uint64_t seed = 0;    // consumed by the constructor

    // Repetition penalties over the last `penalty_last_n` accepted tokens,
    // using llama.cpp's definitions: repeat divides logits of repeated tokens
    // (multiplies non-positive ones), frequency subtracts count * freq, and
    // presence subtracts `present` once for any repeat. 0 / 1 / 0 / 0 disable.
    int penalty_last_n = 0;     // 0 disables all three
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;

    // Keep tokens whose probability is at least min_p times the maximum
    // probability (llama.cpp's definition); 0 disables. Appended after the
    // penalty fields so existing positional initializers keep their meaning.
    float min_p = 0.0f;

    // Added to the token's logit before penalties and truncation. Token IDs
    // are checked against the vocab at sample time; duplicates add together.
    std::vector<std::pair<std::int32_t, float>> logit_bias{};

    // Typical sampling applied to the already-truncated set: keep the tokens
    // whose -log p is closest to the set entropy until cumulative p >=
    // typical_p. 1 disables. Appended last for positional compatibility.
    float typical_p = 1.0f;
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

    // Records `token` in the repetition-penalty window. Prompt tokens must be
    // fed here before the first sample(); sample() records its own result.
    // No-op when penalty_last_n is 0.
    void accept(std::int32_t token);

    // Feeds a prompt chunk into the penalty window. Only its last
    // penalty_last_n tokens can survive, so earlier ones are skipped; a
    // no-op when penalties are disabled.
    void accept_prompt(const std::int32_t* tokens, int count);

    // Returns a token in [0, vocab). Throws std::invalid_argument for a null
    // buffer, non-positive vocab, or non-finite logits. Logit bias and
    // penalties are applied to a copy, so the caller's logits are never
    // modified. Not thread-safe;
    // use one Sampler per sequence. The RNG state belongs to this sequence and
    // is moved, not copied.
    SampleResult sample(const float* logits, int vocab);

    // True when sample() is a plain argmax: greedy temperature with no logit
    // bias and no penalties. Such a session can take a device-computed token
    // instead of sampling on the host. This is narrower than
    // frontend::is_greedy (which also checks the truncation knobs that never
    // run when temperature is 0).
    bool greedy() const {
        return config_.temperature == 0.0f && !penalized() &&
               config_.logit_bias.empty();
    }

    Sampler(Sampler&&) noexcept = default;
    Sampler& operator=(Sampler&&) noexcept = default;
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

private:
    struct Candidate {
        float logit;
        float weight;  // set for every retained token before sampling
        std::int32_t index;
    };

    bool penalized() const { return config_.penalty_last_n > 0; }
    // Feeds the chosen token into the penalty window and returns it.
    SampleResult record(SampleResult result);

    SamplerConfig config_;
    std::mt19937_64 rng_;
    std::vector<Candidate> candidates_;
    // Penalty state: the ring of recent tokens plus their counts, and the
    // adjusted logits buffer reused by every sample().
    std::deque<std::int32_t> recent_;
    std::unordered_map<std::int32_t, int> recent_counts_;
    std::vector<float> adjusted_;
};
}  // namespace instinct::runtime
