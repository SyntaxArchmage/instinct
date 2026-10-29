#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace instinct::runtime {
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}
}  // namespace

SampleResult Sampler::record(SampleResult result) {
    accept(result.token);
    return result;
}

namespace {
// Candidates sorted eagerly for the top-p / min-p cutoffs; doubled when the
// retained prefix does not reach a cutoff.
constexpr int kAdaptiveSort = 256;
}  // namespace

Sampler::Sampler(SamplerConfig config) : config_(std::move(config)), rng_(config_.seed) {
    require(std::isfinite(config_.temperature) && config_.temperature >= 0.0f,
            "sampler: temperature must be finite and >= 0");
    require(config_.top_k >= 0, "sampler: top_k must be >= 0");
    require(config_.top_p > 0.0f && config_.top_p <= 1.0f,
            "sampler: top_p must be in (0, 1]");
    require(std::isfinite(config_.min_p) && config_.min_p >= 0.0f &&
                config_.min_p <= 1.0f,
            "sampler: min_p must be in [0, 1]");
    require(std::isfinite(config_.typical_p) && config_.typical_p >= 0.0f &&
                config_.typical_p <= 1.0f,
            "sampler: typical_p must be in [0, 1]");
    require(config_.penalty_last_n >= 0, "sampler: penalty_last_n must be >= 0");
    require(std::isfinite(config_.penalty_repeat) && config_.penalty_repeat > 0.0f,
            "sampler: penalty_repeat must be finite and > 0");
    require(std::isfinite(config_.penalty_freq) && std::isfinite(config_.penalty_present),
            "sampler: penalty_freq and penalty_present must be finite");
    for (const auto& [token, bias] : config_.logit_bias) {
        require(token >= 0, "sampler: logit bias token must be >= 0");
        require(std::isfinite(bias), "sampler: logit bias must be finite");
    }
}

void Sampler::accept_prompt(const std::int32_t* tokens, int count) {
    if (!penalized() || tokens == nullptr || count <= 0) return;
    const int begin =
        count > config_.penalty_last_n ? count - config_.penalty_last_n : 0;
    for (int i = begin; i < count; ++i) accept(tokens[i]);
}

void Sampler::accept(std::int32_t token) {
    if (!penalized()) return;
    require(token >= 0, "sampler: accepted token must be >= 0");
    if (static_cast<int>(recent_.size()) >= config_.penalty_last_n) {
        const std::int32_t oldest = recent_.front();
        recent_.pop_front();
        if (--recent_counts_[oldest] == 0) recent_counts_.erase(oldest);
    }
    recent_.push_back(token);
    ++recent_counts_[token];
}

SampleResult Sampler::sample(const float* logits, int vocab) {
    require(logits != nullptr, "sampler: logits is null");
    require(vocab > 0, "sampler: vocab must be positive");

    // Logit bias and penalties modify a private copy so the caller's logits
    // stay intact; the buffer is reused across calls and only filled when
    // either is active. Bias runs first, matching llama.cpp's sampler chain.
    if (penalized() || !config_.logit_bias.empty()) {
        adjusted_.assign(logits, logits + vocab);
        for (const auto& [token, bias] : config_.logit_bias) {
            if (token < vocab) adjusted_[static_cast<std::size_t>(token)] += bias;
        }
        for (const auto& [token, count] : recent_counts_) {
            if (token >= vocab) continue;
            float& value = adjusted_[static_cast<std::size_t>(token)];
            value = value <= 0.0f ? value * config_.penalty_repeat
                                  : value / config_.penalty_repeat;
            value -= static_cast<float>(count) * config_.penalty_freq +
                     config_.penalty_present;
        }
        logits = adjusted_.data();
    }

    float max_logit = logits[0];
    int best = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            throw std::invalid_argument("sampler: logits must be finite");
        }
        if (logits[i] > max_logit) {
            max_logit = logits[i];
            best = i;
        }
    }
    if (config_.temperature == 0.0f) return record({best, 0.0f});

    const bool truncate_k = config_.top_k > 0 && config_.top_k < vocab;
    const bool truncate_p = config_.top_p < 1.0f;
    const bool truncate_m = config_.min_p > 0.0f;
    const auto better = [](const Candidate& a, const Candidate& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.index < b.index;
    };
    const float inv_temperature = 1.0f / config_.temperature;
    const auto weight = [&](const Candidate& candidate) {
        return std::exp((candidate.logit - max_logit) * inv_temperature);
    };

    candidates_.resize(static_cast<std::size_t>(vocab));
    Candidate* candidates = candidates_.data();
    const auto draw = [&](int count, float mass) -> SampleResult {
        std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        const float target = uniform(rng_) * mass;
        float cumulative = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float value = candidates[i].weight;
            cumulative += value;
            if (target < cumulative) {
                return record({candidates[i].index, std::log(value / mass)});
            }
        }
        for (int i = count - 1; i >= 0; --i) {
            const float value = candidates[i].weight;
            if (value > 0.0f) {
                return record({candidates[i].index, std::log(value / mass)});
            }
        }
        throw std::logic_error("sampler: empty distribution");
    };

    const bool truncate_t = config_.typical_p < 1.0f;
    const auto finish = [&](int count, float mass) -> SampleResult {
        if (!truncate_t) return draw(count, mass);
        // Entropy over the truncated set, then sort by |-log p - H| and keep
        // the shortest prefix whose mass reaches typical_p. log p comes from
        // the logit directly, so only the walk's exp is needed.
        const double log_total = std::log(mass);
        double entropy = 0.0;
        for (int i = 0; i < count; ++i) {
            const double log_p =
                (static_cast<double>(candidates[i].logit) - max_logit) *
                    inv_temperature -
                log_total;
            entropy -= static_cast<double>(candidates[i].weight) / mass * log_p;
        }
        const auto typical_score = [&](const Candidate& candidate) {
            const double log_p =
                (static_cast<double>(candidate.logit) - max_logit) *
                    inv_temperature -
                log_total;
            return std::fabs(-log_p - entropy);
        };
        const auto typical_better = [&](const Candidate& a, const Candidate& b) {
            const double left = typical_score(a);
            const double right = typical_score(b);
            if (left != right) return left < right;
            return a.index < b.index;
        };
        // Same doubling invariant as the nucleus walk: partial_sort's first k
        // elements do not change when k grows.
        int sorted = std::min(kAdaptiveSort, count);
        std::partial_sort(candidates, candidates + sorted, candidates + count,
                          typical_better);
        const double target = static_cast<double>(config_.typical_p) * mass;
        double cumulative = 0.0;
        double typical_mass = 0.0;
        int kept = 0;
        while (true) {
            while (kept < sorted) {
                typical_mass += candidates[kept].weight;
                cumulative += candidates[kept].weight;
                ++kept;
                if (cumulative >= target) break;
            }
            if (cumulative >= target || sorted == count) break;
            sorted = std::min(sorted * 2, count);
            std::partial_sort(candidates, candidates + sorted, candidates + count,
                              typical_better);
        }
        return draw(kept, static_cast<float>(typical_mass));
    };

    // min-p alone is an order-independent threshold, so it needs neither a
    // sort nor a prefix walk. Compact the retained tokens in one pass and
    // sample directly; log-space compares avoid exp on dropped tokens.
    if (truncate_m && !truncate_p && !truncate_k) {
        const float log_min_p = std::log(config_.min_p);
        float mass = 0.0f;
        int retained = 0;
        for (int i = 0; i < vocab; ++i) {
            if ((logits[i] - max_logit) * inv_temperature < log_min_p) continue;
            const float value =
                std::exp((logits[i] - max_logit) * inv_temperature);
            candidates[retained] = {logits[i], value, i};
            mass += value;
            ++retained;
        }
        return finish(retained, mass);
    }

    for (int i = 0; i < vocab; ++i) {
        candidates[i] = {logits[i], 0.0f, i};
    }

    int keep = vocab;
    if (truncate_k) {
        keep = config_.top_k;
        std::partial_sort(candidates, candidates + keep, candidates + vocab, better);
    }

    // The nucleus is a prefix of the sorted candidates, so its threshold is p
    // times the mass of the whole retained range. That mass needs one pass over
    // the candidates; sorting is the expensive part, not this.
    float threshold = 0.0f;
    if (truncate_p) {
        float mass = 0.0f;
        for (int i = 0; i < keep; ++i) mass += weight(candidates[i]);
        threshold = config_.top_p * mass;
    }

    // Walk the sorted prefix until the nucleus or min-p cutoff ends it. With
    // both cutoffs disabled the whole keep range is taken. A cutoff over the
    // whole vocab only sorts ahead as far as needed: partial_sort's first k
    // elements do not change when k grows, so the walk can continue across
    // doublings without recomputing anything. `keep` also bounds the walk, so
    // min_p never widens a top-k set it did not cut inside.
    const bool truncate = truncate_p || truncate_m;
    int sorted = keep;
    float total = 0.0f;
    int retained = 0;
    if (truncate && !truncate_k) {
        sorted = std::min(kAdaptiveSort, keep);
        std::partial_sort(candidates, candidates + sorted, candidates + vocab, better);
    }
    bool cutoff = false;
    while (true) {
        while (retained < sorted) {
            const float value = weight(candidates[retained]);
            if (truncate_m && value < config_.min_p) {
                cutoff = true;
                break;
            }
            candidates[retained].weight = value;
            total += value;
            ++retained;
            if (truncate_p && total >= threshold) {
                cutoff = true;
                break;
            }
        }
        if (cutoff || sorted == keep) break;
        sorted = std::min(sorted * 2, keep);
        std::partial_sort(candidates, candidates + sorted, candidates + vocab, better);
    }

    return finish(retained, total);
}
}  // namespace instinct::runtime
