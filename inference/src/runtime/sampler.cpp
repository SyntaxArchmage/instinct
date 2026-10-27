#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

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
// Candidates sorted eagerly for top-p; doubled when the nucleus does not fit.
constexpr int kAdaptiveSort = 256;
}  // namespace

Sampler::Sampler(SamplerConfig config) : config_(config), rng_(config.seed) {
    require(std::isfinite(config_.temperature) && config_.temperature >= 0.0f,
            "sampler: temperature must be finite and >= 0");
    require(config_.top_k >= 0, "sampler: top_k must be >= 0");
    require(config_.top_p > 0.0f && config_.top_p <= 1.0f,
            "sampler: top_p must be in (0, 1]");
    require(config_.penalty_last_n >= 0, "sampler: penalty_last_n must be >= 0");
    require(std::isfinite(config_.penalty_repeat) && config_.penalty_repeat > 0.0f,
            "sampler: penalty_repeat must be finite and > 0");
    require(std::isfinite(config_.penalty_freq) && std::isfinite(config_.penalty_present),
            "sampler: penalty_freq and penalty_present must be finite");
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

    // Penalties modify a private copy so the caller's logits stay intact; the
    // buffer is reused across calls and only filled when penalties are on.
    if (penalized()) {
        adjusted_.assign(logits, logits + vocab);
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

    candidates_.resize(static_cast<std::size_t>(vocab));
    Candidate* candidates = candidates_.data();
    for (int i = 0; i < vocab; ++i) {
        candidates[i] = {logits[i], i};
    }

    const bool truncate_k = config_.top_k > 0 && config_.top_k < vocab;
    const bool truncate_p = config_.top_p < 1.0f;
    const auto better = [](const Candidate& a, const Candidate& b) {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.index < b.index;
    };
    const float inv_temperature = 1.0f / config_.temperature;
    const auto weight = [&](const Candidate& candidate) {
        return std::exp((candidate.logit - max_logit) * inv_temperature);
    };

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

    // Walk the sorted prefix until the nucleus ends. With top_p disabled the
    // whole range is retained. top_p over the whole vocab only sorts ahead as
    // far as needed: partial_sort's first k elements do not change when k grows,
    // so the walk can continue across doublings without recomputing anything.
    int sorted = keep;
    float total = 0.0f;
    int retained = 0;
    if (truncate_p && !truncate_k) {
        sorted = std::min(kAdaptiveSort, vocab);
        std::partial_sort(candidates, candidates + sorted, candidates + vocab, better);
    }
    while (true) {
        while (retained < sorted) {
            total += weight(candidates[retained]);
            ++retained;
            if (truncate_p && total >= threshold) break;
        }
        if (!truncate_p || total >= threshold || sorted == vocab) break;
        sorted = std::min(sorted * 2, vocab);
        std::partial_sort(candidates, candidates + sorted, candidates + vocab, better);
    }

    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const float target = uniform(rng_) * total;
    float cumulative = 0.0f;
    for (int i = 0; i < retained; ++i) {
        const float value = weight(candidates[i]);
        cumulative += value;
        if (target < cumulative) {
            return record({candidates[i].index, std::log(value / total)});
        }
    }
    for (int i = retained - 1; i >= 0; --i) {
        const float value = weight(candidates[i]);
        if (value > 0.0f) {
            return record({candidates[i].index, std::log(value / total)});
        }
    }
    throw std::logic_error("sampler: empty distribution");
}
}  // namespace instinct::runtime
