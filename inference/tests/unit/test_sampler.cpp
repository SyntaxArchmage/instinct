#include "runtime/sampler.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using instinct::runtime::Sampler;
using instinct::runtime::SamplerConfig;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

bool invalid_config(SamplerConfig config) {
    try {
        Sampler sampler(config);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

bool invalid_sample(Sampler& sampler, const float* logits, int vocab) {
    try {
        sampler.sample(logits, vocab);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int count_token(Sampler& sampler, const float* logits, int vocab, int token, int draws) {
    int count = 0;
    for (int i = 0; i < draws; ++i) count += (sampler.sample(logits, vocab).token == token);
    return count;
}

void test_greedy() {
    Sampler sampler({0.0f, 0, 1.0f, 1});
    const float logits[] = {0.1f, 2.0f, 1.0f, 2.0f};
    const auto result = sampler.sample(logits, 4);
    CHECK(result.token == 1);  // tie 1 vs 3 -> lower index
    CHECK(result.logprob == 0.0f);

    const float equal[] = {1.0f, 1.0f, 1.0f};
    CHECK(sampler.sample(equal, 3).token == 0);

    const float single[] = {3.0f};
    CHECK(sampler.sample(single, 1).token == 0);
}

void test_top_k() {
    const float logits[] = {0.1f, 0.2f, 5.0f};
    Sampler top_one({1.0f, 1, 1.0f, 7});
    CHECK(count_token(top_one, logits, 3, 2, 100) == 100);

    const float equal[] = {1.0f, 1.0f, 1.0f};
    Sampler top_one_equal({1.0f, 1, 1.0f, 5});
    CHECK(top_one_equal.sample(equal, 3).token == 0);

    const float three[] = {10.0f, 9.0f, 0.0f};
    Sampler top_two({1.0f, 2, 1.0f, 7});
    CHECK(count_token(top_two, three, 3, 2, 1000) == 0);

    Sampler no_truncation({1.0f, 10, 1.0f, 7});
    for (int i = 0; i < 100; ++i) {
        const int token = no_truncation.sample(three, 3).token;
        CHECK(token >= 0 && token < 3);
    }
}

void test_top_p() {
    const float logits[] = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};

    Sampler narrow({1.0f, 0, 0.45f, 11});
    CHECK(count_token(narrow, logits, 3, 0, 5000) == 5000);
    CHECK(narrow.sample(logits, 3).logprob == 0.0f);

    Sampler mid({1.0f, 0, 0.55f, 12});
    CHECK(count_token(mid, logits, 3, 2, 5000) == 0);

    Sampler wide({1.0f, 0, 0.81f, 13});
    CHECK(count_token(wide, logits, 3, 2, 5000) > 500);
}

void test_min_p() {
    // softmax([log(0.5), log(0.3), log(0.2)]) = [0.5, 0.3, 0.2], so the
    // weights relative to the maximum are [1, 0.6, 0.4].
    const float logits[] = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};
    const auto make = [](float min_p, float top_p = 1.0f, int top_k = 0) {
        return Sampler({1.0f, top_k, top_p, 31, 0, 1.0f, 0.0f, 0.0f, min_p});
    };

    // min_p=0.5 keeps the tokens at least half as likely as the best one.
    auto half = make(0.5f);
    CHECK(count_token(half, logits, 3, 2, 5000) == 0);
    for (int i = 0; i < 100; ++i) {
        const auto result = half.sample(logits, 3);
        const float expected = result.token == 0 ? std::log(0.625f) : std::log(0.375f);
        CHECK(std::fabs(result.logprob - expected) < 1e-6f);
    }

    // 0.65 drops the 0.6-weight runner-up, leaving a deterministic argmax.
    auto strict = make(0.65f);
    CHECK(count_token(strict, logits, 3, 0, 5000) == 5000);
    CHECK(strict.sample(logits, 3).logprob == 0.0f);

    // min_p=1 keeps every maximum-probability token (ties included).
    auto equal_max = make(1.0f);
    const float tied[] = {0.0f, 0.0f, -1.0f};
    for (int i = 0; i < 200; ++i) CHECK(equal_max.sample(tied, 3).token != 2);

    // min_p intersects with top_p and top_k rather than replacing them.
    auto with_p = make(0.7f, 0.55f);
    CHECK(count_token(with_p, logits, 3, 0, 5000) == 5000);
    auto with_k = make(0.7f, 1.0f, 2);
    CHECK(count_token(with_k, logits, 3, 0, 5000) == 5000);
    // top_p alone keeps 0.5 and 0.3; min_p=0.5 keeps both of those as well.
    auto p_wider = make(0.5f, 0.55f);
    CHECK(count_token(p_wider, logits, 3, 2, 5000) == 0);

    // A min-p cutoff that never triggers inside top_k must not widen the set.
    constexpr int kVvocab = 5000;
    std::vector<float> flat(kVvocab, 0.0f);
    auto k_flat = make(0.5f, 1.0f, 10);
    for (int i = 0; i < 200; ++i) {
        const auto result = k_flat.sample(flat.data(), kVvocab);
        CHECK(result.token < 10);
        CHECK(std::fabs(result.logprob + std::log(10.0f)) < 1e-6f);
    }

    // A deep min-p cutoff over 600 tokens keeps only the head; at min_p=0.5
    // the whole list qualifies, so the tail stays reachable.
    constexpr int kDeepVocab = 600;
    std::vector<float> descending(kDeepVocab);
    for (int i = 0; i < kDeepVocab; ++i) {
        descending[static_cast<std::size_t>(i)] = -0.001f * i;
    }
    auto shallow = make(0.7f);
    CHECK(count_token(shallow, descending.data(), kDeepVocab, kDeepVocab - 1, 5000) == 0);
    auto wide = make(0.5f);
    CHECK(count_token(wide, descending.data(), kDeepVocab, kDeepVocab - 1, 5000) > 0);

    // With top_p active the shared sorted walk applies min_p too; the doubled
    // prefix must still stop at the min_p cutoff instead of retaining the tail.
    auto shallow_p = make(0.7f, 0.999f);
    CHECK(count_token(shallow_p, descending.data(), kDeepVocab, kDeepVocab - 1, 5000) == 0);
}

void test_logit_bias() {
    // Bias changes the argmax even at temperature 0.
    SamplerConfig config{0.0f, 0, 1.0f, 3};
    config.logit_bias = {{1, 3.0f}};
    Sampler biased(config);
    const float logits[] = {3.0f, 1.0f};
    CHECK(biased.sample(logits, 2).token == 1);

    // A negative bias suppresses the leader.
    SamplerConfig suppress{0.0f, 0, 1.0f, 3};
    suppress.logit_bias = {{0, -5.0f}};
    Sampler suppressed(suppress);
    CHECK(suppressed.sample(logits, 2).token == 1);

    // Bias runs before penalties (llama.cpp chain order): 0 + 1 then /2 leaves
    // 0.5 < 0.75. Applying bias after the penalty would give 1.0 and flip the
    // argmax, so this distinguishes the order.
    SamplerConfig order{0.0f, 0, 1.0f, 3};
    order.logit_bias = {{0, 1.0f}};
    order.penalty_last_n = 1;
    order.penalty_repeat = 2.0f;
    Sampler ordered(order);
    ordered.accept(0);
    const float pair[] = {0.0f, 0.75f};
    CHECK(ordered.sample(pair, 2).token == 1);

    // Temperature sampling sees the biased distribution.
    SamplerConfig warm_config{1.0f, 0, 1.0f, 9};
    warm_config.logit_bias = {{1, std::log(3.0f)}};
    Sampler warm(warm_config);
    const float flat[] = {0.0f, 0.0f};
    const int count = count_token(warm, flat, 2, 1, 20000);
    CHECK(count > 14400 && count < 15600);  // p = 0.75

    // Duplicate entries add together.
    SamplerConfig doubled{0.0f, 0, 1.0f, 3};
    doubled.logit_bias = {{1, 2.0f}, {1, 2.5f}};
    Sampler summed(doubled);
    CHECK(summed.sample(logits, 2).token == 1);  // 1 + 4.5 > 3

    // A bias for a token outside this sample's vocab is ignored.
    SamplerConfig outside{0.0f, 0, 1.0f, 3};
    outside.logit_bias = {{7, 100.0f}};
    Sampler ignoring(outside);
    CHECK(ignoring.sample(logits, 2).token == 0);

    SamplerConfig bad{1.0f, 0, 1.0f, 0};
    bad.logit_bias = {{-1, 1.0f}};
    CHECK(invalid_config(bad));
    bad.logit_bias = {{0, std::numeric_limits<float>::quiet_NaN()}};
    CHECK(invalid_config(bad));
}

void test_typical() {
    // softmax([log(0.5), log(0.3), log(0.2)]) = [0.5, 0.3, 0.2]; entropy is
    // 1.0297, so the typicality order is token 1 (|1.204 - H| = 0.174),
    // token 0 (0.337), token 2 (0.580).
    const float logits[] = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};
    const auto make = [](float typical_p, float top_p = 1.0f, int top_k = 0,
                         float min_p = 0.0f) {
        SamplerConfig config{1.0f, top_k, top_p, 31};
        config.typical_p = typical_p;
        config.min_p = min_p;
        return Sampler(config);
    };

    // typical_p=0.5 keeps {1, 0} (mass 0.8), renormalized to [0.625, 0.375].
    auto half = make(0.5f);
    CHECK(count_token(half, logits, 3, 2, 5000) == 0);
    for (int i = 0; i < 100; ++i) {
        const auto result = half.sample(logits, 3);
        const float expected =
            result.token == 0 ? std::log(0.625f) : std::log(0.375f);
        CHECK(std::fabs(result.logprob - expected) < 1e-6f);
    }

    // A small typical_p keeps only the most typical token.
    auto narrow = make(0.2f);
    CHECK(count_token(narrow, logits, 3, 1, 5000) == 5000);
    CHECK(narrow.sample(logits, 3).logprob == 0.0f);

    // typical_p = 1 is the disabled path: all tokens stay reachable.
    auto off = make(1.0f);
    CHECK(count_token(off, logits, 3, 2, 5000) > 500);

    // top-p truncates first; typical then selects over the retained set.
    auto bounded = make(0.5f, 0.55f);
    CHECK(count_token(bounded, logits, 3, 0, 5000) == 5000);

    // min-p shares the prefix path; typical must still run after it (the
    // min-p-only fast path stores weights and then applies typical).
    auto min_sampler = make(0.5f, 1.0f, 0, 0.5f);
    CHECK(count_token(min_sampler, logits, 3, 0, 5000) == 5000);

    // A single retained token has zero entropy and a zero score.
    auto single = make(0.5f, 1.0f, 1);
    const auto single_result = single.sample(logits, 3);
    CHECK(single_result.token == 0);
    CHECK(single_result.logprob == 0.0f);

    SamplerConfig bad{1.0f, 0, 1.0f, 0};
    bad.typical_p = -0.1f;
    CHECK(invalid_config(bad));
    bad.typical_p = 1.1f;
    CHECK(invalid_config(bad));
    bad.typical_p = std::numeric_limits<float>::quiet_NaN();
    CHECK(invalid_config(bad));
}
void test_logprob() {
    Sampler uniform({1.0f, 0, 1.0f, 17});
    const float flat[] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 10; ++i) {
        const auto result = uniform.sample(flat, 4);
        CHECK(std::fabs(result.logprob + std::log(4.0f)) < 1e-6f);
    }

    // softmax([0, log(3)]) = [0.25, 0.75]
    Sampler two({1.0f, 0, 1.0f, 17});
    const float pair[] = {0.0f, std::log(3.0f)};
    for (int i = 0; i < 100; ++i) {
        const auto result = two.sample(pair, 2);
        const float expected = result.token == 1 ? std::log(0.75f) : std::log(0.25f);
        CHECK(std::fabs(result.logprob - expected) < 1e-6f);
    }

    // top_p=0.55 renormalizes [0.5, 0.3] to [0.625, 0.375].
    const float tri[] = {std::log(0.5f), std::log(0.3f), std::log(0.2f)};
    Sampler mid({1.0f, 0, 0.55f, 17});
    for (int i = 0; i < 100; ++i) {
        const auto result = mid.sample(tri, 3);
        const float expected = result.token == 0 ? std::log(0.625f) : std::log(0.375f);
        CHECK(std::fabs(result.logprob - expected) < 1e-6f);
    }

    // top_p=0.5 over two equal weights: cumulative 1.0 >= threshold 1.0 keeps
    // only the lower-index token.
    Sampler boundary({1.0f, 0, 0.5f, 17});
    const float equal_pair[] = {0.0f, 0.0f};
    for (int i = 0; i < 100; ++i) {
        const auto result = boundary.sample(equal_pair, 2);
        CHECK(result.token == 0);
        CHECK(result.logprob == 0.0f);
    }
}

void test_temperature_and_seed() {
    auto count_second = [](float temperature, std::uint64_t seed) {
        Sampler sampler({temperature, 0, 1.0f, seed});
        const float logits[] = {0.0f, std::log(3.0f)};
        return count_token(sampler, logits, 2, 1, 20000);
    };
    const int hot = count_second(1.0f, 42);
    CHECK(hot > 14400 && hot < 15600);  // p = 0.75

    const int cold = count_second(0.5f, 42);
    CHECK(cold > 17400 && cold < 18600);  // p = 0.9

    Sampler a({1.0f, 0, 1.0f, 123});
    Sampler b({1.0f, 0, 1.0f, 123});
    const float flat[] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 64; ++i) CHECK(a.sample(flat, 4).token == b.sample(flat, 4).token);

    Sampler c({1.0f, 0, 1.0f, 124});
    bool differs = false;
    for (int i = 0; i < 64; ++i) {
        differs = differs || (a.sample(flat, 4).token != c.sample(flat, 4).token);
    }
    CHECK(differs);
}

void test_adaptive_nucleus() {
    // A flat distribution needs a nucleus far larger than the eagerly sorted
    // prefix, so the doubling path must produce the same set as a full sort.
    constexpr int kVvocab = 5000;
    std::vector<float> flat(kVvocab, 0.0f);
    Sampler sampler({1.0f, 0, 0.9f, 21});
    std::vector<int> counts(kVvocab, 0);
    constexpr int kDraws = 200000;
    for (int i = 0; i < kDraws; ++i) ++counts[sampler.sample(flat.data(), kVvocab).token];
    // Equal weights with top_p=0.9 keep the first 4500 (cumulative reaches the
    // threshold there). Tokens past the nucleus must never be drawn; tokens
    // inside it must all be reachable.
    for (int i = 4500; i < kVvocab; ++i) CHECK(counts[static_cast<std::size_t>(i)] == 0);
    for (int i = 0; i < 4500; ++i) CHECK(counts[static_cast<std::size_t>(i)] > 0);

    // logprob must be renormalized over the nucleus, not the full vocab.
    Sampler single({1.0f, 0, 0.9f, 5});
    const auto result = single.sample(flat.data(), kVvocab);
    CHECK(std::fabs(result.logprob + std::log(4500.0f)) < 1e-4f);

    // A gently descending distribution with top_p close to 1 needs most of the
    // vocab (the reference nucleus here is 4863 of 5000), so the doubling must
    // reach deep into the candidate list and still terminate. The tail beyond
    // the eager 256 is reachable, which a non-adaptive prefix sort would break.
    std::vector<float> descending(kVvocab);
    for (int i = 0; i < kVvocab; ++i) descending[static_cast<std::size_t>(i)] = -0.001f * i;
    Sampler nearly_all({1.0f, 0, 0.999f, 3});
    std::vector<int> wide_counts(kVvocab, 0);
    for (int i = 0; i < 20000; ++i) {
        ++wide_counts[nearly_all.sample(descending.data(), kVvocab).token];
    }
    int reachable = 0;
    for (const int count : wide_counts) reachable += count > 0 ? 1 : 0;
    CHECK(reachable > 3000);

    // top_k bounds the nucleus before top_p is applied.
    Sampler bounded({1.0f, 8, 0.9f, 4});
    for (int i = 0; i < 200; ++i) CHECK(bounded.sample(descending.data(), kVvocab).token < 8);
}

void test_penalties() {
    // Repetition over a 2-token window: after accepting token 1 twice, its
    // positive logit is divided by penalty_repeat and lowered by the frequency
    // term, which flips the argmax to token 0.
    const float logits[] = {1.0f, 2.0f};
    SamplerConfig config{0.0f, 0, 1.0f, 0};
    config.penalty_last_n = 2;
    config.penalty_repeat = 3.0f;
    config.penalty_freq = 0.5f;

    Sampler plain({0.0f, 0, 1.0f, 0});
    CHECK(plain.sample(logits, 2).token == 1);

    Sampler penalized(config);
    penalized.accept(1);
    penalized.accept(1);
    CHECK(penalized.sample(logits, 2).token == 0);

    // Non-positive logits are multiplied instead of divided (llama.cpp's rule),
    // so a penalty never makes a negative token more likely.
    const float negative[] = {-2.0f, -1.0f};
    SamplerConfig scaled{0.0f, 0, 1.0f, 0};
    scaled.penalty_last_n = 1;
    scaled.penalty_repeat = 2.0f;
    Sampler scaled_sampler(scaled);
    scaled_sampler.accept(0);
    // Multiply -> -4 (token 1 wins). Dividing would give -1, tying with token 1
    // and letting the lower index win, so this distinguishes the two rules.
    CHECK(scaled_sampler.sample(negative, 2).token == 1);

    // Tokens outside the window are not penalized: the ring drops the oldest.
    SamplerConfig ring{0.0f, 0, 1.0f, 0};
    ring.penalty_last_n = 1;
    ring.penalty_repeat = 10.0f;
    Sampler ring_sampler(ring);
    ring_sampler.accept(1);
    ring_sampler.accept(0);
    CHECK(ring_sampler.sample(logits, 2).token == 1);

    // Presence is a one-off penalty regardless of how often the token repeats.
    SamplerConfig presence{0.0f, 0, 1.0f, 0};
    presence.penalty_last_n = 4;
    presence.penalty_present = 2.0f;
    Sampler presence_sampler(presence);
    presence_sampler.accept(1);
    presence_sampler.accept(1);
    const float near[] = {0.5f, 1.0f};  // 1.0 - 2.0 < 0.5
    CHECK(presence_sampler.sample(near, 2).token == 0);

    // sample() records its own pick, so a greedy loop stops repeating itself
    // when the penalty outweighs the logit gap.
    SamplerConfig loop{0.0f, 0, 1.0f, 0};
    loop.penalty_last_n = 1;
    loop.penalty_repeat = 4.0f;
    Sampler looping(loop);
    const float a[] = {3.0f, 1.0f};
    CHECK(looping.sample(a, 2).token == 0);
    CHECK(looping.sample(a, 2).token == 1);  // 3/4 < 1
    CHECK(looping.sample(a, 2).token == 0);  // 1/4 after token 1 is penalized

    // The caller's buffer is never modified.
    float copy[] = {1.0f, 2.0f};
    SamplerConfig mutate{0.0f, 0, 1.0f, 0};
    mutate.penalty_last_n = 2;
    mutate.penalty_repeat = 2.0f;
    Sampler mutating(mutate);
    mutating.accept(1);
    (void)mutating.sample(copy, 2);
    CHECK(copy[0] == 1.0f && copy[1] == 2.0f);

    // accept_prompt only feeds the last window of a long prompt; the final
    // window (and therefore sampling) must match accepting every token.
    SamplerConfig window_config{0.0f, 0, 1.0f, 0};
    window_config.penalty_last_n = 2;
    window_config.penalty_repeat = 4.0f;
    Sampler all(window_config);
    Sampler trimmed(window_config);
    const std::int32_t prompt[] = {1, 0, 1, 1, 0};
    for (const std::int32_t token : prompt) all.accept(token);
    trimmed.accept_prompt(prompt, 5);
    CHECK(all.sample(logits, 2).token == trimmed.sample(logits, 2).token);

    // A penalty_last_n larger than the number of accepted tokens is fine.
    SamplerConfig wide{0.0f, 0, 1.0f, 0};
    wide.penalty_last_n = 64;
    wide.penalty_repeat = 2.0f;
    Sampler wide_sampler(wide);
    wide_sampler.accept(1);
    // 2/2 ties with 1.0; ties go to the lower index.
    CHECK(wide_sampler.sample(logits, 2).token == 0);
}

void test_invalid() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(invalid_config({-1.0f, 0, 1.0f, 0}));
    CHECK(invalid_config({nan, 0, 1.0f, 0}));
    CHECK(invalid_config({inf, 0, 1.0f, 0}));
    CHECK(invalid_config({1.0f, -1, 1.0f, 0}));
    CHECK(invalid_config({1.0f, 0, 0.0f, 0}));
    CHECK(invalid_config({1.0f, 0, nan, 0}));
    CHECK(invalid_config({1.0f, 0, 1.1f, 0}));
    SamplerConfig bad_penalty{1.0f, 0, 1.0f, 0};
    bad_penalty.penalty_last_n = -1;
    CHECK(invalid_config(bad_penalty));
    bad_penalty.penalty_last_n = 0;
    bad_penalty.penalty_repeat = 0.0f;
    CHECK(invalid_config(bad_penalty));
    bad_penalty.penalty_repeat = 1.0f;
    bad_penalty.penalty_freq = nan;
    CHECK(invalid_config(bad_penalty));
    SamplerConfig bad_min_p{1.0f, 0, 1.0f, 0};
    bad_min_p.min_p = -0.1f;
    CHECK(invalid_config(bad_min_p));
    bad_min_p.min_p = 1.1f;
    CHECK(invalid_config(bad_min_p));
    bad_min_p.min_p = nan;
    CHECK(invalid_config(bad_min_p));

    Sampler sampler({1.0f, 0, 1.0f, 0});
    const float logits[] = {0.0f, 1.0f};
    CHECK(invalid_sample(sampler, nullptr, 2));
    CHECK(invalid_sample(sampler, logits, 0));
    const float nan_logits[] = {0.0f, nan};
    CHECK(invalid_sample(sampler, nan_logits, 2));
    const float inf_logits[] = {0.0f, inf};
    CHECK(invalid_sample(sampler, inf_logits, 2));
}

void test_large_vocab() {
    std::vector<float> logits(248320, 0.0f);
    logits[12345] = 10.0f;
    Sampler sampler({1.0f, 5, 0.9f, 99});
    CHECK(count_token(sampler, logits.data(), static_cast<int>(logits.size()), 12345, 10) ==
          10);
}
// Greedy scan cost over the 27B vocab: a batched decode step samples one row
// per session on the host, and that scan sits in the per-step host gap.
void time_greedy_scan() {
    constexpr int vocab = 248320;
    std::vector<float> logits(vocab);
    for (int i = 0; i < vocab; ++i) {
        logits[static_cast<std::size_t>(i)] =
            static_cast<float>((i * 37) % 1009) / 1009.0f;
    }
    Sampler sampler({0.0f, 0, 1.0f, 0});
    const auto start = std::chrono::steady_clock::now();
    constexpr int kReps = 10;
    for (int rep = 0; rep < kReps; ++rep) {
        (void)sampler.sample(logits.data(), vocab);
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start);
    std::cout << "greedy scan " << vocab << ": "
              << elapsed.count() / 1000.0 / kReps << " us/call\n";
}
}  // namespace

int main() {
    try {
        test_greedy();
        test_top_k();
        test_top_p();
        test_min_p();
        test_logit_bias();
        test_typical();
        test_logprob();
        test_temperature_and_seed();
        test_adaptive_nucleus();
        test_penalties();
        test_invalid();
        test_large_vocab();
        time_greedy_scan();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "sampler tests passed\n";
}
