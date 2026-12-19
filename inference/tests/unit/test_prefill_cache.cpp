#include "frontend/prefill_cache.h"

#include <iostream>
#include <string>
#include <vector>

using instinct::frontend::PrefillCache;
using instinct::frontend::Session;

namespace {

int failures = 0;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::cerr << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
            ++failures;                                                  \
        }                                                                \
    } while (0)

// A deterministic stand-in for a model: its state is the tokens it was fed, so a
// state that survives a park-and-rebuild can be compared with the original.
struct FakeState {
    std::vector<std::int32_t> fed;
};
struct FakeImage {
    std::vector<std::int32_t> fed;
};
struct FakeConfig {
    std::uint32_t vocab_size = 16;
};

class FakeModel {
public:
    using HostImage = FakeImage;
    const FakeConfig& config() const { return config_; }
    FakeState new_state() const { return {}; }
    bool forward(const std::int32_t* tokens, int seq, FakeState* state, float* logits,
                 std::string*) const {
        state->fed.insert(state->fed.end(), tokens, tokens + seq);
        if (logits != nullptr) logits[0] = static_cast<float>(state->fed.size());
        return true;
    }
    bool decode(std::int32_t token, FakeState* state, float* logits, std::string*) const {
        state->fed.push_back(token);
        if (logits != nullptr) logits[0] = static_cast<float>(state->fed.size());
        return true;
    }
    bool clone_state(const FakeState& source, FakeState* destination) const {
        last_cloned = source.fed;
        destination->fed = source.fed;
        return true;
    }
    bool offload_state(const FakeState& state, FakeImage* image) const {
        if (fail_offload) return false;
        ++offloads;
        image->fed = state.fed;
        return true;
    }
    bool reload_state(const FakeImage& image, FakeState* state) const {
        ++reloads;
        state->fed = image.fed;
        return true;
    }

    mutable int offloads = 0;
    mutable int reloads = 0;
    mutable bool fail_offload = false;
    mutable std::vector<std::int32_t> last_cloned;

private:
    FakeConfig config_;
};

using Cache = PrefillCache<FakeModel>;

std::vector<std::int32_t> seq(std::int32_t start, int count) {
    std::vector<std::int32_t> tokens;
    for (int i = 0; i < count; ++i) tokens.push_back(start + i);
    return tokens;
}

Session<FakeModel> prefilled(const FakeModel& model, const std::vector<std::int32_t>& tokens) {
    Session<FakeModel> session(model, 1, -1, {});
    session.prefill(tokens.data(), static_cast<int>(tokens.size()), true);
    return session;
}

const Session<FakeModel>* store(Cache* cache, const FakeModel& model,
                                const std::vector<std::int32_t>& tokens, bool exact_ok = true) {
    return cache->store(prefilled(model, tokens), tokens.data(),
                        static_cast<int>(tokens.size()), exact_ok);
}

// The tokens the found session's state holds.
std::vector<std::int32_t> state_of(const FakeModel& model, const Session<FakeModel>* session) {
    FakeState sink;
    std::vector<float> logits;
    CHECK(session != nullptr && session->clone_prefilled(&sink, &logits));
    (void)model;
    return sink.fed;
}

void check_longest_prefix_and_exact_only() {
    FakeModel model;
    Cache cache(1000, 8);
    const auto a = seq(1, 8);
    auto b = a;
    for (auto t : seq(50, 4)) b.push_back(t);
    store(&cache, model, a);
    store(&cache, model, b);

    auto longer = b;
    longer.push_back(99);
    CHECK(state_of(model, cache.find(longer.data(), static_cast<int>(longer.size()), true)) == b);
    // A request that diverges inside b falls back to a.
    auto diverge = a;
    diverge.push_back(77);
    CHECK(state_of(model, cache.find(diverge.data(), static_cast<int>(diverge.size()), true)) == a);
    // Exact-only: a longer request matches nothing, the exact prompt matches.
    CHECK(cache.find(longer.data(), static_cast<int>(longer.size()), false) == nullptr);
    CHECK(cache.find(b.data(), static_cast<int>(b.size()), false) != nullptr);
}

void check_eviction_without_host_tier() {
    FakeModel model;
    Cache cache(20, 8);
    const auto p1 = seq(100, 8), p2 = seq(200, 8), p3 = seq(300, 8);
    store(&cache, model, p1);
    store(&cache, model, p2);
    store(&cache, model, p3);  // 24 tokens would exceed the 20-token budget
    CHECK(cache.evictions() == 1);
    CHECK(cache.entries() == 2 && cache.tokens() == 16);
    CHECK(cache.find(p1.data(), 8, true) == nullptr);
    CHECK(cache.find(p3.data(), 8, true) != nullptr);
    CHECK(model.offloads == 0);
}

void check_demote_then_promote_keeps_state() {
    FakeModel model;
    Cache cache(10, 8);
    cache.set_host_budget(100);
    const auto p1 = seq(100, 8), p2 = seq(200, 8);
    store(&cache, model, p1);
    store(&cache, model, p2);  // p1 no longer fits on the device: parked, not evicted
    CHECK(cache.evictions() == 0 && cache.demotions() == 1);
    CHECK(cache.entries() == 1 && cache.host_entries() == 1);
    CHECK(cache.tokens() == 8 && cache.host_tokens() == 8);
    CHECK(model.offloads == 1);

    // A hit on the parked entry rebuilds it, and parks the other to make room.
    const auto* hit = cache.find(p1.data(), 8, true);
    CHECK(hit != nullptr && state_of(model, hit) == p1);
    CHECK(model.reloads == 1 && cache.promotions() == 1);
    CHECK(cache.entries() == 1 && cache.host_entries() == 1);
    CHECK(state_of(model, cache.find(p2.data(), 8, true)) == p2);
}

void check_failed_offload_does_not_empty_the_host_tier() {
    FakeModel model;
    Cache cache(10, 8);
    cache.set_host_budget(8);
    const auto p1 = seq(100, 8), p2 = seq(200, 8), p3 = seq(300, 8);
    store(&cache, model, p1);
    store(&cache, model, p2);  // parks p1; the host tier is now full
    CHECK(cache.host_entries() == 1);
    model.fail_offload = true;
    store(&cache, model, p3);  // p2 cannot be parked, so it is evicted
    // The parked p1 must survive: nothing arrived to take its place.
    CHECK(cache.host_entries() == 1);
    CHECK(cache.evictions() == 1);
    model.fail_offload = false;
    CHECK(state_of(model, cache.find(p1.data(), 8, true)) == p1);
}

void check_host_budget_drops_the_oldest_parked_entry() {
    FakeModel model;
    Cache cache(10, 8);
    cache.set_host_budget(8);
    const auto p1 = seq(100, 8), p2 = seq(200, 8), p3 = seq(300, 8);
    store(&cache, model, p1);
    store(&cache, model, p2);  // parks p1
    store(&cache, model, p3);  // parks p2, which needs room: p1 is dropped
    CHECK(cache.host_entries() == 1 && cache.evictions() == 1);
    CHECK(cache.find(p1.data(), 8, true) == nullptr);
    CHECK(cache.find(p2.data(), 8, true) != nullptr);
}

void check_exact_ok_false_only_serves_longer_requests() {
    FakeModel model;
    Cache cache(1000, 8);
    const auto shorter = seq(1, 4);
    auto stale = seq(1, 8);  // extends `shorter`
    store(&cache, model, shorter);
    store(&cache, model, stale, false);

    // An exact repeat of the stale-logits entry falls back to the shorter one.
    CHECK(state_of(model, cache.find(stale.data(), 8, true)) == shorter);
    // A strictly longer request still uses it.
    auto longer = stale;
    longer.push_back(42);
    CHECK(state_of(model, cache.find(longer.data(), 9, true)) == stale);
    // Exact-only lookups never take the fallback.
    CHECK(cache.find(stale.data(), 8, false) == nullptr);
}

void check_duplicate_store_keeps_one_entry() {
    FakeModel model;
    Cache cache(1000, 8);
    const auto p = seq(7, 8);
    store(&cache, model, p);
    store(&cache, model, p);
    CHECK(cache.entries() == 1 && cache.tokens() == 8);
}

void check_shared_prefix_len() {
    FakeModel model;
    Cache cache(1000, 8);
    store(&cache, model, seq(1, 6));
    const std::vector<std::int32_t> query{1, 2, 3, 99, 99};
    CHECK(cache.shared_prefix_len(query.data(), 5) == 3);
    const std::vector<std::int32_t> none{77, 78};
    CHECK(cache.shared_prefix_len(none.data(), 2) == 0);
}

}  // namespace

int main() {
    check_longest_prefix_and_exact_only();
    check_eviction_without_host_tier();
    check_demote_then_promote_keeps_state();
    check_failed_offload_does_not_empty_the_host_tier();
    check_host_budget_drops_the_oldest_parked_entry();
    check_exact_ok_false_only_serves_longer_requests();
    check_duplicate_store_keeps_one_entry();
    check_shared_prefix_len();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "prefill_cache: ok\n";
    return 0;
}
