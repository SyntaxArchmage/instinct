#include "frontend/prefill_cache.h"

#include <chrono>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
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
    bool offload_state_async(const FakeState& state, FakeImage* image) const {
        ++async_offloads;
        return offload_state(state, image);
    }
    static bool sync_host_images() { return true; }
    bool offload_state(const FakeState& state, FakeImage* image) const {
        if (fail_offload) return false;
        ++offloads;
        image->fed = state.fed;
        return true;
    }
    bool reload_state(const FakeImage& image, FakeState* state) const {
        ++reloads;
        if (on_reload) on_reload();
        if (fail_reload) return false;
        state->fed = image.fed;
        return true;
    }

    static bool write_host_image(std::ostream& out, const FakeImage& image) {
        const std::uint32_t count = static_cast<std::uint32_t>(image.fed.size());
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        out.write(reinterpret_cast<const char*>(image.fed.data()),
                  static_cast<std::streamsize>(count * sizeof(std::int32_t)));
        return static_cast<bool>(out);
    }
    static bool read_host_image(std::istream& in, FakeImage* image) {
        std::uint32_t count = 0;
        in.read(reinterpret_cast<char*>(&count), sizeof(count));
        if (!in || count > (1u << 20)) return false;
        image->fed.resize(count);
        in.read(reinterpret_cast<char*>(image->fed.data()),
                static_cast<std::streamsize>(count * sizeof(std::int32_t)));
        return static_cast<bool>(in);
    }

    mutable int offloads = 0;
    mutable int async_offloads = 0;
    mutable int reloads = 0;
    mutable bool fail_offload = false;
    bool fail_reload = false;
    std::function<void()> on_reload;  // runs while the cache is reloading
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
                                const std::vector<std::int32_t>& tokens, bool exact_ok = true,
                                int pin_s = 0) {
    return cache->store(prefilled(model, tokens), tokens.data(),
                        static_cast<int>(tokens.size()), exact_ok, pin_s);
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

void check_demote_then_promote_keeps_state(bool async) {
    FakeModel model;
    Cache cache(10, 8);
    cache.set_host_budget(100);
    cache.set_async_offload(async);
    const auto p1 = seq(100, 8), p2 = seq(200, 8);
    store(&cache, model, p1);
    store(&cache, model, p2);  // p1 no longer fits on the device: parked, not evicted
    CHECK(cache.evictions() == 0 && cache.demotions() == 1);
    CHECK(cache.entries() == 1 && cache.host_entries() == 1);
    CHECK(cache.tokens() == 8 && cache.host_tokens() == 8);
    CHECK(model.offloads == 1 && model.async_offloads == (async ? 1 : 0));
    const auto* hit = cache.find(p1.data(), 8, true);
    CHECK(hit != nullptr && state_of(model, hit) == p1);
    CHECK(model.reloads == 1 && cache.promotions() == 1);
    CHECK(cache.entries() == 1 && cache.host_entries() == 1);
    CHECK(state_of(model, cache.find(p2.data(), 8, true)) == p2);
}

void check_idle_prefetch_uses_spare_capacity() {
    FakeModel model;
    Cache cache(10, 3);
    cache.set_host_budget(100);
    cache.set_async_offload(true);
    const auto older = seq(100, 3), newer = seq(200, 3), large = seq(300, 10);
    store(&cache, model, older);
    store(&cache, model, newer);
    store(&cache, model, large);
    CHECK(!cache.prefetch_one() && model.reloads == 0);
    store(&cache, model, seq(400, 4));
    CHECK(cache.prefetch_one());
    CHECK(cache.entries() == 2 && cache.tokens() == 7 && cache.host_tokens() == 13);
    CHECK(cache.prefetches() == 1 && cache.prefetch_hits() == 0);
    CHECK(cache.demotions() == 3 && cache.evictions() == 0);
    CHECK(state_of(model, cache.find(newer.data(), 3, true)) == newer);
    CHECK(cache.find(newer.data(), 3, true) != nullptr);
    CHECK(model.reloads == 1 && cache.prefetch_hits() == 1);
    CHECK(cache.prefetch_one());
    store(&cache, model, seq(500, 3));
    CHECK(cache.demotions() == 4 && cache.evictions() == 0);
    CHECK(state_of(model, cache.find(older.data(), 3, true)) == older);
    CHECK(model.reloads == 3 && cache.prefetch_hits() == 1);
}

void check_idle_prefetch_limits_and_failure() {
    FakeModel model;
    Cache capped(10, 1);
    capped.set_host_budget(100);
    store(&capped, model, seq(100, 2));
    store(&capped, model, seq(200, 2));
    CHECK(!capped.prefetch_one() && model.reloads == 0);

    Cache cache(10, 3);
    cache.set_host_budget(100);
    const auto small = seq(100, 3);
    store(&cache, model, small);
    store(&cache, model, seq(200, 9));
    CHECK(!cache.prefetch_one() && model.reloads == 0);
    store(&cache, model, seq(300, 4));
    model.fail_reload = true;
    CHECK(!cache.prefetch_one() && model.reloads == 1);
    CHECK(cache.host_tokens() == 12 && cache.tokens() == 4 && cache.evictions() == 0);
    CHECK(cache.promotions() == 0 && cache.prefetches() == 0);
    model.fail_reload = false;
    CHECK(state_of(model, cache.find(small.data(), 3, true)) == small);
    CHECK(cache.promotions() == 1 && cache.prefetch_hits() == 0);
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

void check_over_budget_test_replaces_the_token_count() {
    FakeModel model;
    Cache cache(10, 8);
    cache.set_host_budget(1000);
    cache.set_host_over_budget([&cache] { return cache.host_entries() > 1; });
    const auto p1 = seq(100, 8), p2 = seq(200, 8), p3 = seq(300, 8), p4 = seq(400, 8);
    for (const auto& prompt : {p1, p2, p3, p4}) store(&cache, model, prompt);
    CHECK(cache.host_entries() == 2 && cache.evictions() == 1);
    CHECK(cache.find(p1.data(), 8, true) == nullptr);
}

void check_reload_survives_an_eviction_it_causes() {
    FakeModel model;
    Cache cache(20, 8);
    cache.set_host_budget(8);  // room for one parked entry
    const auto p1 = seq(100, 8), p2 = seq(200, 8), p3 = seq(300, 8);
    for (const auto& prompt : {p1, p2, p3}) store(&cache, model, prompt);
    CHECK(cache.host_entries() == 1);
    // A model short of device blocks asks for a victim mid-reload; parking it
    // must not push the entry being reloaded out of the host tier.
    model.on_reload = [&cache] { (void)cache.evict_one(); };
    const auto* hit = cache.find(p1.data(), 8, true);
    CHECK(hit != nullptr && state_of(model, hit) == p1);
}

void check_evict_one_spares_only_the_held_source() {
    FakeModel model;
    Cache cache(1000, 8);
    const auto old = seq(100, 8), fresh = seq(200, 8);
    store(&cache, model, old);
    store(&cache, model, fresh);
    CHECK(cache.find(old.data(), 8, true) != nullptr);  // held: a caller clones it
    CHECK(cache.evict_one() && !cache.evict_one());     // only `fresh` may go
    CHECK(cache.entries() == 1);
    cache.release_held();
    CHECK(cache.evict_one() && cache.entries() == 0);  // the newest one too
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

const char* const kSavedPath = "/tmp/prefill-cache-test.bin";

// Saves a cache holding one parked, one resident, and one stale-logits entry.
void save_sample(const FakeModel& model) {
    Cache cache(10, 8);
    cache.set_host_budget(100);
    store(&cache, model, seq(100, 8));                  // ends up parked
    store(&cache, model, seq(200, 8));                  // resident
    store(&cache, model, seq(300, 8), /*exact_ok=*/false);
    std::string error;
    CHECK(cache.save(kSavedPath, "model-a", &error));
}

void check_save_and_load_round_trip(bool prefetch) {
    FakeModel model;
    save_sample(model);

    FakeModel fresh;
    Cache cache(100, 8);
    cache.set_host_budget(100);
    std::string error;
    CHECK(cache.load(fresh, kSavedPath, "model-a", &error));
    CHECK(cache.host_entries() == 3 && cache.entries() == 0 && cache.host_tokens() == 24);
    if (prefetch) CHECK(cache.prefetch_one());

    const auto p1 = seq(100, 8), p2 = seq(200, 8), p3 = seq(300, 8);
    const auto* hit = cache.find(p1.data(), 8, true);
    CHECK(hit != nullptr && state_of(fresh, hit) == p1);
    CHECK(hit->logits()[0] == 8.0f);  // the saved logits came back
    CHECK(state_of(fresh, cache.find(p2.data(), 8, true)) == p2);
    // The stale-logits flag survives: an exact repeat does not use p3.
    CHECK(cache.find(p3.data(), 8, true) == nullptr);
    CHECK(cache.prefetch_hits() == 0);
    auto longer = p3;
    longer.push_back(9);
    CHECK(state_of(fresh, cache.find(longer.data(), 9, true)) == p3);
    CHECK(cache.prefetch_hits() == (prefetch ? 1u : 0u));
}

void check_load_rejects_another_model() {
    FakeModel model;
    save_sample(model);
    Cache cache(100, 8);
    cache.set_host_budget(100);
    std::string error;
    CHECK(!cache.load(model, kSavedPath, "model-b", &error));
    CHECK(cache.host_entries() == 0 && cache.entries() == 0);
}

void check_load_rejects_a_truncated_file() {
    FakeModel model;
    save_sample(model);
    std::ifstream in(kSavedPath, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    std::ofstream(kSavedPath, std::ios::binary | std::ios::trunc)
        .write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 20));
    Cache cache(100, 8);
    cache.set_host_budget(100);
    std::string error;
    CHECK(!cache.load(model, kSavedPath, "model-a", &error));
    CHECK(cache.host_entries() == 0);  // nothing partial was restored
    std::ofstream(kSavedPath, std::ios::binary | std::ios::trunc) << "not a cache";
    CHECK(!cache.load(model, kSavedPath, "model-a", &error));
}

void check_load_keeps_the_most_recent_within_the_host_budget() {
    FakeModel model;
    save_sample(model);  // saved in LRU order: 100.., 200.., 300..
    Cache cache(100, 8);
    cache.set_host_budget(16);
    std::string error;
    CHECK(cache.load(model, kSavedPath, "model-a", &error));
    CHECK(cache.host_entries() == 2 && cache.host_tokens() == 16);
    const auto oldest = seq(100, 8);
    CHECK(cache.find(oldest.data(), 8, true) == nullptr);  // the least recent was left out
}

void check_a_missing_file_is_an_error() {
    FakeModel model;
    Cache cache(100, 8);
    cache.set_host_budget(100);
    std::string error;
    CHECK(!cache.load(model, "/tmp/prefill-cache-does-not-exist.bin", "x", &error));
}

void check_prefix_match_len_ranks_without_side_effects() {
    FakeModel model;
    Cache cache(12, 8);
    cache.set_host_budget(100);
    const auto a = seq(1, 8);
    auto b = seq(1, 8);
    for (auto t : seq(50, 4)) b.push_back(t);
    store(&cache, model, a);          // parked once b arrives
    store(&cache, model, b);
    auto query = b;
    query.push_back(99);
    CHECK(cache.prefix_match_len(query.data(), static_cast<int>(query.size())) == 12);
    CHECK(cache.prefix_match_len(a.data(), 8) == 8);
    const std::vector<std::int32_t> none{70, 71, 72};
    CHECK(cache.prefix_match_len(none.data(), 3) == 0);
    // Asking rebuilt nothing and did not change which entries are on the device.
    CHECK(model.reloads == 0 && cache.promotions() == 0);
}

// Entries pinned for N seconds are passed over while anything unpinned can be
// taken; the clock is injected so expiry is exact.
struct Clock {
    std::chrono::steady_clock::time_point now = std::chrono::steady_clock::time_point{} +
                                                std::chrono::hours(1);
    void advance(int seconds) { now += std::chrono::seconds(seconds); }
};

void check_a_pinned_entry_survives_eviction_until_it_expires() {
    FakeModel model;
    Clock clock;
    Cache cache(16, 8);  // two 8-token entries fit, a third needs one out
    cache.set_clock([&] { return clock.now; });
    const auto old_pinned = seq(100, 8), mid = seq(200, 8), fresh = seq(300, 8);
    store(&cache, model, old_pinned, true, /*pin_s=*/60);  // the oldest, but pinned
    store(&cache, model, mid);
    store(&cache, model, fresh);  // must evict: mid (unpinned), not the older pinned one
    CHECK(cache.find(old_pinned.data(), 8, true) != nullptr);
    CHECK(cache.find(mid.data(), 8, true) == nullptr);
    CHECK(cache.pins_overridden() == 0);

    clock.advance(61);  // the pin expired: the oldest entry is fair game again
    const auto newest = seq(400, 8);
    store(&cache, model, newest);
    // `find` above made old_pinned the most recent, so `fresh` is the victim.
    CHECK(cache.find(fresh.data(), 8, true) == nullptr);
    CHECK(cache.find(old_pinned.data(), 8, true) != nullptr);
}

void check_pins_give_way_when_nothing_else_can_be_taken() {
    FakeModel model;
    Clock clock;
    Cache cache(16, 8);
    cache.set_clock([&] { return clock.now; });
    const auto a = seq(100, 8), b = seq(200, 8), c = seq(300, 8);
    store(&cache, model, a, true, 600);
    store(&cache, model, b, true, 600);
    store(&cache, model, c);  // everything else is pinned, so the oldest pin yields
    CHECK(cache.pins_overridden() == 1);
    CHECK(cache.find(a.data(), 8, true) == nullptr);
    CHECK(cache.find(c.data(), 8, true) != nullptr);
}

void check_pin_prefix_protects_the_entry_a_request_reused() {
    FakeModel model;
    Clock clock;
    Cache cache(16, 8);
    cache.set_clock([&] { return clock.now; });
    const auto a = seq(100, 8), b = seq(200, 8), c = seq(300, 8);
    store(&cache, model, a);
    store(&cache, model, b);
    auto extended = a;
    extended.push_back(1);
    cache.pin_prefix(extended.data(), 9, 60);  // a follow-up request reused `a`
    store(&cache, model, c);
    CHECK(cache.find(a.data(), 8, true) != nullptr);  // survived although it is older than b
    CHECK(cache.find(b.data(), 8, true) == nullptr);
}

void check_a_pinned_parked_entry_is_not_dropped_first() {
    FakeModel model;
    Clock clock;
    Cache cache(10, 8);
    cache.set_clock([&] { return clock.now; });
    cache.set_host_budget(16);
    const auto p1 = seq(100, 8), p2 = seq(200, 8), p3 = seq(300, 8), p4 = seq(400, 8);
    store(&cache, model, p1, true, 60);  // will be parked, pinned
    store(&cache, model, p2);            // parks p1
    store(&cache, model, p3);            // parks p2; host holds p1 + p2
    store(&cache, model, p4);            // parks p3, so the host tier drops one: p2, not p1
    CHECK(state_of(model, cache.find(p1.data(), 8, true)) == p1);
    CHECK(cache.find(p2.data(), 8, true) == nullptr);
}

void check_exact_allocation_metadata() {
    struct BlockModel : FakeModel {
        // Toy owned block identities, independent of cache lookup behavior.
        std::vector<int> allocation_blocks(const FakeState& state) const {
            return {state.fed.begin(), state.fed.end()};
        }
    } model;
    const auto a = seq(1, 4), b = seq(5, 4), c = seq(9, 4);
    const auto put = [&](PrefillCache<BlockModel>& cache,
                         const std::vector<std::int32_t>& prompt, bool exact = true) {
        Session<BlockModel> session(model, 1, -1, {});
        CHECK(session.prefill(prompt.data(), static_cast<int>(prompt.size()), true));
        cache.store(std::move(session), prompt.data(), static_cast<int>(prompt.size()), exact);
    };
    PrefillCache<BlockModel> cache(1000, 2);
    put(cache, a); put(cache, b);
    CHECK(cache.exact_allocation_blocks(a.data(), 4) == std::vector<int>(a.begin(), a.end()));
    CHECK(cache.exact_allocation_blocks(a.data(), 3).empty());
    auto longer = a; longer.push_back(15);
    CHECK(cache.exact_allocation_blocks(longer.data(), 5).empty());
    CHECK(cache.prefix_allocation_blocks(longer.data(), 5, 1) == std::vector<int>(a.begin(), a.end()));
    CHECK(cache.prefix_allocation_blocks(longer.data(), 5, 2) == std::vector<int>({1, 2}));
    CHECK(cache.prefix_allocation_blocks(longer.data(), 5, 0).empty());
    put(cache, c);
    CHECK(cache.find(a.data(), 4, false) == nullptr);  // peek did not refresh LRU
    PrefillCache<BlockModel> stale_logits(1000, 2);
    put(stale_logits, a, false);
    CHECK(stale_logits.exact_allocation_blocks(a.data(), 4).empty());
    CHECK(stale_logits.prefix_allocation_blocks(a.data(), 4, 1).empty());
    CHECK(stale_logits.prefix_allocation_blocks(longer.data(), 5, 1) == std::vector<int>(a.begin(), a.end()));
    PrefillCache<BlockModel> deeper(1000, 4);
    put(deeper, a);
    auto donor = longer; donor.push_back(20);
    auto query = longer; query.push_back(16);
    put(deeper, donor);
    CHECK(deeper.prefix_match_len(query.data(), 6) == 4);
    CHECK(deeper.shared_prefix_len(query.data(), 6) == 5);
    CHECK(deeper.prefix_allocation_blocks(query.data(), 6, 1).empty());
    deeper.set_shared_prefix_snapshot(false);
    CHECK(deeper.prefix_allocation_blocks(query.data(), 6, 1) == std::vector<int>(a.begin(), a.end()));
    deeper.set_approx_mismatches(1);
    CHECK(deeper.prefix_allocation_blocks(query.data(), 6, 1).empty());
    PrefillCache<BlockModel> parked(1000, 1);
    parked.set_host_budget(1000);
    put(parked, a); put(parked, b);
    const int reloads = model.reloads;
    CHECK(parked.exact_allocation_blocks(a.data(), 4).empty());
    CHECK(parked.prefix_allocation_blocks(longer.data(), 5, 1).empty());
    CHECK(model.reloads == reloads);  // no promotion during the gate
    FakeModel nonpaged;
    CHECK(prefilled(nonpaged, a).allocation_blocks().empty());
}

void check_precleaned_entries_demote_without_a_copy() {
    FakeModel model;
    Cache cache(16, 8);
    cache.set_host_budget(100);
    cache.set_preclean_tokens(8);
    const auto p1 = seq(100, 8), p2 = seq(200, 8), p3 = seq(300, 8);
    store(&cache, model, p1);
    store(&cache, model, p2);
    CHECK(cache.preclean_one());   // p1 is next to be demoted
    CHECK(!cache.preclean_one());  // p2 is outside the window
    CHECK(model.offloads == 1 && cache.demotions() == 0 && cache.entries() == 2);
    store(&cache, model, p3);
    CHECK(model.offloads == 1 && cache.demotions() == 1 && cache.preclean_hits() == 1);
    CHECK(state_of(model, cache.find(p1.data(), 8, true)) == p1);
    CHECK(model.offloads == 2 && cache.preclean_hits() == 1);  // p2 was not copied ahead
}

void check_a_prefetched_entry_keeps_its_host_copy() {
    FakeModel model;
    Cache cache(10, 3);
    cache.set_host_budget(100);
    cache.set_preclean_tokens(10);
    const auto older = seq(100, 3), large = seq(300, 10);
    store(&cache, model, older);
    store(&cache, model, large);  // parks `older`
    store(&cache, model, seq(400, 4));  // parks `large`
    CHECK(cache.prefetch_one() && model.reloads == 1);  // `older` fits again
    const int offloads = model.offloads;
    store(&cache, model, seq(500, 6));  // demotes `older` again, from its copy
    CHECK(cache.preclean_hits() == 1);
    CHECK(model.offloads == offloads);  // that freed enough: nothing was copied
}

}  // namespace

int main() {
    check_longest_prefix_and_exact_only();
    check_exact_allocation_metadata();
    check_eviction_without_host_tier();
    check_demote_then_promote_keeps_state(false);
    check_demote_then_promote_keeps_state(true);
    check_idle_prefetch_uses_spare_capacity();
    check_idle_prefetch_limits_and_failure();
    check_precleaned_entries_demote_without_a_copy();
    check_a_prefetched_entry_keeps_its_host_copy();
    check_failed_offload_does_not_empty_the_host_tier();
    check_host_budget_drops_the_oldest_parked_entry();
    check_over_budget_test_replaces_the_token_count();
    check_reload_survives_an_eviction_it_causes();
    check_evict_one_spares_only_the_held_source();
    check_exact_ok_false_only_serves_longer_requests();
    check_duplicate_store_keeps_one_entry();
    check_shared_prefix_len();
    check_save_and_load_round_trip(false);
    check_save_and_load_round_trip(true);
    check_load_rejects_another_model();
    check_load_rejects_a_truncated_file();
    check_load_keeps_the_most_recent_within_the_host_budget();
    check_a_missing_file_is_an_error();
    check_prefix_match_len_ranks_without_side_effects();
    check_a_pinned_entry_survives_eviction_until_it_expires();
    check_pins_give_way_when_nothing_else_can_be_taken();
    check_pin_prefix_protects_the_entry_a_request_reused();
    check_a_pinned_parked_entry_is_not_dropped_first();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "prefill_cache: ok\n";
    return 0;
}
