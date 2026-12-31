#pragma once

#include "frontend/session.h"
#include "runtime/kv_cache_config.h"
#include "scheduler/prompt_trie.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <list>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace instinct::frontend {
// The server's prompt cache: whole prefilled sessions keyed by their token
// sequence in a prefix trie, evicted least recently used. With a host budget an
// entry the device budget would evict is parked in host memory instead and
// rebuilt on a hit (design 24). Lives in a header so it can be tested with a
// fake model, without a GPU.
//
// ModelT is what Session needs plus, for the host tier, `HostImage`,
// offload_state(), and reload_state().
template <typename ModelT>
class PrefillCache {
public:
    PrefillCache(std::size_t token_budget, std::size_t entry_limit)
        : budget_(token_budget), max_entries_(entry_limit) {}

    // A zero token budget or entry limit disables the cache.
    bool enabled() const { return budget_ != 0 && max_entries_ != 0; }
    // True when a prompt of this length may be stored; callers check this
    // before acquiring so a miss never prefills a source that store() rejects.
    bool eligible(std::size_t prompt_len) const {
        return enabled() && prompt_len > 0 && prompt_len <= budget_;
    }
    // Entries and tokens held on the device. Parked entries are counted apart.
    std::size_t entries() const { return resident_; }
    std::size_t tokens() const { return tokens_; }
    std::size_t evictions() const { return evictions_; }

    // Host tier: an entry the device budget would evict is parked in pinned host
    // memory instead, up to `tokens` prompt tokens, and rebuilt on a hit. Zero
    // disables the tier. Reloading is far cheaper than prefilling again.
    void set_host_budget(std::size_t tokens) { host_budget_ = tokens; }
    // For models whose parked images share memory, so that prompt lengths do
    // not measure it: true while the tier holds more than it may. Replaces the
    // token count as the eviction test.
    void set_host_over_budget(std::function<bool()> over) {
        host_over_ = std::move(over);
    }
    std::size_t host_entries() const { return entries_.size() - resident_; }
    std::size_t host_tokens() const { return host_tokens_; }
    std::size_t demotions() const { return demotions_; }
    std::size_t promotions() const { return promotions_; }
    std::size_t prefetches() const { return prefetches_; }
    std::size_t prefetch_hits() const { return prefetch_hits_; }
    std::uint64_t demote_ns() const { return demote_ns_; }
    std::uint64_t promote_ns() const { return promote_ns_; }

    // Predictive residency, demotion side. Eviction order is known ahead, so the
    // entries next in line are copied to the host while they stay resident, and
    // demoting one of them then only drops its device state.
    void set_preclean_tokens(std::size_t tokens) { preclean_tokens_ = tokens; }
    std::size_t precleans() const { return precleans_; }
    std::size_t preclean_hits() const { return preclean_hits_; }
    std::uint64_t preclean_ns() const { return preclean_ns_; }

    // Copies the first entry without a clean copy within the next
    // `preclean_tokens_` of eviction order (pinned entries, evicted only as a
    // last resort, are skipped). False when there is nothing to do. Room is made
    // as that entry's demotion would make it, only earlier: clean copies further
    // from eviction go first, then the oldest parked entries.
    bool preclean_one() {
        // A copy that did not fit will not fit until the cache changes.
        if (host_budget_ == 0 || preclean_full_at_ == generation_) return false;
        std::size_t window = 0;
        for (auto it = entries_.begin(); it != entries_.end() && window < preclean_tokens_; ++it) {
            if (it->image || pinned(*it)) continue;
            const std::size_t length = it->prompt.size();
            window += length;
            if (it->clean) continue;
            // A token budget is known before copying; `host_over_` counts bytes
            // that exist, so it can only be asked afterwards.
            while (!host_over_ && host_full(length)) {
                if (!make_host_room(&*it)) return false;
            }
            typename ModelT::HostImage image;
            const auto start = std::chrono::steady_clock::now();
            std::string error;
            if (!it->session.snapshot(&image, &error)) return false;
            preclean_ns_ += since(start);
            while (host_over_ && host_over_()) {
                if (!make_host_room(&*it)) {
                    preclean_full_at_ = generation_;
                    return false;
                }
            }
            keep_clean(*it, std::move(image));
            ++precleans_;
            return true;
        }
        return false;
    }

    bool has_prefetch_room() const { return host_entries() != 0 && fits(1); }

    bool prefetch_one() {
        if (!has_prefetch_room()) return false;
        for (auto candidate = entries_.rbegin(); candidate != entries_.rend(); ++candidate) {
            if (!candidate->image || !fits(candidate->prompt.size())) continue;
            Entry& entry = *candidate;
            // A wrong guess must cost nothing: the host copy stays.
            if (!reload(entry, preclean_tokens_ != 0)) return false;
            entry.prefetched = true;
            ++prefetches_;
            return true;
        }
        return false;
    }

    // Semantic pin: an entry pinned for N seconds is passed over when the cache
    // picks something to park or evict, for as long as anything unpinned can
    // be taken instead (a cache with only pinned entries must still make room).
    // `pins_overridden()` counts the times it could not.
    void set_clock(std::function<std::chrono::steady_clock::time_point()> now) {
        now_ = std::move(now);
    }
    std::size_t pins_overridden() const { return pins_overridden_; }
    // Pins the entry that serves `prompt` (the longest stored prefix), if any.
    void pin_prefix(const std::int32_t* prompt, int prompt_len, int seconds) {
        if (seconds <= 0 || prompt_len <= 0) return;
        const auto found = index_.find(trie_.longest_prefix(
            prompt, static_cast<std::size_t>(prompt_len), true));
        if (found != index_.end()) found->second->pinned_until = now_() + std::chrono::seconds(seconds);
    }

    void set_shared_prefix_snapshot(bool on) { shared_prefix_snapshot_ = on; }
    // Async offload: a demotion only enqueues its device-to-host copies, so the
    // executor does not wait for them. save() syncs before reading host images.
    void set_async_offload(bool on) { async_offload_ = on; }
    bool shared_prefix_snapshot() const { return shared_prefix_snapshot_; }
    // Leading tokens of `prompt` that follow a stored prompt's path, whether or
    // not a stored prompt ends there.
    int shared_prefix_len(const std::int32_t* prompt, int prompt_len) const {
        if (prompt_len <= 0) return 0;
        return static_cast<int>(
            trie_.match_depth(prompt, static_cast<std::size_t>(prompt_len)));
    }

    // Tokens of the longest stored prompt that prefixes `prompt`, without
    // touching the LRU order or rebuilding a parked entry. What a scheduler asks
    // to rank waiting requests by how much of them is already cached.
    int prefix_match_len(const std::int32_t* prompt, int prompt_len) const {
        if (prompt_len <= 0) return 0;
        const auto found = index_.find(trie_.longest_prefix(
            prompt, static_cast<std::size_t>(prompt_len), true));
        return found == index_.end() ? 0 : static_cast<int>(found->second->prompt.size());
    }

    // An unparked exact hit needs no promotion or shared-prefix recomputation.
    // Admission may inspect it without touching LRU or acquiring model state.
    std::vector<int> exact_allocation_blocks(const std::int32_t* prompt, int prompt_len) const {
        if (prompt_len <= 0 || !eligible(static_cast<std::size_t>(prompt_len))) return {};
        const auto found = index_.find(trie_.longest_prefix(
            prompt, static_cast<std::size_t>(prompt_len), false));
        if (found == index_.end() || found->second->image || !found->second->exact_ok) return {};
        return found->second->session.allocation_blocks();
    }

    // Credit only a source find() will actually adopt. A deeper shared snapshot
    // or approximate alias may choose different physical blocks after the gate.
    std::vector<int> prefix_allocation_blocks(const std::int32_t* prompt, int prompt_len,
                                              int block_tokens) const {
        if (prompt_len <= 0 || block_tokens <= 0 || approx_mismatches_ > 0 ||
            !eligible(static_cast<std::size_t>(prompt_len))) return {};
        const auto found = index_.find(trie_.longest_prefix(
            prompt, static_cast<std::size_t>(prompt_len), true));
        if (found == index_.end() || found->second->image) return {};
        const auto& entry = *found->second;
        const int prefix_len = static_cast<int>(entry.prompt.size());
        if ((prefix_len == prompt_len && !entry.exact_ok) ||
            (prefix_len < prompt_len && shared_prefix_snapshot_ &&
             shared_prefix_len(prompt, prompt_len) > prefix_len)) return {};
        auto physical = entry.session.allocation_blocks();
        // The partial source tail is copied during clone; it is never shared.
        physical.resize(std::min(physical.size(),
            entry.prompt.size() / static_cast<std::size_t>(block_tokens)));
        return physical;
    }

    // Approximate reuse: the longest resident entry, shorter than `prompt` and
    // longer than any exact prefix of it, that differs from `prompt`'s leading
    // tokens in at most `mismatches` places. Null when there is none. The
    // state it returns was not built from `prompt`'s tokens.
    void set_approx_mismatches(int mismatches) { approx_mismatches_ = mismatches; }
    const Session<ModelT>* find_approximate(const std::int32_t* prompt, int prompt_len,
                                            int* length) {
        if (approx_mismatches_ <= 0 || prompt_len <= 1) return nullptr;
        std::size_t best = static_cast<std::size_t>(prefix_match_len(prompt, prompt_len));
        Iter hit = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const std::size_t size = it->prompt.size();
            if (it->image || size <= best || size >= static_cast<std::size_t>(prompt_len)) continue;
            int differ = 0;
            for (std::size_t i = 0; i < size && differ <= approx_mismatches_; ++i) {
                differ += it->prompt[i] != prompt[i];
            }
            if (differ > approx_mismatches_) continue;
            best = size;
            hit = it;
        }
        if (hit == entries_.end()) return nullptr;
        touch(hit);
        held_ = &hit->session;
        *length = static_cast<int>(best);
        return &hit->session;
    }

    // The longest stored prompt that prefixes `prompt`. A parked entry is
    // rebuilt on the device first; when that fails the entry is dropped and the
    // lookup is a miss.
    const Session<ModelT>* find(
        const std::int32_t* prompt, int prompt_len, bool allow_prefix) {
        held_ = nullptr;
        if (prompt_len <= 0) return nullptr;
        const auto length = static_cast<std::size_t>(prompt_len);
        auto found = index_.find(trie_.longest_prefix(prompt, length, allow_prefix));
        // An entry whose logits are stale cannot answer a request of exactly its
        // length: fall back to a shorter one, so at least one token is forwarded
        // and the logits come out right.
        if (found != index_.end() && !found->second->exact_ok &&
            found->second->prompt.size() == length) {
            found = (allow_prefix && length > 1)
                        ? index_.find(trie_.longest_prefix(prompt, length - 1, true))
                        : index_.end();
        }
        if (found == index_.end()) return nullptr;
        const Iter hit = found->second;
        touch(hit);
        if (hit->image && !promote(hit)) return nullptr;
        if (hit->prefetched) {
            hit->prefetched = false;
            ++prefetch_hits_;
        }
        held_ = &hit->session;
        return &hit->session;
    }

    // Persistence: writes every entry (prompt, logits, state) to `path`, so a
    // restarted server can start with the cache it had. Resident entries are
    // parked in host memory first (the cache stays consistent and rebuilds them
    // on demand). The file is written beside `path` and renamed into place, so a
    // crash never leaves a half-written file. `fingerprint` ties the file to one
    // model. Needs ModelT::write_host_image.
    bool save(const std::string& path, const std::string& fingerprint,
              std::string* error = nullptr) {
        if (!ModelT::sync_host_images()) return fail(error, "host image sync failed");
        const std::string temp = path + ".tmp";
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out) return fail(error, "cannot open " + temp);
        out.write(kMagic, sizeof(kMagic));
        put_u32(out, static_cast<std::uint32_t>(fingerprint.size()));
        out.write(fingerprint.data(), static_cast<std::streamsize>(fingerprint.size()));
        put_u32(out, static_cast<std::uint32_t>(entries_.size()));
        for (Entry& entry : entries_) {
            const std::size_t length = entry.prompt.size();
            if (!entry.image) {
                typename ModelT::HostImage image;
                if (!take_image(entry, &image, error, false)) return false;
                entry.image = std::move(image);
                entry.prefetched = false;
                tokens_ -= length;
                --resident_;
                host_tokens_ += length;
            }
            put_u32(out, static_cast<std::uint32_t>(length));
            out.write(reinterpret_cast<const char*>(entry.prompt.data()),
                      static_cast<std::streamsize>(length * sizeof(std::int32_t)));
            out.put(entry.exact_ok ? 1 : 0);
            const std::vector<float>& logits = entry.session.logits();
            put_u32(out, static_cast<std::uint32_t>(logits.size()));
            out.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
            if (!ModelT::write_host_image(out, *entry.image)) {
                return fail(error, "cannot write a state image");
            }
        }
        out.close();
        if (!out) return fail(error, "write to " + temp + " failed");
        if (std::rename(temp.c_str(), path.c_str()) != 0) {
            return fail(error, "cannot rename " + temp + " to " + path);
        }
        return true;
    }

    // Reads a file written by save() into the host tier, in its LRU order, up to
    // the host budget. Nothing is changed unless the whole file is valid and
    // belongs to this model. Needs ModelT::read_host_image.
    bool load(const ModelT& model, const std::string& path, const std::string& fingerprint,
              std::string* error = nullptr) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return fail(error, "cannot open " + path);
        char magic[sizeof(kMagic)];
        in.read(magic, sizeof(magic));
        if (!in || std::string(magic, sizeof(magic)) != std::string(kMagic, sizeof(kMagic))) {
            return fail(error, path + " is not a saved prompt cache");
        }
        std::uint32_t fingerprint_size = 0;
        if (!get_u32(in, &fingerprint_size) || fingerprint_size > 4096) {
            return fail(error, "corrupt header");
        }
        std::string saved(fingerprint_size, '\0');
        in.read(saved.data(), static_cast<std::streamsize>(fingerprint_size));
        if (!in || saved != fingerprint) {
            return fail(error, "the saved cache is for a different model");
        }
        std::uint32_t count = 0;
        if (!get_u32(in, &count)) return fail(error, "corrupt header");

        std::vector<Entry> loaded;
        for (std::uint32_t i = 0; i < count; ++i) {
            std::uint32_t length = 0;
            if (!get_u32(in, &length) || length == 0 || length > (1u << 26)) {
                return fail(error, "corrupt entry");
            }
            std::vector<std::int32_t> tokens(length);
            in.read(reinterpret_cast<char*>(tokens.data()),
                    static_cast<std::streamsize>(length * sizeof(std::int32_t)));
            const int exact = in.get();
            std::uint32_t logit_count = 0;
            if (!in || exact < 0 || !get_u32(in, &logit_count) || logit_count > (1u << 24)) {
                return fail(error, "corrupt entry");
            }
            std::vector<float> logits(logit_count);
            in.read(reinterpret_cast<char*>(logits.data()),
                    static_cast<std::streamsize>(logit_count * sizeof(float)));
            typename ModelT::HostImage image;
            if (!in || !ModelT::read_host_image(in, &image)) {
                return fail(error, "corrupt or truncated state image");
            }
            Session<ModelT> session(model, 1, -1, {});
            if (!session.adopt_parked(tokens.data(), static_cast<int>(length), logits, error)) {
                return false;
            }
            loaded.push_back(Entry{std::move(session), std::move(tokens), 0, std::move(image),
                                   exact != 0});
        }
        // Keep the most recently used entries that fit the host budget, and
        // restore them in their saved order.
        std::vector<bool> keep(loaded.size(), false);
        std::size_t room = host_budget_ > host_tokens_ ? host_budget_ - host_tokens_ : 0;
        for (std::size_t i = loaded.size(); i-- > 0;) {
            const std::size_t length = loaded[i].prompt.size();
            if (length > room) continue;
            keep[i] = true;
            room -= length;
        }
        for (std::size_t i = 0; i < loaded.size(); ++i) {
            if (!keep[i]) continue;
            Entry& entry = loaded[i];
            const std::size_t length = entry.prompt.size();
            entry.id = next_id_++;
            trie_.insert(entry.prompt.data(), length, entry.id);
            host_tokens_ += length;
            entries_.push_back(std::move(entry));
            index_[entries_.back().id] = std::prev(entries_.end());
        }
        return true;
    }

    // Makes room on the device for a new entry: LRU resident entries are parked
    // in host memory when the tier allows it, and evicted otherwise. Only
    // `store()` calls it: a request cancelled before it prefilled anything has
    // no entry to make room for, and evicting for it would let a flood of short
    // deadlines flush the hot prompt set without ever adding anything.
    void make_room(std::size_t prompt_len) {
        shed_device(prompt_len, nullptr);
    }

    // The source a caller is cloning from: find() and find_approximate() hold
    // what they return, hold() names a session store() returned. evict_one()
    // leaves it alone until release_held() or the next find().
    void hold(const Session<ModelT>* source) { held_ = source; }
    void release_held() { held_ = nullptr; }

    // Releases the least recently used device entry, parking it when the host
    // tier allows, so a model short of device memory can continue. Only the
    // held source stays: admission does not count cached blocks, so every other
    // entry, the newest included, has to be reclaimable.
    bool evict_one() {
        const Iter victim = oldest_unpinned(
            [this](const Entry& e) { return !e.image && &e.session != held_; });
        if (victim == entries_.end()) return false;
        release(victim, nullptr);
        return true;
    }

    // `exact_ok` is false for a source whose saved logits are not the next-token
    // distribution of exactly this prompt (a finished generation); such an
    // entry only serves strictly longer requests.
    const Session<ModelT>* store(
        Session<ModelT> session,
        const std::int32_t* prompt, int prompt_len, bool exact_ok = true,
        int pin_s = 0) {
        if (!enabled() || prompt_len <= 0 ||
            static_cast<std::size_t>(prompt_len) > budget_) {
            return nullptr;
        }
        if (!session.cache_source()) return nullptr;
#ifdef INSTINCT_KV_RESIDENCY
        while (host_over_ && host_over_()) {
            if (drop_clean()) continue;
            auto victim = first_parked(nullptr);
            if (victim == entries_.end()) victim = first_resident();
            if (victim == entries_.end()) return nullptr;
            drop(victim);
            ++evictions_;
        }
#endif
        // One entry per exact prompt: the trie keeps only the newest id, so an
        // older one would be unreachable yet still hold budget.
        if (const std::uint64_t old = trie_.longest_prefix(
                prompt, static_cast<std::size_t>(prompt_len), false)) {
            if (const auto found = index_.find(old); found != index_.end()) {
                drop(found->second);
            }
        }
        make_room(static_cast<std::size_t>(prompt_len));
        const std::uint64_t id = next_id_++;
        trie_.insert(prompt, static_cast<std::size_t>(prompt_len), id);
        entries_.push_back(Entry{std::move(session),
                                 std::vector<std::int32_t>(prompt,
                                                           prompt + prompt_len),
                                 id, std::nullopt, exact_ok,
                                 pin_s > 0 ? now_() + std::chrono::seconds(pin_s)
                                           : std::chrono::steady_clock::time_point{}});
        index_[id] = std::prev(entries_.end());
        tokens_ += static_cast<std::size_t>(prompt_len);
        ++resident_;
        ++generation_;
        return &entries_.back().session;
    }

private:
    static constexpr char kMagic[8] = {'I', 'N', 'S', 'T', 'K', 'V', '0', '2'};

    static bool fail(std::string* error, const std::string& message) {
        if (error != nullptr) *error = message;
        return false;
    }
    static void put_u32(std::ostream& out, std::uint32_t value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    }
    static bool get_u32(std::istream& in, std::uint32_t* value) {
        in.read(reinterpret_cast<char*>(value), sizeof(*value));
        return static_cast<bool>(in);
    }

    struct Entry {
        Session<ModelT> session;
        std::vector<std::int32_t> prompt;
        std::uint64_t id;
        // Set while the entry's model state lives in host memory.
        std::optional<typename ModelT::HostImage> image;
        bool exact_ok = true;
        // Zero (the epoch) means not pinned.
        std::chrono::steady_clock::time_point pinned_until{};
        bool prefetched = false;
        // Host copy of a resident entry's state. Cached states never change, so
        // it stays valid for as long as the entry does.
        std::optional<typename ModelT::HostImage> clean{};
    };
    using Iter = typename std::list<Entry>::iterator;

    static std::uint64_t since(std::chrono::steady_clock::time_point start) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count());
    }

    bool pinned(const Entry& e) const {
        return e.pinned_until != std::chrono::steady_clock::time_point{} &&
               e.pinned_until > now_();
    }
    // The oldest entry matching `usable`, skipping pinned ones unless nothing
    // else is left.
    template <typename Pred>
    Iter oldest_unpinned(Pred usable) {
        Iter fallback = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (!usable(*it)) continue;
            if (!pinned(*it)) return it;
            if (fallback == entries_.end()) fallback = it;
        }
        if (fallback != entries_.end()) ++pins_overridden_;
        return fallback;
    }
    Iter first_resident() {
        return oldest_unpinned([](const Entry& e) { return !e.image; });
    }
    Iter first_parked(const Entry* keep) {
        return oldest_unpinned([&](const Entry& e) {
            return e.image && &e != keep && &e != reloading_;
        });
    }

    bool host_full(std::size_t extra) {
        return host_over_ ? host_over_() : host_tokens_ + clean_tokens_ + extra > host_budget_;
    }
    void keep_clean(Entry& entry, typename ModelT::HostImage&& image) {
        entry.clean = std::move(image);
        clean_tokens_ += entry.prompt.size();
    }
    void forget_clean(Entry& entry) {
        if (!entry.clean) return;
        entry.clean.reset();
        clean_tokens_ -= entry.prompt.size();
    }
    // Gives up the clean copy furthest from eviction, looking no nearer to it
    // than `until`. False when there is none.
    bool drop_clean(const Entry* until = nullptr) {
        for (auto it = entries_.rbegin(); it != entries_.rend() && &*it != until; ++it) {
            if (!it->clean) continue;
            forget_clean(*it);
            return true;
        }
        return false;
    }

    // Moves a resident entry's state off the device, into its clean copy when
    // there is one.
    bool take_image(Entry& entry, typename ModelT::HostImage* image, std::string* error,
                    bool async) {
        if (!entry.clean) return entry.session.offload(image, error, async);
        *image = std::move(*entry.clean);
        forget_clean(entry);
        entry.session.release_state();
        ++preclean_hits_;
        return true;
    }

    // Frees some host memory on behalf of `keep`. False when there is none left.
    bool make_host_room(const Entry* keep) {
        if (drop_clean(keep)) return true;
        const Iter parked = first_parked(keep);
        if (parked == entries_.end()) return false;
        drop(parked);
        ++evictions_;
        return true;
    }

    // Removes an entry from the list, the trie, and the counters.
    void drop(Iter it) {
        ++generation_;
        if (&it->session == held_) held_ = nullptr;
        forget_clean(*it);
        const std::size_t length = it->prompt.size();
        trie_.erase(it->prompt.data(), length, it->id);
        index_.erase(it->id);
        if (it->image) {
            // An async offload may still be writing this image: wait before its
            // pinned buffers are freed. A failed sync is reported by the next
            // device operation.
            if (async_offload_) (void)ModelT::sync_host_images();
            host_tokens_ -= length;
        } else {
            tokens_ -= length;
            --resident_;
        }
        entries_.erase(it);
    }

    // Parks a resident entry in host memory, evicting the oldest parked entries
    // to fit (never `keep`, which may be null). False when the tier is off, the entry cannot fit,
    // or the copy fails; the caller then evicts it.
    bool demote(Iter it, const Entry* keep) {
        const std::size_t length = it->prompt.size();
        if (host_budget_ == 0 || length > host_budget_) return false;
        // Copy first: a failed copy must not have already evicted parked
        // entries to make room for something that never arrived.
        typename ModelT::HostImage image;
        const auto start = std::chrono::steady_clock::now();
        std::string error;
        if (!take_image(*it, &image, &error, async_offload_)) return false;
        demote_ns_ += since(start);
        ++generation_;
        // With `host_over_`, the new image is already counted.
        while (host_full(length)) {
            // Clean copies only save time: they go before any parked entry.
            if (drop_clean()) continue;
            const Iter parked = first_parked(keep);
            if (parked == entries_.end()) return false;
            drop(parked);
            ++evictions_;
        }
        it->image = std::move(image);
        it->prefetched = false;
        tokens_ -= length;
        --resident_;
        host_tokens_ += length;
        ++demotions_;
        return true;
    }

    bool fits(std::size_t length) const {
        return resident_ < max_entries_ && length <= budget_ - tokens_;
    }

    // Frees device room for `prompt_len` more tokens and one more entry.
    void shed_device(std::size_t prompt_len, const Entry* keep) {
        while (resident_ > 0 && !fits(prompt_len)) {
            release(first_resident(), keep);
        }
    }

    // Marks an entry as the most recently used.
    void touch(Iter it) { entries_.splice(entries_.end(), entries_, it); }

    // Takes a resident entry off the device: parked when the tier allows it
    // (without dropping `keep` to make room), evicted otherwise.
    void release(Iter it, const Entry* keep) {
        if (!demote(it, keep)) {
            drop(it);
            ++evictions_;
        }
    }

    // Rebuilds a parked entry on the device. The entry is already the most
    // recently used, so shedding for it never picks it.
    bool promote(Iter it) {
        const std::size_t length = it->prompt.size();
        shed_device(length, &*it);
        if (!fits(length) || !reload(*it)) {
            drop(it);
            return false;
        }
        return true;
    }

    bool reload(Entry& entry, bool keep_copy = false) {
        const auto start = std::chrono::steady_clock::now();
        // Reloading can run out of device blocks and park another entry, whose
        // eviction from the host tier must not take this one.
        reloading_ = &entry;
        const bool reloaded = entry.session.reload(*entry.image);
        reloading_ = nullptr;
        if (!reloaded) return false;
        promote_ns_ += since(start);
        const std::size_t length = entry.prompt.size();
        if (keep_copy) keep_clean(entry, std::move(*entry.image));
        entry.image.reset();
        ++generation_;
        host_tokens_ -= length;
        tokens_ += length;
        ++resident_;
        ++promotions_;
        return true;
    }

    std::list<Entry> entries_;
    std::unordered_map<std::uint64_t, Iter> index_;
    instinct::scheduler::PromptTrie trie_;
    std::uint64_t next_id_ = 1;
    bool shared_prefix_snapshot_ =
        instinct::runtime::KvCacheConfig{}.shared_prefix_snapshot;
    bool async_offload_ = false;
    std::size_t budget_;
    std::size_t max_entries_;
    std::size_t host_budget_ = 0;
    std::size_t resident_ = 0;
    std::size_t tokens_ = 0;
    std::size_t host_tokens_ = 0;
    std::size_t preclean_tokens_ = 0;
    std::size_t clean_tokens_ = 0;
    std::size_t precleans_ = 0;
    std::size_t preclean_hits_ = 0;
    std::uint64_t preclean_ns_ = 0;
    // Counts changes to which entries are cached and where.
    std::uint64_t generation_ = 1;
    std::uint64_t preclean_full_at_ = 0;
    std::function<bool()> host_over_;
    const Entry* reloading_ = nullptr;
    const Session<ModelT>* held_ = nullptr;
    std::size_t evictions_ = 0;
    std::size_t demotions_ = 0;
    std::size_t promotions_ = 0;
    std::size_t prefetches_ = 0;
    std::size_t prefetch_hits_ = 0;
    std::uint64_t demote_ns_ = 0;
    std::uint64_t promote_ns_ = 0;
    std::size_t pins_overridden_ = 0;
    int approx_mismatches_ = 0;
    std::function<std::chrono::steady_clock::time_point()> now_ = [] {
        return std::chrono::steady_clock::now();
    };
};
}  // namespace instinct::frontend
