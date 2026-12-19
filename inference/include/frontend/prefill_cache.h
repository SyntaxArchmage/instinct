#pragma once

#include "frontend/session.h"
#include "scheduler/prompt_trie.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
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
    std::size_t host_entries() const { return entries_.size() - resident_; }
    std::size_t host_tokens() const { return host_tokens_; }
    std::size_t demotions() const { return demotions_; }
    std::size_t promotions() const { return promotions_; }
    std::uint64_t demote_ns() const { return demote_ns_; }
    std::uint64_t promote_ns() const { return promote_ns_; }

    void set_shared_prefix_snapshot(bool on) { shared_prefix_snapshot_ = on; }
    bool shared_prefix_snapshot() const { return shared_prefix_snapshot_; }
    // Leading tokens of `prompt` that follow a stored prompt's path, whether or
    // not a stored prompt ends there.
    int shared_prefix_len(const std::int32_t* prompt, int prompt_len) const {
        if (prompt_len <= 0) return 0;
        return static_cast<int>(
            trie_.match_depth(prompt, static_cast<std::size_t>(prompt_len)));
    }

    // The longest stored prompt that prefixes `prompt`. A parked entry is
    // rebuilt on the device first; when that fails the entry is dropped and the
    // lookup is a miss.
    const Session<ModelT>* find(
        const std::int32_t* prompt, int prompt_len, bool allow_prefix) {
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
        entries_.splice(entries_.end(), entries_, hit);
        if (hit->image && !promote(hit)) return nullptr;
        return &hit->session;
    }

    // Makes room on the device for a new entry: LRU resident entries are parked
    // in host memory when the tier allows it, and evicted otherwise. Only
    // `store()` calls it: a request cancelled before it prefilled anything has
    // no entry to make room for, and evicting for it would let a flood of short
    // deadlines flush the hot prompt set without ever adding anything.
    void make_room(std::size_t prompt_len) {
        shed_device(prompt_len, nullptr);
    }

    // `exact_ok` is false for a source whose saved logits are not the next-token
    // distribution of exactly this prompt (a finished generation); such an
    // entry only serves strictly longer requests.
    const Session<ModelT>* store(
        Session<ModelT> session,
        const std::int32_t* prompt, int prompt_len, bool exact_ok = true) {
        if (!enabled() || prompt_len <= 0 ||
            static_cast<std::size_t>(prompt_len) > budget_) {
            return nullptr;
        }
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
                                 id, std::nullopt, exact_ok});
        index_[id] = std::prev(entries_.end());
        tokens_ += static_cast<std::size_t>(prompt_len);
        ++resident_;
        return &entries_.back().session;
    }

private:
    struct Entry {
        Session<ModelT> session;
        std::vector<std::int32_t> prompt;
        std::uint64_t id;
        // Set while the entry's model state lives in host memory.
        std::optional<typename ModelT::HostImage> image;
        bool exact_ok = true;
    };
    using Iter = typename std::list<Entry>::iterator;

    static std::uint64_t since(std::chrono::steady_clock::time_point start) {
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count());
    }

    Iter first_resident() {
        return std::find_if(entries_.begin(), entries_.end(),
                            [](const Entry& e) { return !e.image; });
    }
    Iter first_parked(const Entry* keep) {
        return std::find_if(entries_.begin(), entries_.end(),
                            [&](const Entry& e) { return e.image && &e != keep; });
    }

    // Removes an entry from the list, the trie, and the counters.
    void drop(Iter it) {
        const std::size_t length = it->prompt.size();
        trie_.erase(it->prompt.data(), length, it->id);
        index_.erase(it->id);
        if (it->image) {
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
        if (!it->session.offload(&image, &error)) return false;
        demote_ns_ += since(start);
        while (host_tokens_ + length > host_budget_) {
            const Iter parked = first_parked(keep);
            if (parked == entries_.end()) return false;
            drop(parked);
            ++evictions_;
        }
        it->image = std::move(image);
        tokens_ -= length;
        --resident_;
        host_tokens_ += length;
        ++demotions_;
        return true;
    }

    // Frees device room for `prompt_len` more tokens and one more entry.
    void shed_device(std::size_t prompt_len, const Entry* keep) {
        while (resident_ > 0 &&
               (tokens_ + prompt_len > budget_ || resident_ >= max_entries_)) {
            const Iter victim = first_resident();
            if (!demote(victim, keep)) {
                drop(victim);
                ++evictions_;
            }
        }
    }

    // Rebuilds a parked entry on the device. The entry is already the most
    // recently used, so shedding for it never picks it.
    bool promote(Iter it) {
        const std::size_t length = it->prompt.size();
        shed_device(length, &*it);
        if (tokens_ + length > budget_ || resident_ >= max_entries_) {
            drop(it);
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        std::string error;
        if (!it->session.reload(*it->image, &error)) {
            drop(it);
            return false;
        }
        promote_ns_ += since(start);
        it->image.reset();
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
    bool shared_prefix_snapshot_ = false;
    std::size_t budget_;
    std::size_t max_entries_;
    std::size_t host_budget_ = 0;
    std::size_t resident_ = 0;
    std::size_t tokens_ = 0;
    std::size_t host_tokens_ = 0;
    std::size_t evictions_ = 0;
    std::size_t demotions_ = 0;
    std::size_t promotions_ = 0;
    std::uint64_t demote_ns_ = 0;
    std::uint64_t promote_ns_ = 0;
};
}  // namespace instinct::frontend
