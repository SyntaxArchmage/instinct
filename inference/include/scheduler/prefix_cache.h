#pragma once

#include "scheduler/kv_blocks.h"

#include <cstdint>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instinct::scheduler {
// FNV-1a. The scheduler may not include frontend's prompt hash (module
// boundary), so the chain lives here; it starts from 0 because only the block
// boundaries are keys, not the whole prompt.
inline constexpr std::uint64_t kPrefixHashPrime = 1099511628211ull;

// A token-hash index over full blocks, so a later request can start from KV it
// never computed. This is the block-level cache design 11 keeps OPEN, and it is
// deliberately not `BlockTable::share_prefix`: that forks a *live* sequence and
// copies its tail, while this shares *dead* blocks the cache itself owns and
// evicts by refcount.
//
// Only full blocks are cached. A partial tail block is still being written by
// whoever prefilled it, and sharing it would mean two sequences writing the
// same rows. The key is a 64-bit FNV-1a chain over the tokens up to the end of
// the block, so a block only matches a prefix that produced exactly those
// tokens in exactly that order -- apart from a 2^-64 collision, which is the
// same exposure llama.cpp's block cache accepts. The chain is local to this
// module (frontend has its own prompt hash, but the scheduler may not include
// it).
//
// The cache holds one reference of its own on every cached block. Eviction
// drops that reference; a block a sequence still uses stays allocated until the
// sequence finishes. `manager` must outlive the cache.
class BlockPrefixCache {
public:
    // Throws std::invalid_argument for a null manager or a non-positive cap.
    BlockPrefixCache(BlockManager* manager, int max_blocks);
    // Releases every reference the cache still holds, so a destroyed cache does
    // not pin the pool.
    ~BlockPrefixCache();
    BlockPrefixCache(const BlockPrefixCache&) = delete;
    BlockPrefixCache& operator=(const BlockPrefixCache&) = delete;

    // Longest cached prefix of `tokens`: appends the matching block ids, in
    // token order, and returns how many tokens they cover -- always a multiple
    // of the block size, never the partial tail. Matching stops at the first
    // block that is not cached, because the chain would diverge there.
    //
    // The caller owns one reference to each returned block and must release it
    // (or hand it to a BlockTable, which releases it on clear). Pass
    // `blocks == nullptr` to probe the length without taking references.
    int match(const std::int32_t* tokens, int count, std::vector<int>* blocks);

    // Caches the full blocks of the first `count` tokens; `block_ids` is the
    // owner's table in token order, so entry i covers tokens
    // [i*block_tokens, (i+1)*block_tokens). Blocks already cached under the
    // same key are not retained twice, but they are refreshed in the LRU.
    // Evicts least recently used blocks past the cap.
    void insert(const std::int32_t* tokens, int count,
                const std::vector<int>& block_ids);

private:
    // The LRU order: the node carries both halves of an entry, so eviction and
    // the map never have to look a key up twice.
    using Node = std::pair<std::uint64_t, int>;  // key, block id
    using Order = std::list<Node>;               // front = least recently used
    using Slot = Order::iterator;

    // Calls `on_block(key, block_index)` at each full-block boundary, in order,
    // and stops as soon as it returns false. One walk, so matching and
    // inserting cannot disagree about a key.
    template <typename OnBlock>
    void walk_blocks(const std::int32_t* tokens, int count, OnBlock&& on_block);
    // Marks a hit as most recently used.
    void touch(Slot slot) { order_.splice(order_.end(), order_, slot); }
    // Drops least recently used blocks until the cap holds again.
    void evict();

    BlockManager* manager_;
    std::size_t max_blocks_;
    Order order_;
    std::unordered_map<std::uint64_t, Slot> entries_;
};

template <typename OnBlock>
void BlockPrefixCache::walk_blocks(const std::int32_t* tokens, int count,
                                   OnBlock&& on_block) {
    const auto block_tokens = static_cast<std::size_t>(manager_->block_tokens());
    const std::size_t whole =
        static_cast<std::size_t>(manager_->full_blocks(count));
    std::uint64_t hash = 0;
    for (std::size_t block = 0; block < whole; ++block) {
        const std::size_t begin = block * block_tokens;
        for (std::size_t token = begin; token < begin + block_tokens; ++token) {
            hash ^= static_cast<std::uint64_t>(
                static_cast<std::uint32_t>(tokens[token]));
            hash *= kPrefixHashPrime;
        }
        if (!on_block(hash, block)) return;
    }
}
}  // namespace instinct::scheduler