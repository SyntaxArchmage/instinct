#pragma once

#include "scheduler/kv_blocks.h"

#include <cstdint>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instinct::scheduler {
// A token-hash index over full blocks, so a later request can start from KV it
// never computed. This is the block-level cache design 11 keeps OPEN, and it is
// deliberately not `BlockTable::share_prefix`: that forks a *live* sequence and
// copies its tail, while this shares *dead* blocks the cache itself owns and
// evicts by refcount.
//
// Only full blocks are cached. A partial tail block is still being written by
// whoever prefilled it, and sharing it would mean two sequences writing the
// same rows. The key is a 64-bit FNV-1a chain over the tokens up to the end of
// the block with the block depth mixed in, so a block only matches a prefix
// that produced exactly those tokens in exactly that order -- apart from a
// 2^-64 collision, which is the same exposure llama.cpp's block cache accepts.
// The chain is local to this module (frontend has its own prompt hash, but the
// scheduler may not include it).
//
// Scope: KV only. The 48 GDN layers of the hot model keep a per-sequence
// recurrent state that cannot be indexed by token, so a hit saves the
// attention layers' work and the caller still has to replay the matched tokens
// through GDN. Budget: `max_blocks` is independent of the pool size; a block
// the cache evicts stays allocated while a live sequence holds it, and
// admission cannot see cache-held blocks as reclaimable.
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

    // Length in tokens of the cached prefix of `tokens` -- always a multiple of
    // the block size, never the partial tail. A probe: it takes no references
    // and does not touch the LRU, so asking does not make an entry look used.
    int probe(const std::int32_t* tokens, int count) const;

    // Same match, but takes a reference on each block and marks it used. Block
    // ids are appended in token order; the caller owns one reference to each
    // and must release it.
    int take(const std::int32_t* tokens, int count, std::vector<int>* blocks);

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

    // Marks a hit as most recently used.
    void touch(Slot slot) { order_.splice(order_.end(), order_, slot); }
    // Drops least recently used blocks until the cap holds again.
    void evict();

    BlockManager* manager_;
    std::size_t max_blocks_;
    Order order_;
    std::unordered_map<std::uint64_t, Slot> entries_;
};
}  // namespace instinct::scheduler