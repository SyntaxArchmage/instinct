#pragma once

#include "scheduler/kv_blocks.h"

#include <cstdint>
#include <cstddef>
#include <memory>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instinct::scheduler {
// Host-side radix index over full KV blocks: the metadata half of backend A
// (`backend: paged_radix`, design 23/24). Nodes form a prefix tree of full
// blocks; a node is never evicted while any cached child remains, so a shared
// prefix survives even when its longer suffixes are evicted. The cache holds
// one BlockManager reference per cached node; take() adds references for the
// caller, and eviction only drops the cache's own reference.
//
// Scope matches BlockPrefixCache: full blocks only, token hash chain local to
// this module, KV only (the per-sequence GDN state still needs its own
// checkpoint/copy path). Budget: max_blocks is independent of the pool size,
// and the references the cache holds count against admission; stage 3 has to
// reserve pool capacity or reclaim cache blocks before admitting. Eviction is
// leaf-LRU and prefers leaves no live sequence holds; `reclaim()` lets an
// admission path free pool blocks on demand. `manager` must outlive the cache.
class PagedRadixCache {
public:
    // Throws std::invalid_argument for a null manager or non-positive cap.
    PagedRadixCache(BlockManager* manager, int max_blocks);
    // Releases every reference the cache holds.
    ~PagedRadixCache();
    PagedRadixCache(const PagedRadixCache&) = delete;
    PagedRadixCache& operator=(const PagedRadixCache&) = delete;

    // Matched prefix length in tokens (full blocks only); a probe does not
    // touch the LRU or take references.
    int probe(const std::int32_t* tokens, int count) const;
    // Matches, takes one reference per matched block, appends ids in token
    // order, and refreshes their recency (including ancestors).
    int take(const std::int32_t* tokens, int count, std::vector<int>* blocks);
    // Caches the full blocks of the first `count` tokens. Existing nodes are
    // refreshed, new nodes retain their block, then leaves are evicted down to
    // `max_blocks` (preferring leaves with only the cache's reference).
    void insert(const std::int32_t* tokens, int count,
                const std::vector<int>& block_ids);
    // Same match and references as take(), then installs the matched prefix
    // into `table` (replacing its contents) via BlockTable::adopt_prefix. The
    // table must come from this cache's manager. A miss clears the table and
    // returns 0; on a throw the references taken are released and the table is
    // left as it was before the call.
    int take_into(const std::int32_t* tokens, int count, BlockTable* table);
    // Drops unpinned leaves until `blocks` pool blocks are freed or no
    // unpinned leaf remains; returns the number of pool blocks freed. Pinned
    // leaves are skipped because dropping the cache reference would not return
    // their block to the manager.
    int reclaim(int blocks);

    std::size_t cached_blocks() const { return index_.size(); }
    std::size_t evictions() const { return evictions_; }

private:
    struct Node {
        int block = -1;
        std::uint64_t key = 0;
        Node* parent = nullptr;
        std::vector<std::unique_ptr<Node>> children;
        std::uint64_t last_use = 0;
    };

    using Leaf = std::pair<std::uint64_t, Node*>;
    using LeafSet = std::set<Leaf>;
    using LeafIt = LeafSet::iterator;

    std::size_t collect_matches(const std::int32_t* tokens, int count,
                                std::uint64_t now, std::vector<int>* blocks);
    void touch(Node* node, std::uint64_t now);
    LeafIt unpinned_leaf();
    LeafIt release_leaf(LeafIt victim);
    void evict_one();
    void release_subtree(Node* node);

    BlockManager* manager_;
    std::size_t max_blocks_;
    std::uint64_t tick_ = 0;
    std::size_t evictions_ = 0;
    Node root_;
    std::unordered_map<std::uint64_t, Node*> index_;
    // Leaf nodes ordered by recency, so eviction never scans the whole index.
    LeafSet leaves_;
};
}  // namespace instinct::scheduler
