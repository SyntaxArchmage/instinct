#include "scheduler/prefix_cache.h"

#include "detail.h"

namespace instinct::scheduler {
namespace {
using detail::require;

// FNV-1a over tokens. The chain starts from 0 because only block boundaries
// are keys, not the whole prompt.
constexpr std::uint64_t kPrime = 1099511628211ull;

// Calls `on_block(key, block_index)` at each full-block boundary, in order, and
// stops as soon as it returns false. Returns the number of blocks it walked --
// the matched length in blocks, so no caller has to track it a second time. One
// walk, so probing, taking and inserting cannot disagree about a key.
template <typename OnBlock>
std::size_t walk_blocks(const BlockManager& manager, const std::int32_t* tokens,
                        int count, OnBlock&& on_block) {
    const auto block_tokens = static_cast<std::size_t>(manager.block_tokens());
    const auto whole = static_cast<std::size_t>(manager.full_blocks(count));
    std::uint64_t hash = 0;
    for (std::size_t block = 0; block < whole; ++block) {
        const std::size_t begin = block * block_tokens;
        for (std::size_t token = begin; token < begin + block_tokens; ++token) {
            hash ^= static_cast<std::uint64_t>(
                static_cast<std::uint32_t>(tokens[token]));
            hash *= kPrime;
        }
        if (!on_block(hash, block)) return block;
    }
    return whole;
}

// The matched length in tokens for a walk that covered `blocks` full blocks.
int matched_tokens(const BlockManager& manager, std::size_t blocks) {
    return static_cast<int>(blocks) * manager.block_tokens();
}
}  // namespace

BlockPrefixCache::BlockPrefixCache(BlockManager* manager, int max_blocks)
    : manager_(manager), max_blocks_(static_cast<std::size_t>(max_blocks)) {
    require(manager != nullptr, "scheduler: BlockPrefixCache needs a manager");
    require(max_blocks > 0, "scheduler: max_blocks must be positive");
    // The cap bounds the map, so reserving it once keeps an insert from
    // rehashing mid-walk.
    entries_.reserve(max_blocks_);
}

BlockPrefixCache::~BlockPrefixCache() {
    for (const Node& node : order_) manager_->release(node.second);
}

int BlockPrefixCache::probe(const std::int32_t* tokens, int count) const {
    require(tokens != nullptr && count > 0,
            "scheduler: prefix probe needs a token buffer");
    const std::size_t blocks =
        walk_blocks(*manager_, tokens, count,
                    [&](std::uint64_t key, std::size_t) {
                        return entries_.find(key) != entries_.end();
                    });
    return matched_tokens(*manager_, blocks);
}

int BlockPrefixCache::take(const std::int32_t* tokens, int count,
                           std::vector<int>* blocks) {
    require(tokens != nullptr && count > 0 && blocks != nullptr,
            "scheduler: prefix take needs a token buffer and block list");
    const std::size_t matched =
        walk_blocks(*manager_, tokens, count,
                    [&](std::uint64_t key, std::size_t) {
                        const auto found = entries_.find(key);
                        if (found == entries_.end()) return false;
                        const int id = found->second->second;
                        manager_->retain(id);
                        blocks->push_back(id);
                        touch(found->second);
                        return true;
                    });
    return matched_tokens(*manager_, matched);
}

void BlockPrefixCache::insert(const std::int32_t* tokens, int count,
                              const std::vector<int>& block_ids) {
    require(tokens != nullptr && count > 0,
            "scheduler: prefix insert needs a token buffer");
    // A full block of the prefix must exist in the owner's table: the caller
    // hands over blocks, never a token range to look them up by.
    require(block_ids.size() >=
                static_cast<std::size_t>(manager_->full_blocks(count)),
            "scheduler: prefix insert is missing block ids");
    walk_blocks(*manager_, tokens, count,
                [&](std::uint64_t key, std::size_t block) {
                    const auto found = entries_.find(key);
                    if (found != entries_.end()) {
                        // Already cached for these exact tokens; the caller
                        // keeps its own reference and the cached block is
                        // simply reused.
                        touch(found->second);
                        return true;
                    }
                    // The cache takes its own reference; the owner keeps its
                    // table intact.
                    const int id = block_ids[block];
                    manager_->retain(id);
                    order_.emplace_back(key, id);
                    entries_.emplace(key, std::prev(order_.end()));
                    return true;
                });
    evict();
}

void BlockPrefixCache::evict() {
    while (entries_.size() > max_blocks_) {
        const Node& oldest = order_.front();
        manager_->release(oldest.second);
        entries_.erase(oldest.first);
        order_.pop_front();
    }
}
}  // namespace instinct::scheduler