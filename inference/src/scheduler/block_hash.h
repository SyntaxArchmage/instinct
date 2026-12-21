#pragma once

#include "scheduler/kv_blocks.h"

#include <cstddef>
#include <cstdint>

// Internal to src/scheduler: the shared full-block token-hash key walk used by
// BlockPrefixCache and PagedRadixCache, so both cache types agree on keys.
namespace instinct::scheduler::detail {

// FNV-1a over tokens, seeded with the standard offset basis. Each block also
// mixes its depth, so identical all-zero blocks cannot collapse onto one key.
constexpr std::uint64_t kBlockHashPrime = 1099511628211ull;
constexpr std::uint64_t kBlockHashOffset = 14695981039346656037ull;

// Calls `on_block(key, block_index)` at each full-block boundary in order and
// stops when it returns false. Returns the number of blocks walked.
template <typename OnBlock>
std::size_t walk_blocks(const BlockManager& manager, const std::int32_t* tokens,
                        int count, OnBlock&& on_block) {
    const auto block_tokens = static_cast<std::size_t>(manager.block_tokens());
    const auto whole = static_cast<std::size_t>(manager.full_blocks(count));
    std::uint64_t hash = kBlockHashOffset;
    for (std::size_t block = 0; block < whole; ++block) {
        const std::size_t begin = block * block_tokens;
        for (std::size_t token = begin; token < begin + block_tokens; ++token) {
            hash ^= static_cast<std::uint64_t>(
                static_cast<std::uint32_t>(tokens[token]));
            hash *= kBlockHashPrime;
        }
        hash ^= static_cast<std::uint64_t>(block);
        hash *= kBlockHashPrime;
        if (!on_block(hash, block)) return block;
    }
    return whole;
}

inline int matched_tokens(const BlockManager& manager, std::size_t blocks) {
    return static_cast<int>(blocks) * manager.block_tokens();
}

}  // namespace instinct::scheduler::detail
