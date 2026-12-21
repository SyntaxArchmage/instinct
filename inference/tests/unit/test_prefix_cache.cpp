#include "scheduler/prefix_cache.h"

#include "scheduler_fixture.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::scheduler::BlockManager;
using instinct::scheduler::BlockPrefixCache;
using instinct::scheduler::BlockTable;

namespace {
using instinct::test::expect_invalid_argument;
using instinct::test::tokens_from;

// A prompt's full blocks come back as the same KV: the match is a gather list
// into the pool, not a copy.
void check_take_returns_the_cached_blocks() {
    BlockManager manager(4, 32);
    BlockPrefixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(10));  // 2 full blocks + 1 partial tail
    const std::vector<std::int32_t> tokens = tokens_from(10);

    // A miss takes no references: the prompt still owns all three blocks.
    CHECK(cache.probe(tokens.data(), 10) == 0);
    CHECK(manager.free_blocks() == 32 - 3);

    // Caching retains; it never allocates. The partial tail is not cached.
    cache.insert(tokens.data(), 10, prompt.block_ids());
    std::vector<int> blocks;
    CHECK(cache.take(tokens.data(), 10, &blocks) == 2 * 4);
    CHECK(blocks.size() == 2);
    CHECK(blocks[0] == prompt.block_ids()[0]);
    CHECK(blocks[1] == prompt.block_ids()[1]);

    // The take holds its own reference, so clearing the prompt frees only the
    // tail it alone held.
    prompt.clear();
    CHECK(manager.free_blocks() == 32 - 2);
    for (int block : blocks) manager.release(block);
    CHECK(manager.free_blocks() == 32 - 2);
}

// The tail block is whatever the writing sequence still owns; a whole-block
// prefix must never include it.
void check_partial_tail_is_not_cached() {
    BlockManager manager(4, 16);
    BlockPrefixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(6));  // 1 full block + 1 partial
    const std::vector<std::int32_t> tokens = tokens_from(6);
    cache.insert(tokens.data(), 6, prompt.block_ids());
    CHECK(cache.probe(tokens.data(), 6) == 4);
}

// Inserting a prefix the cache already holds must not take a second reference:
// a duplicate prompt would otherwise pin the block for the cache's lifetime.
void check_repeated_insert_keeps_one_reference() {
    BlockManager manager(4, 16);
    BlockPrefixCache cache(&manager, 8);
    const std::vector<std::int32_t> tokens = tokens_from(8);
    BlockTable first(&manager);
    CHECK(first.append(8));
    cache.insert(tokens.data(), 8, first.block_ids());
    first.clear();
    // Only the cache holds the two blocks now.
    CHECK(manager.free_blocks() == 16 - 2);

    BlockTable second(&manager);
    CHECK(second.append(8));
    CHECK(manager.free_blocks() == 16 - 4);
    const int free_before = manager.free_blocks();
    cache.insert(tokens.data(), 8, second.block_ids());
    CHECK(manager.free_blocks() == free_before);  // no new reference taken
}

// A miss at one block stops the chain: a later block cannot match a shorter
// prompt just because its hash happens to exist.
void check_probe_stops_at_the_first_miss() {
    BlockManager manager(4, 16);
    BlockPrefixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(8));
    const std::vector<std::int32_t> tokens = tokens_from(8);
    // Cache only the second block, by handing a table that starts at token 4.
    const std::vector<int> second_only{prompt.block_ids()[1]};
    cache.insert(tokens.data() + 4, 4, second_only);
    // The full prompt misses at its first block and stops there.
    CHECK(cache.probe(tokens.data(), 8) == 0);
    CHECK(cache.probe(tokens.data() + 4, 4) == 4);
}

// The cap is on blocks, and eviction drops this cache's reference, not the
// sequence's.
void check_eviction_drops_only_the_cache_reference() {
    BlockManager manager(4, 16);
    BlockPrefixCache cache(&manager, 1);
    BlockTable first(&manager);
    CHECK(first.append(4));
    BlockTable second(&manager);
    CHECK(second.append(4));
    const std::vector<std::int32_t> tokens = tokens_from(8);

    cache.insert(tokens.data(), 4, first.block_ids());
    CHECK(cache.probe(tokens.data(), 4) == 4);
    cache.insert(tokens.data() + 4, 4, second.block_ids());
    // Both tables still hold their blocks; only the cache's first reference is
    // gone, so nothing returns to the pool.
    CHECK(manager.free_blocks() == 16 - 2);
    CHECK(cache.probe(tokens.data(), 4) == 0);
    CHECK(cache.probe(tokens.data() + 4, 4) == 4);

    // Dropping the tables leaves exactly the one cached block alive.
    first.clear();
    second.clear();
    CHECK(manager.free_blocks() == 16 - 1);
}

// Destroying the cache must not leak its references into the pool.
void check_destruction_releases_every_reference() {
    BlockManager manager(4, 8);
    const std::vector<std::int32_t> tokens = tokens_from(8);
    {
        BlockTable prompt(&manager);
        CHECK(prompt.append(8));
        {
            BlockPrefixCache cache(&manager, 8);
            cache.insert(tokens.data(), 8, prompt.block_ids());
            CHECK(manager.free_blocks() == 6);  // both blocks still allocated
        }
        // The cache let go; the table still owns both.
        CHECK(manager.free_blocks() == 6);
    }
    CHECK(manager.free_blocks() == 8);
}

// Probing is a measurement: it must not make the entry look used, or an
// admission decision would silently reorder the LRU.
void check_probe_does_not_touch_the_lru() {
    BlockManager manager(4, 16);
    BlockPrefixCache cache(&manager, 1);  // one block: the LRU decides the eviction
    BlockTable first(&manager);
    CHECK(first.append(4));
    BlockTable second(&manager);
    CHECK(second.append(4));
    const std::vector<std::int32_t> tokens = tokens_from(8);

    cache.insert(tokens.data(), 4, first.block_ids());
    cache.insert(tokens.data() + 4, 4, second.block_ids());  // evicts first
    CHECK(cache.probe(tokens.data() + 4, 4) == 4);

    // A probe of the surviving entry must not refresh it: the next insert still
    // evicts it rather than keeping it.
    BlockTable third(&manager);
    CHECK(third.append(4));
    const std::vector<std::int32_t> other{9, 9, 9, 9};
    cache.insert(other.data(), 4, third.block_ids());
    CHECK(cache.probe(tokens.data() + 4, 4) == 0);
    CHECK(cache.probe(other.data(), 4) == 4);
}

// Repeated blocks, including all-zero blocks, must map to distinct keys at each
// depth instead of aliasing one cache entry.
void check_repeated_blocks_are_distinct() {
    BlockManager manager(4, 16);
    BlockPrefixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(8));
    const std::vector<std::int32_t> zero(8, 0);
    cache.insert(zero.data(), 8, prompt.block_ids());
    std::vector<int> blocks;
    CHECK(cache.take(zero.data(), 8, &blocks) == 8);
    CHECK(blocks.size() == 2);
    CHECK(blocks[0] != blocks[1]);
    for (int block : blocks) manager.release(block);
}

void check_argument_errors() {
    BlockManager manager(4, 8);
    expect_invalid_argument([&] { BlockPrefixCache bad(nullptr, 4); },
                            "a cache without a manager");
    expect_invalid_argument([&] { BlockPrefixCache bad(&manager, 0); },
                            "a zero block cap");
    BlockPrefixCache cache(&manager, 4);
    const std::vector<std::int32_t> tokens = tokens_from(4);
    expect_invalid_argument([&] { cache.probe(nullptr, 4); },
                            "a null token buffer");
    expect_invalid_argument([&] { cache.take(tokens.data(), 4, nullptr); },
                            "take without a block list");
    expect_invalid_argument([&] { cache.insert(tokens.data(), 4, {}); },
                            "missing block ids");
}
}  // namespace

int main() {
    try {
        check_take_returns_the_cached_blocks();
        check_partial_tail_is_not_cached();
        check_repeated_insert_keeps_one_reference();
        check_probe_stops_at_the_first_miss();
        check_eviction_drops_only_the_cache_reference();
        check_probe_does_not_touch_the_lru();
        check_repeated_blocks_are_distinct();
        check_destruction_releases_every_reference();
        check_argument_errors();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "prefix cache tests passed\n";
    return 0;
}