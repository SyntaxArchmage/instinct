#include "scheduler/radix_block_cache.h"

#include "scheduler_fixture.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::scheduler::BlockManager;
using instinct::scheduler::BlockTable;
using instinct::scheduler::PagedRadixCache;

namespace {
using instinct::test::expect_invalid_argument;
using instinct::test::tokens_from;


// A matched prefix is a gather list into the pool and the cache's own
// reference keeps the blocks alive until take() callers release theirs.
void check_take_returns_the_cached_blocks() {
    BlockManager manager(4, 32);
    PagedRadixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(10));  // 2 full blocks + partial tail
    const std::vector<std::int32_t> tokens = tokens_from(10);

    CHECK(cache.probe(tokens.data(), 10) == 0);
    CHECK(manager.free_blocks() == 32 - 3);
    cache.insert(tokens.data(), 10, prompt.block_ids());
    CHECK(cache.cached_blocks() == 2);

    std::vector<int> blocks;
    CHECK(cache.take(tokens.data(), 10, &blocks) == 8);
    const std::vector<int> expected_blocks{prompt.block_ids()[0],
                                           prompt.block_ids()[1]};
    CHECK(blocks == expected_blocks);

    prompt.clear();
    CHECK(manager.free_blocks() == 32 - 2);  // cache + take references
    for (int block : blocks) manager.release(block);
    CHECK(manager.free_blocks() == 32 - 2);
}

// Radix eviction drops leaves first: evicting a suffix must leave the shared
// prefix cached, even when the prefix was touched before another root entry.
void check_eviction_keeps_a_shared_prefix() {
    BlockManager manager(4, 32);
    PagedRadixCache cache(&manager, 2);
    BlockTable eight(&manager);
    CHECK(eight.append(8));
    const std::vector<std::int32_t> tokens = tokens_from(8);
    cache.insert(tokens.data(), 8, eight.block_ids());  // A -> B

    BlockTable four(&manager);
    CHECK(four.append(4));
    const std::vector<std::int32_t> other{9, 9, 9, 9};
    cache.insert(other.data(), 4, four.block_ids());    // C, evicts leaf B
    CHECK(cache.evictions() == 1);
    CHECK(cache.cached_blocks() == 2);
    CHECK(cache.probe(tokens.data(), 8) == 4);           // A survives
    CHECK(cache.probe(other.data(), 4) == 4);            // C survives

    // A live table's references are never dropped by cache eviction.
    CHECK(manager.free_blocks() == 32 - 3);
    eight.clear();
    four.clear();
    CHECK(manager.free_blocks() == 32 - 2);  // only the cache's A and C
}

void check_take_refreshes_the_lru() {
    BlockManager manager(4, 32);
    PagedRadixCache cache(&manager, 2);
    BlockTable first(&manager);
    CHECK(first.append(4));
    BlockTable second(&manager);
    CHECK(second.append(4));
    BlockTable third(&manager);
    CHECK(third.append(4));
    const std::vector<std::int32_t> tokens = tokens_from(8);
    cache.insert(tokens.data(), 4, first.block_ids());
    cache.insert(tokens.data() + 4, 4, second.block_ids());
    std::vector<int> hit;
    CHECK(cache.take(tokens.data(), 4, &hit) == 4);
    for (int block : hit) manager.release(block);

    const std::vector<std::int32_t> other{9, 9, 9, 9};
    cache.insert(other.data(), 4, third.block_ids());
    CHECK(cache.probe(tokens.data(), 4) == 4);
    CHECK(cache.probe(tokens.data() + 4, 4) == 0);
    CHECK(cache.probe(other.data(), 4) == 4);
    first.clear();
    second.clear();
    third.clear();
    CHECK(manager.free_blocks() == 32 - 2);
}

void check_probe_does_not_touch_the_lru() {
    BlockManager manager(4, 16);
    PagedRadixCache cache(&manager, 2);
    BlockTable first(&manager);
    CHECK(first.append(4));
    BlockTable second(&manager);
    CHECK(second.append(4));
    const std::vector<std::int32_t> tokens = tokens_from(8);
    cache.insert(tokens.data(), 4, first.block_ids());
    cache.insert(tokens.data() + 4, 4, second.block_ids());
    CHECK(cache.probe(tokens.data(), 4) == 4);

    BlockTable third(&manager);
    CHECK(third.append(4));
    const std::vector<std::int32_t> other{9, 9, 9, 9};
    cache.insert(other.data(), 4, third.block_ids());
    CHECK(cache.probe(tokens.data(), 4) == 0);
    CHECK(cache.probe(other.data(), 4) == 4);
    first.clear();
    second.clear();
    third.clear();
    CHECK(manager.free_blocks() == 16 - 2);
}

void check_repeated_insert_keeps_one_reference() {
    BlockManager manager(4, 16);
    PagedRadixCache cache(&manager, 8);
    const std::vector<std::int32_t> tokens = tokens_from(8);
    BlockTable first(&manager);
    CHECK(first.append(8));
    cache.insert(tokens.data(), 8, first.block_ids());
    first.clear();
    CHECK(manager.free_blocks() == 16 - 2);

    BlockTable second(&manager);
    CHECK(second.append(8));
    const int free_before = manager.free_blocks();
    cache.insert(tokens.data(), 8, second.block_ids());
    CHECK(manager.free_blocks() == free_before);
    CHECK(cache.cached_blocks() == 2);
}

void check_probe_stops_at_the_first_miss() {
    BlockManager manager(4, 16);
    PagedRadixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(8));
    const std::vector<std::int32_t> tokens = tokens_from(8);
    const std::vector<int> second_only{prompt.block_ids()[1]};
    cache.insert(tokens.data() + 4, 4, second_only);
    CHECK(cache.probe(tokens.data(), 8) == 0);
    CHECK(cache.probe(tokens.data() + 4, 4) == 4);
}


// Every full block is a separate key, including an all-zero block whose hash
// state would otherwise collapse to the same value at each depth.
void check_repeated_blocks_keep_distinct_keys() {
    BlockManager manager(4, 16);
    PagedRadixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(8));
    const std::vector<std::int32_t> zero(8, 0);
    cache.insert(zero.data(), 8, prompt.block_ids());
    CHECK(cache.cached_blocks() == 2);
    std::vector<int> blocks;
    CHECK(cache.take(zero.data(), 8, &blocks) == 8);
    const std::vector<int> expected{prompt.block_ids()[0], prompt.block_ids()[1]};
    CHECK(blocks == expected);
    for (int block : blocks) manager.release(block);

    const std::vector<std::int32_t> repeated{7, 7, 7, 7, 7, 7, 7, 7};
    cache.insert(repeated.data(), 8, prompt.block_ids());
    CHECK(cache.cached_blocks() == 4);
}

// A chain longer than the cap drops its tail first and keeps the rooted prefix.
void check_chain_longer_than_cap_evicts_leaves() {
    BlockManager manager(4, 32);
    PagedRadixCache cache(&manager, 2);
    BlockTable prompt(&manager);
    CHECK(prompt.append(16));  // 4 full blocks
    const std::vector<std::int32_t> tokens = tokens_from(16);
    cache.insert(tokens.data(), 16, prompt.block_ids());
    CHECK(cache.cached_blocks() == 2);
    CHECK(cache.evictions() == 2);
    CHECK(cache.probe(tokens.data(), 16) == 8);
    prompt.clear();
    CHECK(manager.free_blocks() == 32 - 2);
}

// A partial hit stops at the first missing block even when later blocks exist.
void check_match_stops_after_a_partial_hit() {
    BlockManager manager(4, 16);
    PagedRadixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(8));
    const std::vector<std::int32_t> tokens = tokens_from(8);
    std::vector<int> first{prompt.block_ids()[0]};
    cache.insert(tokens.data(), 4, first);
    std::vector<int> second{prompt.block_ids()[1]};
    cache.insert(tokens.data() + 4, 4, second);
    CHECK(cache.probe(tokens.data(), 8) == 4);
    std::vector<int> blocks;
    CHECK(cache.take(tokens.data(), 8, &blocks) == 4);
    CHECK(blocks.size() == 1);
    for (int block : blocks) manager.release(block);
}


// A leaf a live table still holds is pinned: cap eviction prefers an unpinned
// leaf even when the pinned one is older, so a cold entry frees pool space.
void check_eviction_prefers_unpinned_leaves() {
    BlockManager manager(4, 16);
    PagedRadixCache cache(&manager, 2);
    BlockTable pinned(&manager);
    CHECK(pinned.append(4));
    const std::vector<std::int32_t> a{1, 2, 3, 4};
    cache.insert(a.data(), 4, pinned.block_ids());

    BlockTable cold(&manager);
    CHECK(cold.append(4));
    const std::vector<std::int32_t> b{5, 6, 7, 8};
    cache.insert(b.data(), 4, cold.block_ids());
    cold.clear();  // B is now held only by the cache

    BlockTable third(&manager);
    CHECK(third.append(4));
    const std::vector<std::int32_t> c{9, 10, 11, 12};
    cache.insert(c.data(), 4, third.block_ids());
    CHECK(cache.evictions() == 1);
    CHECK(cache.cached_blocks() == 2);
    CHECK(cache.probe(a.data(), 4) == 4);  // older but pinned, survives
    CHECK(cache.probe(b.data(), 4) == 0);  // newer unpinned leaf was evicted
    CHECK(cache.probe(c.data(), 4) == 4);
    CHECK(manager.free_blocks() == 16 - 2);  // A (pinned table) + C

    pinned.clear();
    third.clear();
    CHECK(manager.free_blocks() == 16 - 2);  // cache still holds A and C
}

// When every leaf is pinned, cap eviction still drops the cache reference
// (the live table keeps the block) instead of spinning over the cap.
void check_cap_evicts_pinned_leaf_as_a_fallback() {
    BlockManager manager(4, 8);
    PagedRadixCache cache(&manager, 1);
    BlockTable first(&manager);
    CHECK(first.append(4));
    const std::vector<std::int32_t> a{1, 2, 3, 4};
    cache.insert(a.data(), 4, first.block_ids());
    BlockTable second(&manager);
    CHECK(second.append(4));
    const std::vector<std::int32_t> b{5, 6, 7, 8};
    cache.insert(b.data(), 4, second.block_ids());
    CHECK(cache.evictions() == 1);
    CHECK(cache.cached_blocks() == 1);
    CHECK(cache.probe(a.data(), 4) == 0);
    CHECK(cache.probe(b.data(), 4) == 4);
    CHECK(manager.free_blocks() == 8 - 2);  // both live tables hold blocks
    CHECK(manager.refcount(first.block_ids()[0]) == 1);
    CHECK(manager.refcount(second.block_ids()[0]) == 2);  // table + cache
}

// Admission-side reclaim frees only unpinned leaves; once a table lets go the
// same block becomes reclaimable on the next call.
void check_reclaim_frees_only_unpinned_leaves() {
    BlockManager manager(4, 16);
    PagedRadixCache cache(&manager, 8);
    BlockTable pinned(&manager);
    CHECK(pinned.append(4));
    const std::vector<std::int32_t> a{1, 2, 3, 4};
    cache.insert(a.data(), 4, pinned.block_ids());

    BlockTable cold(&manager);
    CHECK(cold.append(4));
    const std::vector<std::int32_t> b{5, 6, 7, 8};
    cache.insert(b.data(), 4, cold.block_ids());
    cold.clear();
    CHECK(manager.free_blocks() == 16 - 2);

    CHECK(cache.reclaim(0) == 0);
    CHECK(cache.reclaim(1) == 1);
    CHECK(cache.cached_blocks() == 1);
    CHECK(cache.probe(a.data(), 4) == 4);
    CHECK(cache.probe(b.data(), 4) == 0);
    CHECK(manager.free_blocks() == 16 - 1);
    CHECK(cache.reclaim(1) == 0);  // only A remains and it is pinned
    CHECK(cache.cached_blocks() == 1);
    CHECK(cache.evictions() == 1);

    pinned.clear();
    CHECK(cache.reclaim(1) == 1);
    CHECK(cache.cached_blocks() == 0);
    CHECK(manager.free_blocks() == 16);
    CHECK(cache.evictions() == 2);
}

// take_into installs the matched blocks into a table in one step, replacing
// the table's reservation, and a miss leaves an empty table.
void check_take_into_adopts_into_a_table() {
    BlockManager manager(4, 16);
    PagedRadixCache cache(&manager, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(10));  // 2 full blocks + partial tail
    const std::vector<std::int32_t> tokens = tokens_from(10);
    cache.insert(tokens.data(), 10, prompt.block_ids());

    BlockTable target(&manager);
    CHECK(target.append(12));  // 3 reserved blocks, replaced by the hit
    CHECK(cache.take_into(tokens.data(), 10, &target) == 8);
    CHECK(target.length() == 8);
    CHECK(target.blocks() == 2);
    const std::vector<int> expected{prompt.block_ids()[0],
                                    prompt.block_ids()[1]};
    CHECK(target.block_ids() == expected);
    CHECK(manager.free_blocks() == 16 - 3);  // prompt's tail + 2 shared blocks

    prompt.clear();
    CHECK(manager.free_blocks() == 16 - 2);  // tail freed; target + cache hold
    target.clear();
    CHECK(manager.free_blocks() == 16 - 2);  // only cache holds the 2 blocks

    CHECK(target.append(4));
    const std::vector<std::int32_t> miss{99, 98, 97, 96};
    CHECK(cache.take_into(miss.data(), 4, &target) == 0);
    CHECK(target.length() == 0);
    CHECK(target.blocks() == 0);
    CHECK(manager.free_blocks() == 16 - 2);

    BlockManager other(4, 4);
    BlockTable foreign(&other);
    expect_invalid_argument(
        [&] { cache.take_into(tokens.data(), 4, &foreign); },
        "take_into with another pool's table");
    CHECK(foreign.blocks() == 0);
    expect_invalid_argument([&] { cache.take_into(tokens.data(), 4, nullptr); },
                            "take_into without a table");
}

void check_destruction_releases_every_reference() {
    BlockManager manager(4, 8);
    const std::vector<std::int32_t> tokens = tokens_from(8);
    {
        BlockTable prompt(&manager);
        CHECK(prompt.append(8));
        {
            PagedRadixCache cache(&manager, 8);
            cache.insert(tokens.data(), 8, prompt.block_ids());
            CHECK(manager.free_blocks() == 6);
        }
        CHECK(manager.free_blocks() == 6);
    }
    CHECK(manager.free_blocks() == 8);
}

void check_argument_errors() {
    BlockManager manager(4, 8);
    expect_invalid_argument([&] { PagedRadixCache bad(nullptr, 4); },
                            "a cache without a manager");
    expect_invalid_argument([&] { PagedRadixCache bad(&manager, 0); },
                            "a zero block cap");
    PagedRadixCache cache(&manager, 4);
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
        check_eviction_keeps_a_shared_prefix();
        check_take_refreshes_the_lru();
        check_probe_does_not_touch_the_lru();
        check_repeated_insert_keeps_one_reference();
        check_probe_stops_at_the_first_miss();
        check_repeated_blocks_keep_distinct_keys();
        check_chain_longer_than_cap_evicts_leaves();
        check_match_stops_after_a_partial_hit();
        check_eviction_prefers_unpinned_leaves();
        check_cap_evicts_pinned_leaf_as_a_fallback();
        check_reclaim_frees_only_unpinned_leaves();
        check_take_into_adopts_into_a_table();
        check_destruction_releases_every_reference();
        check_argument_errors();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "radix block cache tests passed\n";
    return 0;
}
