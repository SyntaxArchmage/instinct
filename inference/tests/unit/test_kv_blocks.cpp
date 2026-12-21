#include "scheduler/kv_blocks.h"

#include "scheduler_fixture.h"

#include <iostream>
#include <stdexcept>
#include <vector>

using instinct::scheduler::BlockManager;
using instinct::scheduler::BlockTable;

namespace {
using instinct::test::expect_invalid_argument;

// The tail block is the one a sequence is still writing into; sharing it would
// let two sequences clobber the same tokens.
void check_prefix_sharing() {
    BlockManager manager(4, 16);
    {
        BlockTable prompt(&manager);
        CHECK(prompt.append(6));  // 4 + 2: one full block, one tail
        CHECK(prompt.blocks() == 2);
        CHECK(manager.free_blocks() == 14);

        BlockTable sample(&manager);
        CHECK(sample.share_prefix(prompt));
        CHECK(sample.length() == 6);
        // The full block is shared, the tail is a private one.
        CHECK(sample.blocks() == 2);
        CHECK(sample.block_ids()[0] == prompt.block_ids()[0]);
        CHECK(sample.block_ids()[1] != prompt.block_ids()[1]);
        CHECK(manager.free_blocks() == 13);

        // Writing into the copy must not disturb the prompt's tail, and the
        // shared block keeps its count until both tables let go.
        CHECK(sample.append(2));
        CHECK(sample.length() == 8);
        CHECK(sample.blocks() == 2);  // the copy filled up
        CHECK(prompt.length() == 6);

        BlockTable second(&manager);
        CHECK(second.share_prefix(prompt));
        CHECK(manager.free_blocks() == 12);
    }
    CHECK(manager.free_blocks() == 16);
}

// A block-aligned prefix shares every block; nothing is copied.
void check_aligned_prefix_shares_everything() {
    BlockManager manager(4, 8);
    {
        BlockTable prompt(&manager);
        CHECK(prompt.append(8));
        BlockTable sample(&manager);
        CHECK(sample.share_prefix(prompt));
        CHECK(sample.block_ids() == prompt.block_ids());
        CHECK(manager.free_blocks() == 6);
    }
    CHECK(manager.free_blocks() == 8);
}

// Sharing a prefix drops the blocks the table held before.
void check_sharing_replaces_the_table() {
    BlockManager manager(2, 6);
    {
        BlockTable prompt(&manager);
        CHECK(prompt.append(4));
        BlockTable sample(&manager);
        CHECK(sample.append(4));
        CHECK(manager.free_blocks() == 2);
        CHECK(sample.share_prefix(prompt));  // releases 2, shares 2
        CHECK(sample.length() == 4);
        CHECK(sample.blocks() == 2);
        CHECK(manager.free_blocks() == 4);
    }
    CHECK(manager.free_blocks() == 6);
}

void check_exhaustion_leaves_the_table_unchanged() {
    BlockManager manager(3, 2);
    BlockTable table(&manager);
    CHECK(table.append(3));
    CHECK(table.append(3));
    CHECK(manager.free_blocks() == 0);
    CHECK(!table.append(1));
    CHECK(table.length() == 6);
    CHECK(table.blocks() == 2);

    // A table one block short of its tail cannot complete a share.
    BlockManager tight(3, 4);
    BlockTable source(&tight);
    CHECK(source.append(7));  // 3 blocks, 1 free
    BlockTable target(&tight);
    CHECK(target.append(3));  // takes the last one
    CHECK(tight.free_blocks() == 0);
    CHECK(!target.share_prefix(source));
    CHECK(target.length() == 3);
    CHECK(tight.free_blocks() == 0);
}

void check_retain_release() {
    BlockManager manager(1, 1);
    const int block = manager.allocate();
    CHECK(block >= 0);
    manager.retain(block);
    manager.release(block);
    CHECK(manager.free_blocks() == 0);  // still one reference
    manager.release(block);
    CHECK(manager.free_blocks() == 1);
    expect_invalid_argument([&] { manager.release(block); },
                            "release of a free block");
    expect_invalid_argument([&] { manager.retain(block); },
                            "retain on a free block");
    expect_invalid_argument([&] { manager.release(99); },
                            "release of an out-of-range block");
}


void check_refcount() {
    BlockManager manager(4, 4);
    CHECK(manager.refcount(0) == 0);
    const int block = manager.allocate();
    CHECK(manager.refcount(block) == 1);
    manager.retain(block);
    CHECK(manager.refcount(block) == 2);
    manager.release(block);
    CHECK(manager.refcount(block) == 1);
    manager.release(block);
    CHECK(manager.refcount(block) == 0);
    expect_invalid_argument([&] { manager.refcount(99); },
                            "refcount of an out-of-range block");
}

// A cache take hands the caller one reference per block; adopt_prefix moves
// those references into the table and releases the table's old contents.
void check_adopt_prefix() {
    BlockManager manager(4, 16);
    BlockTable source(&manager);
    CHECK(source.append(8));
    std::vector<int> taken = source.block_ids();
    const std::vector<int> expected = taken;
    for (int block : taken) manager.retain(block);  // what take() gives

    BlockTable target(&manager);
    CHECK(target.append(12));  // blocks to be replaced
    CHECK(manager.free_blocks() == 16 - 5);
    target.adopt_prefix(std::move(taken));
    CHECK(taken.empty());
    CHECK(target.length() == 8);
    CHECK(target.blocks() == 2);
    CHECK(target.block_ids() == expected);
    CHECK(manager.free_blocks() == 16 - 2);  // old blocks released

    CHECK(target.append(3));  // a partial tail after the adopted prefix
    CHECK(target.length() == 11);
    CHECK(target.blocks() == 3);
    CHECK(manager.free_blocks() == 16 - 3);

    source.clear();
    CHECK(manager.free_blocks() == 16 - 3);
    target.clear();
    CHECK(manager.free_blocks() == 16);

    // A miss adopts the empty prefix.
    target.adopt_prefix(std::vector<int>{});
    CHECK(target.length() == 0);
    CHECK(target.blocks() == 0);

    // Invalid input leaves the target and the pool unchanged.
    BlockTable keep(&manager);
    CHECK(keep.append(4));
    const int held = keep.block_ids()[0];
    const int free_before = manager.free_blocks();
    expect_invalid_argument([&] { keep.adopt_prefix(std::vector<int>{99}); },
                            "an out-of-range adopted block");
    CHECK(keep.length() == 4);
    CHECK(keep.blocks() == 1);
    CHECK(manager.free_blocks() == free_before);

    BlockTable free_check(&manager);
    const int free_block = manager.allocate();
    manager.release(free_block);
    expect_invalid_argument(
        [&] { free_check.adopt_prefix(std::vector<int>{free_block}); },
        "adopting a free block");
    CHECK(free_check.length() == 0);
    CHECK(free_check.blocks() == 0);
    CHECK(manager.free_blocks() == free_before);

    // Duplicate ids would make the table release one block twice.
    BlockTable duplicate(&manager);
    const int extra = manager.allocate();
    manager.retain(extra);
    expect_invalid_argument(
        [&] { duplicate.adopt_prefix(std::vector<int>{extra, extra}); },
        "adopting duplicate blocks");
    CHECK(duplicate.length() == 0);
    CHECK(duplicate.blocks() == 0);
    CHECK(manager.refcount(extra) == 2);
    manager.release(extra);
    manager.release(extra);
    CHECK(manager.free_blocks() == free_before);
}

void check_argument_errors() {
    expect_invalid_argument([] { BlockManager bad(0, 4); },
                            "a zero block size");
    BlockManager manager(4, 4);
    BlockTable table(&manager);
    expect_invalid_argument([&] { table.append(-1); }, "a negative append");
    expect_invalid_argument([&] { table.share_prefix(table); },
                            "sharing a prefix with itself");
    BlockManager other(4, 4);
    BlockTable foreign(&other);
    expect_invalid_argument([&] { table.share_prefix(foreign); },
                            "sharing across pools");
    expect_invalid_argument([] { BlockTable orphan(nullptr); },
                            "a table without a manager");
}

// Rollback is what spec-decode rejection and /score rewinds need; a rewind that
// crosses a block boundary must release exactly the blocks it passes.
void check_truncate() {
    BlockManager manager(4, 8);
    BlockTable prompt(&manager);
    CHECK(prompt.append(8));
    BlockTable sample(&manager);
    CHECK(sample.share_prefix(prompt));
    CHECK(prompt.append(6));  // 3 blocks
    CHECK(manager.free_blocks() == 8 - 4);  // prompt 3 + sample 2

    sample.truncate(4);  // back to the block-aligned prefix
    CHECK(sample.length() == 4);
    CHECK(sample.blocks() == 1);
    CHECK(sample.block_ids()[0] == prompt.block_ids()[0]);
    // The block it dropped was shared with the prompt, so the pool keeps it.
    CHECK(manager.free_blocks() == 4);
    CHECK(sample.append(1));  // a new block over the shared one
    CHECK(sample.blocks() == 2);
    CHECK(manager.free_blocks() == 3);
    prompt.truncate(0);
    CHECK(prompt.length() == 0);
    CHECK(prompt.blocks() == 0);
    // The block the sample still holds survives the prompt's rewind.
    CHECK(manager.free_blocks() == 6);
    CHECK(sample.length() == 5);

    expect_invalid_argument([&] { sample.truncate(9); },
                            "truncate past the length");
    expect_invalid_argument([&] { sample.truncate(-1); },
                            "a negative truncate");
}

void check_block_alignment() {
    BlockManager manager(16, 4);
    BlockTable table(&manager);
    CHECK(table.append(1));
    CHECK(table.blocks() == 1);
    CHECK(table.append(15));  // exactly fills the first block
    CHECK(table.blocks() == 1);
    CHECK(table.append(1));
    CHECK(table.blocks() == 2);
    CHECK(!table.append(64));  // only two blocks left
    CHECK(table.length() == 17);
    CHECK(table.blocks() == 2);
}
}  // namespace

int main() {
    try {
        check_prefix_sharing();
        check_aligned_prefix_shares_everything();
        check_sharing_replaces_the_table();
        check_exhaustion_leaves_the_table_unchanged();
        check_retain_release();
        check_refcount();
        check_adopt_prefix();
        check_argument_errors();
        check_truncate();
        check_block_alignment();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "kv block manager tests passed\n";
    return 0;
}