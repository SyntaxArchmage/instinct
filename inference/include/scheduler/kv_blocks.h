#pragma once

#include <cstdint>
#include <vector>

namespace instinct::scheduler {
// Blocks needed to hold `tokens` consecutive tokens at `block_tokens` each; 0
// for none. Free function as well as a method, because a caller that has not
// built the pool yet (sizing it from a context length) needs the same geometry
// -- the rule about a partial tail must live in one place.
int blocks_for(int block_tokens, std::int64_t tokens);

// Fixed-size KV blocks shared by reference count; the allocation unit the
// scheduler will hand to a sequence. A block is immutable once full, so a
// prefix can be shared between sequences. A partial (tail) block belongs to
// exactly one sequence and is never shared.
//
// This is pure bookkeeping: it owns no memory for keys or values and knows
// nothing about a model. The device buffers stay with the model/runtime until
// the scheduler is wired into the server.
//
// A block id is the block's physical slot in the pool (0 .. block_count-1), so
// a table is a gather list into one contiguous pool. Per-block bytes are a
// model property, not this module's; a runtime allocator that later returns
// non-contiguous memory must change the id contract here as well.
class BlockManager {
public:
    // Throws std::invalid_argument when either size is not positive.
    BlockManager(int block_tokens, int block_count);

    int block_tokens() const { return block_tokens_; }
    int free_blocks() const { return static_cast<int>(free_list_.size()); }
    // Blocks needed to hold `tokens` consecutive tokens; 0 for none. The one
    // place the pool's geometry is turned into a count.
    int blocks_for(std::int64_t tokens) const {
        return scheduler::blocks_for(block_tokens_, tokens);
    }
    // Whole blocks `tokens` fills, ignoring the partial tail. Same geometry as
    // blocks_for, from the other side: sharing and indexing only ever cover
    // blocks that are full.
    int full_blocks(std::int64_t tokens) const {
        if (tokens <= 0) return 0;
        return static_cast<int>(tokens / block_tokens_);
    }

    // Allocates one block with a reference count of 1; -1 when the pool is
    // exhausted. Ids stay valid for the manager's lifetime.
    int allocate();

    // Adds / drops one reference. Dropping the last one returns the block to
    // the pool. Out-of-range ids and counts are programming errors.
    void retain(int block);
    void release(int block);
    // Current reference count; 0 for a free block. Out-of-range ids are
    // programming errors. Lets a cache prefer unpinned leaves and lets a caller
    // hand already-owned blocks to a table without a second retain.
    int refcount(int block) const;

private:
    int block_tokens_;
    int block_count_;
    std::vector<int> refcounts_;
    // Free ids as a LIFO stack: a finished sequence's blocks are handed out
    // again next, which keeps the working set small and warm.
    std::vector<int> free_list_;
};

// The blocks one sequence occupies, in token order. Grows as tokens are
// appended, one block at a time, and releases everything it holds on
// destruction -- including blocks shared with other tables.
class BlockTable {
public:
    // `manager` must outlive the table.
    explicit BlockTable(BlockManager* manager);
    ~BlockTable();
    BlockTable(const BlockTable&) = delete;
    BlockTable& operator=(const BlockTable&) = delete;
    // Moving hands the blocks over; the moved-from table owns nothing. Needed
    // only so a table can live inside a movable owner (a sequence).
    BlockTable(BlockTable&& other) noexcept;
    BlockTable& operator=(BlockTable&& other) noexcept;

    // Appends `count` tokens, allocating blocks as needed. On false the table
    // is unchanged: either nothing is available, or the pool ran out partway
    // and the blocks this call took were returned.
    bool append(int count);

    // Makes this table start from `other`'s full blocks. The tail partial
    // block is not shared: this table receives a fresh, empty block there, and
    // copying the tail tokens into it is the caller's job. On false the table
    // is unchanged.
    //
    // This forks a *live* sequence (group sampling, spec branches). A block
    // prefix cache shares with dead, cache-owned blocks located by token hash
    // and evictable by refcount, which is a different type (see design 11).
    bool share_prefix(const BlockTable& other);

    // Installs `blocks` as this table's contents, replacing whatever it held.
    // Every id is one full block in token order, so the prefix length is
    // derived from the list; ids must be distinct. The caller transfers one
    // reference per id: this does not retain, and the caller must not release
    // them after success. Validation and allocation happen before the old
    // blocks are dropped, so a throw leaves the table unchanged and the
    // references with the caller. The rvalue overload steals the vector (it is
    // empty on success, and still holds the ids on a throw).
    void adopt_prefix(const std::vector<int>& blocks);
    void adopt_prefix(std::vector<int>&& blocks);

    // Releases every block and resets the length: what a finished sequence or
    // a table about to be reforked needs. The destructor does the same.
    void clear();

    // Rewinds to `length` tokens, releasing the blocks past it. `length` may
    // not exceed the current length. A block still full after the rewind stays
    // shared; one that becomes partial is kept by this table alone.
    void truncate(int length);

    int length() const { return length_; }
    int blocks() const { return static_cast<int>(blocks_.size()); }
    // The pool this table's ids index; also identifies the table's ownership.
    BlockManager* pool() const { return manager_; }
    // Blocks in token order; the last entry is the one being written when
    // length() is not a multiple of the block size.
    const std::vector<int>& block_ids() const { return blocks_; }

private:
    BlockManager* manager_;
    std::vector<int> blocks_;
    int length_ = 0;
};
}  // namespace instinct::scheduler