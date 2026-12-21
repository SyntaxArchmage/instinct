#include "scheduler/kv_blocks.h"

#include "detail.h"

#include <algorithm>
#include <utility>

namespace instinct::scheduler {
namespace {
using detail::require;
}  // namespace

int blocks_for(int block_tokens, std::int64_t tokens) {
    if (tokens <= 0 || block_tokens <= 0) return 0;
    return static_cast<int>((tokens + block_tokens - 1) / block_tokens);
}

BlockManager::BlockManager(int block_tokens, int block_count)
    : block_tokens_(block_tokens), block_count_(block_count) {
    require(block_tokens > 0, "scheduler: block_tokens must be positive");
    require(block_count > 0, "scheduler: block_count must be positive");
    refcounts_.assign(static_cast<std::size_t>(block_count), 0);
    free_list_.reserve(static_cast<std::size_t>(block_count));
    for (int id = block_count - 1; id >= 0; --id) free_list_.push_back(id);
}

int BlockManager::allocate() {
    if (free_list_.empty()) return -1;
    const int id = free_list_.back();
    free_list_.pop_back();
    refcounts_[static_cast<std::size_t>(id)] = 1;
    return id;
}

void BlockManager::retain(int block) {
    require(block >= 0 && block < block_count_, "scheduler: block id out of range");
    require(refcounts_[static_cast<std::size_t>(block)] > 0,
            "scheduler: retain on a free block");
    ++refcounts_[static_cast<std::size_t>(block)];
}

void BlockManager::release(int block) {
    require(block >= 0 && block < block_count_, "scheduler: block id out of range");
    int& count = refcounts_[static_cast<std::size_t>(block)];
    require(count > 0, "scheduler: release of a free block");
    if (--count == 0) free_list_.push_back(block);
}

int BlockManager::refcount(int block) const {
    require(block >= 0 && block < block_count_, "scheduler: block id out of range");
    return refcounts_[static_cast<std::size_t>(block)];
}

BlockTable::BlockTable(BlockManager* manager) : manager_(manager) {
    require(manager != nullptr, "scheduler: BlockTable needs a manager");
}

BlockTable::~BlockTable() { clear(); }

BlockTable::BlockTable(BlockTable&& other) noexcept
    : manager_(other.manager_), blocks_(std::move(other.blocks_)),
      length_(other.length_) {
    other.manager_ = nullptr;
    other.length_ = 0;
}

BlockTable& BlockTable::operator=(BlockTable&& other) noexcept {
    if (this == &other) return *this;
    clear();
    manager_ = other.manager_;
    blocks_ = std::move(other.blocks_);
    length_ = other.length_;
    other.manager_ = nullptr;
    other.length_ = 0;
    return *this;
}

bool BlockTable::append(int count) {
    require(count >= 0, "scheduler: token count must be non-negative");
    if (count == 0) return true;
    const int length = length_ + count;
    const int want = manager_->blocks_for(length);
    const int added = want - static_cast<int>(blocks_.size());
    if (added <= 0) {
        length_ = length;
        return true;
    }
    if (manager_->free_blocks() < added) return false;
    // Reserve first: a bad_alloc mid-append would otherwise leave ids held by
    // a table that never records them.
    blocks_.reserve(static_cast<std::size_t>(want));
    for (int i = 0; i < added; ++i) blocks_.push_back(manager_->allocate());
    length_ = length;
    return true;
}

bool BlockTable::share_prefix(const BlockTable& other) {
    require(&other != this, "scheduler: cannot share a prefix with itself");
    require(other.manager_ == manager_, "scheduler: prefix from another pool");
    const int block_tokens = manager_->block_tokens();
    const int whole = manager_->full_blocks(other.length_);
    const bool tail_in_use = other.length_ % block_tokens != 0;
    // Every full block is retained, only the tail costs a fresh allocation.
    if (tail_in_use && manager_->free_blocks() < 1) return false;
    const int tail = tail_in_use ? manager_->allocate() : -1;
    if (tail_in_use && tail < 0) return false;
    clear();
    // `clear` only touches our own ids, so `other`'s vector is still intact.
    blocks_.reserve(static_cast<std::size_t>(whole) + (tail_in_use ? 1 : 0));
    blocks_.assign(other.blocks_.begin(), other.blocks_.begin() + whole);
    for (int block : blocks_) manager_->retain(block);
    if (tail_in_use) blocks_.push_back(tail);
    length_ = other.length_;
    return true;
}

void BlockTable::adopt_prefix(const std::vector<int>& blocks) {
    adopt_prefix(std::vector<int>(blocks));
}

void BlockTable::adopt_prefix(std::vector<int>&& blocks) {
    require(manager_ != nullptr, "scheduler: adopt on a moved-from table");
    std::vector<int> sorted(blocks);
    std::sort(sorted.begin(), sorted.end());
    require(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(),
            "scheduler: adopted prefix has duplicate blocks");
    for (int block : blocks) {
        require(manager_->refcount(block) > 0,
                "scheduler: adopt of a free block");
    }
    // No allocation or validation remains after this point.
    clear();
    blocks_ = std::move(blocks);
    length_ = static_cast<int>(blocks_.size()) * manager_->block_tokens();
}

void BlockTable::truncate(int length) {
    require(length >= 0 && length <= length_,
            "scheduler: truncate past the table length");
    const int keep = manager_->blocks_for(length);
    while (static_cast<int>(blocks_.size()) > keep) {
        manager_->release(blocks_.back());
        blocks_.pop_back();
    }
    length_ = length;
}

void BlockTable::clear() {
    if (manager_ == nullptr) return;  // moved from: owns nothing
    for (int block : blocks_) manager_->release(block);
    blocks_.clear();
    length_ = 0;
}
}  // namespace instinct::scheduler