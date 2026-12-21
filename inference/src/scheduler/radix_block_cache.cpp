#include "scheduler/radix_block_cache.h"

#include "block_hash.h"
#include "detail.h"

#include <algorithm>

namespace instinct::scheduler {
namespace {
using detail::matched_tokens;
using detail::require;
using detail::walk_blocks;
}  // namespace

PagedRadixCache::PagedRadixCache(BlockManager* manager, int max_blocks)
    : manager_(manager), max_blocks_(static_cast<std::size_t>(max_blocks)) {
    require(manager != nullptr, "scheduler: PagedRadixCache needs a manager");
    require(max_blocks > 0, "scheduler: max_blocks must be positive");
    index_.reserve(max_blocks_);
}

PagedRadixCache::~PagedRadixCache() { release_subtree(&root_); }

void PagedRadixCache::release_subtree(Node* node) {
    for (auto& child : node->children) {
        manager_->release(child->block);
        release_subtree(child.get());
    }
}

void PagedRadixCache::touch(Node* node, std::uint64_t now) {
    if (node->children.empty()) {
        // Insert the new slot before erasing the old one so an allocation
        // failure leaves the leaf tracked, not dropped from eviction.
        leaves_.insert({now, node});
        leaves_.erase({node->last_use, node});
        node->last_use = now;
    } else {
        node->last_use = now;
    }
}

std::size_t PagedRadixCache::collect_matches(const std::int32_t* tokens,
                                             int count, std::uint64_t now,
                                             std::vector<int>* blocks) {
    return walk_blocks(*manager_, tokens, count,
                       [&](std::uint64_t key, std::size_t) {
                           const auto found = index_.find(key);
                           if (found == index_.end()) return false;
                           Node* node = found->second;
                           blocks->push_back(node->block);
                           touch(node, now);
                           return true;
                       });
}

int PagedRadixCache::probe(const std::int32_t* tokens, int count) const {
    require(tokens != nullptr && count > 0,
            "scheduler: radix probe needs a token buffer");
    const std::size_t blocks =
        walk_blocks(*manager_, tokens, count,
                    [&](std::uint64_t key, std::size_t) {
                        return index_.find(key) != index_.end();
                    });
    return matched_tokens(*manager_, blocks);
}

int PagedRadixCache::take(const std::int32_t* tokens, int count,
                          std::vector<int>* blocks) {
    require(tokens != nullptr && count > 0 && blocks != nullptr,
            "scheduler: radix take needs a token buffer and block list");
    // Collect before retaining: a throw while matching must not leak refs.
    std::vector<int> matched_ids;
    const std::uint64_t now = ++tick_;
    const std::size_t matched =
        collect_matches(tokens, count, now, &matched_ids);
    blocks->reserve(blocks->size() + matched_ids.size());
    for (int block : matched_ids) manager_->retain(block);
    blocks->insert(blocks->end(), matched_ids.begin(), matched_ids.end());
    return matched_tokens(*manager_, matched);
}

int PagedRadixCache::take_into(const std::int32_t* tokens, int count,
                               BlockTable* table) {
    require(tokens != nullptr && count > 0 && table != nullptr,
            "scheduler: radix take_into needs a token buffer and table");
    require(table->pool() == manager_,
            "scheduler: radix take_into needs a table from the same pool");
    std::vector<int> blocks;
    try {
        const int matched = take(tokens, count, &blocks);
        table->adopt_prefix(std::move(blocks));
        return matched;
    } catch (...) {
        for (int block : blocks) manager_->release(block);
        throw;
    }
}

void PagedRadixCache::insert(const std::int32_t* tokens, int count,
                             const std::vector<int>& block_ids) {
    require(tokens != nullptr && count > 0,
            "scheduler: radix insert needs a token buffer");
    require(block_ids.size() >=
                static_cast<std::size_t>(manager_->full_blocks(count)),
            "scheduler: radix insert is missing block ids");
    const std::uint64_t now = ++tick_;
    Node* parent = &root_;
    walk_blocks(*manager_, tokens, count,
                [&](std::uint64_t key, std::size_t block) {
                    const auto found = index_.find(key);
                    if (found != index_.end()) {
                        parent = found->second;
                        touch(parent, now);
                        return true;
                    }
                    auto node = std::make_unique<Node>();
                    node->block = block_ids[block];
                    node->key = key;
                    node->parent = parent;
                    node->last_use = now;
                    Node* raw = node.get();
                    const bool parent_was_leaf =
                        parent != &root_ && parent->children.empty();
                    if (parent_was_leaf) {
                        leaves_.erase({parent->last_use, parent});
                    }
                    parent->children.push_back(std::move(node));
                    try {
                        index_.emplace(key, raw);
                        leaves_.insert({now, raw});
                    } catch (...) {
                        index_.erase(key);
                        leaves_.erase({now, raw});
                        parent->children.pop_back();
                        if (parent_was_leaf) {
                            leaves_.insert({parent->last_use, parent});
                        }
                        throw;
                    }
                    // No allocation after the node is linked and indexed.
                    manager_->retain(raw->block);
                    parent = raw;
                    return true;
                });
    while (index_.size() > max_blocks_) evict_one();
}

PagedRadixCache::LeafIt PagedRadixCache::unpinned_leaf() {
    for (auto it = leaves_.begin(); it != leaves_.end(); ++it) {
        if (manager_->refcount(it->second->block) == 1) return it;
    }
    return leaves_.end();
}

PagedRadixCache::LeafIt PagedRadixCache::release_leaf(LeafIt victim_it) {
    Node* victim = victim_it->second;
    Node* parent = victim->parent;
    LeafIt promoted = leaves_.end();
    if (parent != &root_ && parent->children.size() == 1) {
        // Insert before mutating the tree so no allocation can fail mid-evict.
        promoted = leaves_.insert({parent->last_use, parent}).first;
    }
    leaves_.erase(victim_it);
    manager_->release(victim->block);
    index_.erase(victim->key);
    auto& siblings = parent->children;
    siblings.erase(std::find_if(siblings.begin(), siblings.end(),
                                [&](const std::unique_ptr<Node>& child) {
                                    return child.get() == victim;
                                }));
    ++evictions_;
    return promoted;
}

void PagedRadixCache::evict_one() {
    require(!leaves_.empty(), "scheduler: radix cache has no leaf");
    LeafIt victim = unpinned_leaf();
    if (victim == leaves_.end()) victim = leaves_.begin();
    release_leaf(victim);
}

int PagedRadixCache::reclaim(int blocks) {
    require(blocks >= 0, "scheduler: radix reclaim count must be non-negative");
    int freed = 0;
    auto it = leaves_.begin();
    while (freed < blocks && it != leaves_.end()) {
        if (manager_->refcount(it->second->block) != 1) {
            ++it;
            continue;
        }
        LeafIt victim = it++;
        LeafIt promoted = release_leaf(victim);
        ++freed;
        // A newly exposed parent that is also unpinned is the next victim.
        if (promoted != leaves_.end() &&
            manager_->refcount(promoted->second->block) == 1) {
            it = promoted;
        }
    }
    return freed;
}
}  // namespace instinct::scheduler
