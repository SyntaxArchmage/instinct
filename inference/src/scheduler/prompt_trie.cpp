#include "scheduler/prompt_trie.h"

#include <vector>

namespace instinct::scheduler {

void PromptTrie::insert(const std::int32_t* tokens, std::size_t count,
                        std::uint64_t id) {
    Node* node = &root_;
    for (std::size_t i = 0; i < count; ++i) {
        auto& child = node->children[tokens[i]];
        if (!child) {
            child = std::make_unique<Node>();
            ++node_count_;
        }
        node = child.get();
    }
    node->id = id;
}

void PromptTrie::erase(const std::int32_t* tokens, std::size_t count,
                       std::uint64_t id) {
    std::vector<Node*> path;
    path.reserve(count + 1);
    path.push_back(&root_);
    for (std::size_t i = 0; i < count; ++i) {
        auto it = path.back()->children.find(tokens[i]);
        if (it == path.back()->children.end()) return;
        path.push_back(it->second.get());
    }
    if (path.back()->id != id) return;
    path.back()->id = 0;

    // Prune bottom-up while a node carries no entry and has no children.
    for (std::size_t depth = count; depth > 0; --depth) {
        Node* node = path[depth];
        if (node->id != 0 || !node->children.empty()) break;
        path[depth - 1]->children.erase(tokens[depth - 1]);
        --node_count_;
    }
}

std::uint64_t PromptTrie::longest_prefix(const std::int32_t* tokens,
                                         std::size_t count,
                                         bool allow_prefix) const {
    const Node* node = &root_;
    std::uint64_t best = 0;
    for (std::size_t depth = 0; depth < count; ++depth) {
        auto it = node->children.find(tokens[depth]);
        if (it == node->children.end()) break;
        node = it->second.get();
        if (node->id != 0 && (allow_prefix || depth + 1 == count)) {
            best = node->id;
        }
    }
    return best;
}

std::size_t PromptTrie::match_depth(const std::int32_t* tokens,
                                    std::size_t count) const {
    const Node* node = &root_;
    std::size_t depth = 0;
    while (depth < count) {
        auto it = node->children.find(tokens[depth]);
        if (it == node->children.end()) break;
        node = it->second.get();
        ++depth;
    }
    return depth;
}

}  // namespace instinct::scheduler
