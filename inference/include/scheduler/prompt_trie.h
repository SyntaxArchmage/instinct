#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace instinct::scheduler {

// A token-prefix trie that maps complete prompts to entry ids, so a lookup
// walks the request's tokens once and returns the longest stored prompt that
// is a prefix of it. Used by the prompt cache in place of a linear scan over
// entries. Ids are caller-owned and must be non-zero; zero means "no entry".
class PromptTrie {
public:
    // Stores `id` at the node for `tokens[0..count)`. A prompt already present
    // is replaced, which keeps one entry per exact prompt.
    void insert(const std::int32_t* tokens, std::size_t count, std::uint64_t id);

    // Removes `id` if it is stored at exactly `tokens[0..count)`. Nodes left
    // with no entry and no children are pruned.
    void erase(const std::int32_t* tokens, std::size_t count, std::uint64_t id);

    // The id of the longest stored prompt that is a prefix of
    // `tokens[0..count)`, or 0. With `allow_prefix` false only a stored prompt
    // of exactly `count` tokens matches.
    std::uint64_t longest_prefix(const std::int32_t* tokens, std::size_t count,
                                 bool allow_prefix) const;

    // How many leading tokens of `tokens[0..count)` follow a path that exists in
    // the trie, i.e. the longest prefix shared with any stored prompt, whether
    // or not a prompt ends there.
    std::size_t match_depth(const std::int32_t* tokens, std::size_t count) const;

    std::size_t nodes() const { return node_count_; }

private:
    struct Node {
        std::uint64_t id = 0;
        std::unordered_map<std::int32_t, std::unique_ptr<Node>> children;
    };

    Node root_;
    std::size_t node_count_ = 1;  // the root
};

}  // namespace instinct::scheduler
