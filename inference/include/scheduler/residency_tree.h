#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace instinct::scheduler {
class ResidencyTree {
public:
    using Key = std::uintptr_t;
    struct Node {
        Key parent = 0;
        std::unordered_set<Key> children;
        int physical = -1;
        int depth = 0;
        std::uint64_t last = 0;
    };
    struct Removed { Key key; int physical; };
    const auto& nodes() const { return nodes_; }
    std::size_t resident_blocks() const {
        std::size_t count = 0;
        for (const auto& entry : nodes_) count += entry.second.physical >= 0;
        return count;
    }
    std::size_t boundary(const std::vector<Key>& path) const {
        std::size_t count = 0;
        for (Key key : path) {
            const auto found = nodes_.find(key);
            if (found == nodes_.end() || found->second.physical < 0) break;
            ++count;
        }
        return count;
    }
    std::optional<std::vector<int>> observe(const std::vector<Key>& path,
                                           const std::vector<int>& ids) {
        if (path.size() != ids.size()) return std::nullopt;
        std::unordered_set<Key> unique;
        std::unordered_set<int> slots;
        Key parent = 0;
        for (std::size_t i = 0; i < path.size(); ++i) {
            if (!path[i] || ids[i] < 0 || !unique.insert(path[i]).second ||
                !slots.insert(ids[i]).second) return std::nullopt;
            const auto found = nodes_.find(path[i]);
            if (found != nodes_.end() && (found->second.parent != parent ||
                (found->second.physical >= 0 && found->second.physical != ids[i]))) return std::nullopt;
            parent = path[i];
        }
        ++tick_;
        parent = 0;
        std::vector<int> retained;
        for (std::size_t i = 0; i < path.size(); ++i) {
            auto [at, inserted] = nodes_.try_emplace(path[i]);
            auto& node = at->second;
            if (inserted) {
                node.parent = parent;
                node.depth = static_cast<int>(i + 1);
                if (parent) nodes_.at(parent).children.insert(path[i]);
            }
            if (node.physical < 0) retained.push_back(ids[i]);
            node.physical = ids[i];
            node.last = tick_;
            parent = path[i];
        }
        return retained;
    }
    bool touch(const std::vector<Key>& path) {
        if (path.empty()) return false;
        Key parent = 0;
        for (Key key : path) {
            const auto found = nodes_.find(key);
            if (found == nodes_.end() || found->second.parent != parent) return false;
            parent = key;
        }
        ++tick_;
        for (Key key : path) nodes_.at(key).last = tick_;
        return true;
    }
    std::vector<Removed> reclaim(int count, const std::function<bool(int)>& available) {
        std::vector<Removed> removed;
        while (static_cast<int>(removed.size()) < count) {
            Key victim = 0;
            for (const auto& [key, node] : nodes_) {
                if (!leaf(node) || !available(node.physical)) continue;
                if (!victim || node.last < nodes_.at(victim).last ||
                    (node.last == nodes_.at(victim).last &&
                     (node.depth > nodes_.at(victim).depth ||
                      (node.depth == nodes_.at(victim).depth && key < victim)))) victim = key;
            }
            if (!victim) break;
            while (victim && static_cast<int>(removed.size()) < count) {
                auto& node = nodes_.at(victim);
                if (!leaf(node) || !available(node.physical)) break;
                removed.push_back({victim, node.physical});
                node.physical = -1;
                const Key parent = node.parent;
                if (!parent || nodes_.at(parent).children.size() != 1) break;
                victim = parent;
            }
        }
        return removed;
    }
    std::optional<Removed> erase_leaf(Key key) {
        const auto found = nodes_.find(key);
        if (found == nodes_.end() || !found->second.children.empty()) return std::nullopt;
        const Removed removed{key, found->second.physical};
        if (found->second.parent) nodes_.at(found->second.parent).children.erase(key);
        nodes_.erase(found);
        return removed;
    }
    std::vector<Removed> erase_subtree(Key key) {
        std::vector<Removed> result;
        if (!nodes_.count(key)) return result;
        const Key parent = nodes_.at(key).parent;
        std::vector<Key> pending{key};
        for (std::size_t i = 0; i < pending.size(); ++i) {
            const auto& node = nodes_.at(pending[i]);
            pending.insert(pending.end(), node.children.begin(), node.children.end());
            result.push_back({pending[i], node.physical});
        }
        if (parent) nodes_.at(parent).children.erase(key);
        for (Key entry : pending) nodes_.erase(entry);
        return result;
    }
private:
    bool leaf(const Node& node) const {
        if (node.physical < 0) return false;
        for (Key child : node.children) if (nodes_.at(child).physical >= 0) return false;
        return true;
    }
    std::unordered_map<Key, Node> nodes_;
    std::uint64_t tick_ = 0;
};
}
