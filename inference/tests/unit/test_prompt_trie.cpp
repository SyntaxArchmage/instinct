#include "scheduler/prompt_trie.h"

#include <cstdio>
#include <iostream>
#include <vector>

using instinct::scheduler::PromptTrie;

namespace {

int failures = 0;

#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::cerr << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
            ++failures;                                                 \
        }                                                               \
    } while (0)

void check_longest_prefix_wins() {
    PromptTrie trie;
    const std::vector<std::int32_t> a{1, 2, 3};
    const std::vector<std::int32_t> ab{1, 2, 3, 4, 5};
    trie.insert(a.data(), a.size(), 7);
    trie.insert(ab.data(), ab.size(), 9);

    const std::vector<std::int32_t> query{1, 2, 3, 4, 5, 6};
    CHECK(trie.longest_prefix(query.data(), query.size(), true) == 9);
    // A shorter query only reaches the shorter stored prompt.
    CHECK(trie.longest_prefix(query.data(), 3, true) == 7);
    // A query that diverges before any stored prompt matches nothing.
    const std::vector<std::int32_t> miss{1, 9};
    CHECK(trie.longest_prefix(miss.data(), miss.size(), true) == 0);
}

void check_exact_only_mode() {
    PromptTrie trie;
    const std::vector<std::int32_t> a{1, 2, 3};
    trie.insert(a.data(), a.size(), 7);
    const std::vector<std::int32_t> longer{1, 2, 3, 4};
    CHECK(trie.longest_prefix(longer.data(), longer.size(), false) == 0);
    CHECK(trie.longest_prefix(a.data(), a.size(), false) == 7);
}

void check_erase_prunes_nodes() {
    PromptTrie trie;
    const std::vector<std::int32_t> ab{1, 2, 3, 4, 5};
    const std::vector<std::int32_t> a{1, 2, 3};
    trie.insert(a.data(), a.size(), 7);
    trie.insert(ab.data(), ab.size(), 9);
    CHECK(trie.nodes() == 6);  // root + five token nodes

    trie.erase(ab.data(), ab.size(), 9);
    // The two nodes below the shared prefix are pruned; the prefix stays for 7.
    CHECK(trie.nodes() == 4);
    CHECK(trie.longest_prefix(ab.data(), ab.size(), true) == 7);

    // Erasing with the wrong id leaves the entry alone.
    trie.erase(a.data(), a.size(), 99);
    CHECK(trie.longest_prefix(a.data(), a.size(), true) == 7);

    trie.erase(a.data(), a.size(), 7);
    CHECK(trie.nodes() == 1);
    CHECK(trie.longest_prefix(a.data(), a.size(), true) == 0);
}

void check_reinsert_replaces_id() {
    PromptTrie trie;
    const std::vector<std::int32_t> a{4, 4};
    trie.insert(a.data(), a.size(), 1);
    trie.insert(a.data(), a.size(), 2);
    CHECK(trie.longest_prefix(a.data(), a.size(), true) == 2);
    CHECK(trie.nodes() == 3);
}

void check_match_depth_counts_shared_tokens() {
    PromptTrie trie;
    const std::vector<std::int32_t> stored{1, 2, 3, 4, 5};
    trie.insert(stored.data(), stored.size(), 1);
    const std::vector<std::int32_t> diverges{1, 2, 3, 9, 9, 9};
    CHECK(trie.match_depth(diverges.data(), diverges.size()) == 3);
    const std::vector<std::int32_t> none{7, 7};
    CHECK(trie.match_depth(none.data(), none.size()) == 0);
    // A query that is a strict prefix of the stored prompt matches fully.
    CHECK(trie.match_depth(stored.data(), 3) == 3);
}

}  // namespace

int main() {
    check_match_depth_counts_shared_tokens();
    check_longest_prefix_wins();
    check_exact_only_mode();
    check_erase_prunes_nodes();
    check_reinsert_replaces_id();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "prompt_trie: ok\n";
    return 0;
}
