#include "scheduler/residency_tree.h"
#include "scheduler_fixture.h"

int main() {
    using instinct::scheduler::ResidencyTree;
    ResidencyTree tree;
    CHECK(tree.observe({1, 2, 3, 4}, {0, 1, 2, 3})->size() == 4);
    CHECK(tree.observe({1, 2, 5, 6}, {0, 1, 4, 5})->size() == 2);
    CHECK(tree.observe({7, 8}, {6, 7})->size() == 2);
    CHECK(!tree.observe({1, 9, 3}, {0, 8, 2}));
    CHECK(!tree.observe({1, 1}, {0, 1}));
    CHECK(tree.nodes().size() == 8);
    auto removed = tree.reclaim(2, [](int) { return true; });
    CHECK(removed.size() == 2);
    CHECK(removed[0].key == 4 && removed[1].key == 3);
    CHECK(tree.boundary({1, 2, 3, 4}) == 2);
    CHECK(tree.boundary({1, 2, 5, 6}) == 4);
    removed = tree.reclaim(8, [](int id) { return id != 5; });
    CHECK(removed.size() == 2);
    CHECK(tree.boundary({1, 2, 5, 6}) == 4);
    CHECK(tree.resident_blocks() == 4);
    CHECK(tree.observe({1, 2, 3, 4}, {0, 1, 8, 9})->size() == 2);
    CHECK(tree.nodes().at(2).children.size() == 2);
    CHECK(!tree.erase_leaf(2));
    CHECK(tree.erase_leaf(4)->physical == 9);
    CHECK(tree.erase_leaf(3)->physical == 8);
    removed = tree.erase_subtree(1);
    CHECK(removed.size() == 4);
    CHECK(tree.resident_blocks() == 0);
    CHECK(tree.erase_leaf(8)->physical == -1);
    CHECK(tree.erase_leaf(7)->physical == -1);
    CHECK(tree.nodes().empty());
    CHECK(tree.observe({1, 2}, {2, 3})->size() == 2);
    CHECK(tree.boundary({1, 2}) == 2);
}
