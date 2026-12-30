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
    ResidencyTree hot;
    CHECK(hot.observe({1, 2, 3, 4}, {0, 1, 2, 3}));
    CHECK(hot.observe({1, 2, 5, 6}, {0, 1, 4, 5}));
    CHECK(hot.observe({7, 8}, {6, 7}));
    const auto original = hot.nodes().at(4).last;
    CHECK(!hot.touch({1, 5, 6}));
    CHECK(!hot.touch({1, 2, 99}));
    CHECK(!hot.touch({}));
    CHECK(hot.nodes().at(4).last == original);
    CHECK(hot.touch({1, 2, 3, 4}));
    CHECK(hot.nodes().at(1).last == hot.nodes().at(4).last);
    CHECK(hot.resident_blocks() == 8);
    const auto cold = hot.reclaim(2, [](int) { return true; });
    CHECK(cold.size() == 2 && cold[0].key == 6 && cold[1].key == 5);
    CHECK(hot.boundary({1, 2, 3, 4}) == 4);
    CHECK(hot.boundary({1, 2, 5, 6}) == 2);
    CHECK(hot.touch({1, 2, 5, 6}));
    CHECK(hot.resident_blocks() == 6 && hot.nodes().at(6).physical == -1);
}
