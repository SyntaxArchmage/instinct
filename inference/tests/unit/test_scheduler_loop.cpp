#include "scheduler/scheduler.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::scheduler::AdmissionLimits;
using instinct::scheduler::BlockManager;
using instinct::scheduler::Scheduler;
using instinct::scheduler::SequenceOutcome;
using instinct::scheduler::WorkItem;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

AdmissionLimits limits(int sequences, int headroom = 4) {
    AdmissionLimits result;
    result.max_sequences = sequences;
    result.min_decode_headroom = headroom;
    return result;
}

// Drain every runnable step in the order the executor would run them.
std::vector<WorkItem> drain(Scheduler& scheduler, int rounds = 100) {
    std::vector<WorkItem> order;
    while (rounds-- > 0) {
        auto item = scheduler.step();
        if (!item) break;
        order.push_back(*item);
        CHECK(scheduler.advance(item->sequence, item->tokens));
    }
    return order;
}

// Index of the first step of `kind` for `sequence`, or -1.
int step_index(const std::vector<WorkItem>& order, int sequence,
               WorkItem::Kind kind) {
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i].sequence == sequence && order[i].kind == kind) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// A long prompt must not hold the executor: the second request in gets its
// turns while the first is still prefilling.
void check_chunked_prefill_interleaves() {
    BlockManager manager(4, 64);
    Scheduler scheduler(&manager, 4, limits(4));
    const char* error = nullptr;
    const int long_id = *scheduler.submit(20, 2, 64, &error);
    const int short_id = *scheduler.submit(4, 2, 64, &error);
    CHECK(scheduler.active() == 2);

    const std::vector<WorkItem> order = drain(scheduler);
    // 20-token prompt = 5 chunks, 4-token prompt = 1 chunk, 2 decode steps each.
    CHECK(order.size() == 5 + 1 + 2 + 2);
    CHECK(order[0].sequence == long_id && order[1].sequence == short_id);
    // The short one has already decoded before the long prompt is fully fed:
    // it is not stuck behind the long prefill.
    const int short_decode = step_index(order, short_id, WorkItem::Kind::Decode);
    const int last_long_prefill = [&] {
        int last = -1;
        for (std::size_t i = 0; i < order.size(); ++i) {
            if (order[i].sequence == long_id &&
                order[i].kind == WorkItem::Kind::Prefill) {
                last = static_cast<int>(i);
            }
        }
        return last;
    }();
    CHECK(short_decode >= 0 && last_long_prefill >= 0);
    CHECK(short_decode < last_long_prefill);
}

// Round-robin: two equally sized prompts alternate instead of running back to
// back, which is what makes the executor's time slices fair.
void check_round_robin_alternates() {
    BlockManager manager(4, 64);
    Scheduler scheduler(&manager, 4, limits(4));
    const char* error = nullptr;
    const int first = *scheduler.submit(8, 1, 32, &error);
    const int second = *scheduler.submit(8, 1, 32, &error);
    const std::vector<WorkItem> order = drain(scheduler);
    CHECK(order.size() >= 4);
    for (std::size_t i = 0; i + 1 < order.size(); ++i) {
        if (order[i].sequence == first) CHECK(order[i + 1].sequence == second);
        if (order[i].sequence == second) CHECK(order[i + 1].sequence == first);
    }
}

// Everything is admitted or nothing is; a refusal keeps the pool untouched.
void check_admission_is_atomic() {
    BlockManager manager(4, 4);  // 16 tokens
    Scheduler scheduler(&manager, 4, limits(4, 2));
    const char* error = nullptr;
    CHECK(scheduler.submit(8, 2, 32, &error).has_value());
    const int free_after_first = manager.free_blocks();
    CHECK(!scheduler.submit(8, 2, 32, &error).has_value());
    CHECK(std::string(error) == "kv pool exhausted");
    CHECK(manager.free_blocks() == free_after_first);
    CHECK(scheduler.active() == 1);

    // The sequence cap refuses next, still without allocating. The first
    // submission needs 6 of the 16 tokens, so this manager has room for it.
    BlockManager roomy(4, 8);
    Scheduler capped(&roomy, 4, limits(1, 2));
    CHECK(capped.submit(4, 1, 32, &error).has_value());
    const int free_after_capped = roomy.free_blocks();
    CHECK(!capped.submit(4, 1, 32, &error).has_value());
    CHECK(std::string(error) == "sequence limit reached");
    CHECK(roomy.free_blocks() == free_after_capped);
}

// A finished sequence gives its slot and blocks back at once, and the cursor
// stays valid for whatever is left.
void check_finish_reclaims_and_keeps_the_loop_valid() {
    BlockManager manager(4, 16);
    Scheduler scheduler(&manager, 2, limits(4));
    const char* error = nullptr;
    const int first = *scheduler.submit(4, 1, 32, &error);
    const int second = *scheduler.submit(4, 1, 32, &error);
    scheduler.finish(first, SequenceOutcome::Eos);
    CHECK(scheduler.active() == 1);
    CHECK(scheduler.find(first) == nullptr);
    auto item = scheduler.step();
    CHECK(item.has_value());
    CHECK(item->sequence == second);
    scheduler.finish(second, SequenceOutcome::MaxTokens);
    CHECK(scheduler.active() == 0);
    CHECK(!scheduler.step().has_value());
    CHECK(manager.free_blocks() == 16);
}

// A fork shares the source's prefilled prompt: it decodes immediately instead
// of re-prefilling, and only the tail block comes out of the pool.
void check_fork_starts_at_the_prompt() {
    BlockManager manager(4, 16);
    Scheduler scheduler(&manager, 8, limits(4));
    const char* error = nullptr;
    // A 6-token prompt leaves a partial tail block, which is exactly the part
    // a fork cannot share.
    const int source = *scheduler.submit(6, 4, 32, &error);
    auto prefill = scheduler.step();
    CHECK(prefill.has_value());
    CHECK(prefill->kind == WorkItem::Kind::Prefill);
    CHECK(prefill->tokens == 6);
    CHECK(scheduler.advance(source, prefill->tokens));

    const int free_before = manager.free_blocks();
    auto forked = scheduler.fork(source, &error);
    CHECK(forked.has_value());
    CHECK(*forked != source);
    // The full blocks are shared; only the tail comes out of the pool.
    CHECK(manager.free_blocks() == free_before - 1);

    // The fork never sees a prefill step: its prompt is already in KV.
    const std::vector<WorkItem> order = drain(scheduler);
    CHECK(step_index(order, source, WorkItem::Kind::Decode) >= 0);
    CHECK(step_index(order, *forked, WorkItem::Kind::Decode) >= 0);
    CHECK(step_index(order, *forked, WorkItem::Kind::Prefill) < 0);
}

void check_fork_refuses_unprefed_and_unknown() {
    BlockManager manager(4, 32);
    Scheduler scheduler(&manager, 2, limits(2));
    const char* error = nullptr;
    const int id = *scheduler.submit(4, 2, 32, &error);
    CHECK(!scheduler.fork(id, &error).has_value());
    CHECK(std::string(error) == "sequence has not finished its prompt");
    CHECK(!scheduler.fork(99, &error).has_value());
    CHECK(std::string(error) == "unknown sequence");
    // A fully prefed sequence can be forked up to the sequence cap.
    for (int chunks = 0; chunks < 4; ++chunks) {
        auto item = scheduler.step();
        if (!item || item->kind != WorkItem::Kind::Prefill) break;
        CHECK(scheduler.advance(id, item->tokens));
    }
    CHECK(scheduler.fork(id, &error).has_value());
    CHECK(!scheduler.fork(id, &error).has_value());
    CHECK(std::string(error) == "sequence limit reached");
}

// The decode budget and the context each end a sequence; the scheduler must
// stop handing out work when either is spent.
void check_budget_and_context_end_the_work() {
    BlockManager manager(4, 32);
    Scheduler scheduler(&manager, 8, limits(4));
    const char* error = nullptr;
    const int id = *scheduler.submit(4, 2, 6, &error);  // context allows 2 more
    CHECK(scheduler.advance(id, 4));
    CHECK(!scheduler.advance(id, 3));  // past the context
    const std::vector<WorkItem> order = drain(scheduler);
    CHECK(order.size() == 2);  // exactly the context's remaining room
}

template <typename F>
void expect_invalid_argument(F&& call, const char* what) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("accepted: ") + what);
}

void check_argument_errors() {
    BlockManager manager(4, 4);
    expect_invalid_argument([&] { Scheduler bad(nullptr, 4); },
                            "a scheduler without a manager");
    Scheduler scheduler(&manager, 4, limits(2));
    expect_invalid_argument([&] { scheduler.advance(7, 1); },
                            "advance of an unknown id");
    expect_invalid_argument([&] { scheduler.finish(7, SequenceOutcome::Eos); },
                            "finish of an unknown id");
}
}  // namespace

int main() {
    try {
        check_chunked_prefill_interleaves();
        check_round_robin_alternates();
        check_admission_is_atomic();
        check_finish_reclaims_and_keeps_the_loop_valid();
        check_fork_starts_at_the_prompt();
        check_fork_refuses_unprefed_and_unknown();
        check_budget_and_context_end_the_work();
        check_argument_errors();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "scheduler loop tests passed\n";
    return 0;
}