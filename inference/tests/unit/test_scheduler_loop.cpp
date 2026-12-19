#include "scheduler/scheduler.h"

#include "scheduler_fixture.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::scheduler::AdmissionLimits;
using instinct::scheduler::BlockManager;
using instinct::scheduler::Scheduler;
using instinct::scheduler::Sequence;
using instinct::scheduler::SequenceOutcome;
using instinct::scheduler::WorkItem;

namespace {
using instinct::test::expect_invalid_argument;

AdmissionLimits limits(int sequences, int headroom = 4) {
    AdmissionLimits result;
    result.max_sequences = sequences;
    result.min_decode_headroom = headroom;
    return result;
}

// Drain every runnable step in the order the executor would run them, stopping
// when the last sequence reports that it is done.
std::vector<WorkItem> drain(Scheduler& scheduler, int rounds = 100) {
    std::vector<WorkItem> order;
    while (rounds-- > 0) {
        auto item = scheduler.step();
        if (!item) break;
        order.push_back(*item);
        // An ending can only be the last step of one sequence's run.
        const auto outcome = scheduler.advance(*item, item->tokens);
        if (outcome) CHECK(scheduler.find(item->sequence_id) == nullptr);
    }
    return order;
}

// Index of the first step of `kind` for `sequence`, or -1.
int step_index(const std::vector<WorkItem>& order, int sequence,
               WorkItem::Kind kind) {
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i].sequence_id == sequence && order[i].kind == kind) {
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
    const int long_id = *scheduler.submit({20, 0, 2, 64}, &error);
    const int short_id = *scheduler.submit({4, 0, 2, 64}, &error);
    CHECK(scheduler.active() == 2);

    const std::vector<WorkItem> order = drain(scheduler);
    // 20-token prompt = 5 chunks, 4-token prompt = 1 chunk, 2 decode steps each.
    CHECK(order.size() == 5 + 1 + 2 + 2);
    CHECK(order[0].sequence_id == long_id && order[1].sequence_id == short_id);
    // "This chunk completes the prompt" is a comparison against the length the
    // caller submitted, so each sequence has exactly one chunk that reaches it.
    int completions = 0;
    for (const WorkItem& item : order) {
        if (item.prompt_offset + item.tokens !=
            (item.sequence_id == long_id ? 20 : 4)) {
            continue;
        }
        ++completions;
        CHECK(item.kind == WorkItem::Kind::Prefill);
    }
    CHECK(completions == 2);

    // The short one has already decoded before the long prompt is fully fed:
    // it is not stuck behind the long prefill.
    const int short_decode = step_index(order, short_id, WorkItem::Kind::Decode);
    int last_long_prefill = -1;
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i].sequence_id == long_id &&
            order[i].kind == WorkItem::Kind::Prefill) {
            last_long_prefill = static_cast<int>(i);
        }
    }
    CHECK(short_decode >= 0 && last_long_prefill >= 0);
    CHECK(short_decode < last_long_prefill);
}

// Round-robin: two equally sized prompts alternate instead of running back to
// back, which is what makes the executor's time slices fair.
void check_round_robin_alternates() {
    BlockManager manager(4, 64);
    Scheduler scheduler(&manager, 4, limits(4));
    const char* error = nullptr;
    const int first = *scheduler.submit({8, 0, 1, 32}, &error);
    const int second = *scheduler.submit({8, 0, 1, 32}, &error);
    const std::vector<WorkItem> order = drain(scheduler);
    CHECK(order.size() >= 4);
    for (std::size_t i = 0; i + 1 < order.size(); ++i) {
        if (order[i].sequence_id == first) CHECK(order[i + 1].sequence_id == second);
        if (order[i].sequence_id == second) CHECK(order[i + 1].sequence_id == first);
    }
}

// Everything is admitted or nothing is; a refusal keeps the pool untouched.
void check_admission_is_atomic() {
    BlockManager manager(4, 4);  // 16 tokens
    Scheduler scheduler(&manager, 4, limits(4, 2));
    const char* error = nullptr;
    CHECK(scheduler.submit({8, 0, 2, 32}, &error).has_value());
    const int free_after_first = manager.free_blocks();
    CHECK(!scheduler.submit({8, 0, 2, 32}, &error).has_value());
    CHECK(std::string(error) == "kv pool exhausted");
    CHECK(manager.free_blocks() == free_after_first);
    CHECK(scheduler.active() == 1);

    // The sequence cap refuses next, still without allocating. The first
    // submission needs 6 of the 16 tokens, so this manager has room for it.
    BlockManager roomy(4, 8);
    Scheduler capped(&roomy, 4, limits(1, 2));
    CHECK(capped.submit({4, 0, 1, 32}, &error).has_value());
    const int free_after_capped = roomy.free_blocks();
    CHECK(!capped.submit({4, 0, 1, 32}, &error).has_value());
    CHECK(std::string(error) == "sequence limit reached");
    CHECK(roomy.free_blocks() == free_after_capped);
}

// A finished sequence gives its slot and blocks back at once, and the cursor
// stays valid for whatever is left.
void check_finish_reclaims_and_keeps_the_loop_valid() {
    BlockManager manager(4, 16);
    Scheduler scheduler(&manager, 2, limits(4));
    const char* error = nullptr;
    const int first = *scheduler.submit({4, 0, 1, 32}, &error);
    const int second = *scheduler.submit({4, 0, 1, 32}, &error);
    scheduler.finish(first, SequenceOutcome::Eos);
    CHECK(scheduler.active() == 1);
    CHECK(scheduler.find(first) == nullptr);
    auto item = scheduler.step();
    CHECK(item.has_value());
    CHECK(item->sequence_id == second);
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
    const int source = *scheduler.submit({6, 0, 4, 32}, &error);
    auto prefill = scheduler.step();
    CHECK(prefill.has_value());
    CHECK(prefill->kind == WorkItem::Kind::Prefill);
    CHECK(prefill->tokens == 6);
    CHECK(!scheduler.advance(*prefill, prefill->tokens).has_value());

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

// A prompt-cache hit arrives with its prompt already in KV: the sequence must
// start at the chunk after the adopted prefix, and still pay for the blocks it
// reserves (the pool is the caller's claim about memory, not a re-prefill).
void check_submit_prefilled_starts_after_the_prefix() {
    BlockManager manager(4, 16);
    Scheduler scheduler(&manager, 2, limits(4));
    const char* error = nullptr;
    const int id = *scheduler.submit({10, 6, 3, 64}, &error);
    // 10 prompt + 3 of headroom = 13 tokens = 4 blocks (3 full + tail).
    CHECK(manager.free_blocks() == 16 - 4);
    const Sequence* sequence = scheduler.find(id);
    CHECK(sequence != nullptr);
    CHECK(sequence->prompt_fed() == 6);
    CHECK(sequence->prompt_length() == 10);

    // The first work item is the chunk after the adopted prefix, not the start.
    auto item = scheduler.step();
    CHECK(item.has_value());
    CHECK(item->kind == WorkItem::Kind::Prefill);
    CHECK(item->prompt_offset == 6);
    CHECK(item->tokens == 2);  // 10 - 6, and the chunk cap is 2

    // A sequence with no budget left is refused, not parked with no work.
    CHECK(!scheduler.submit({10, 10, 0, 64}, &error).has_value());
    CHECK(std::string(error) == "no room for a decode token");

    // The adopted prefix still has to lie inside the prompt.
    CHECK(!scheduler.submit({4, 5, 1, 64}, &error).has_value());
    CHECK(std::string(error) == "invalid admission arguments");

    // A fully adopted prompt has no prefill left: the first item is a decode,
    // which is the whole point of reusing a cached prompt.
    BlockManager full_manager(4, 16);
    Scheduler full(&full_manager, 2, limits(4));
    CHECK(full.submit({10, 10, 3, 64}, &error).has_value());
    auto decode_item = full.step();
    CHECK(decode_item.has_value());
    CHECK(decode_item->kind == WorkItem::Kind::Decode);
}

void check_fork_refuses_unprefed_and_unknown() {
    BlockManager manager(4, 32);
    Scheduler scheduler(&manager, 2, limits(2));
    const char* error = nullptr;
    const int id = *scheduler.submit({4, 0, 2, 32}, &error);
    CHECK(!scheduler.fork(id, &error).has_value());
    CHECK(std::string(error) == "sequence has not finished its prompt");
    CHECK(!scheduler.fork(99, &error).has_value());
    CHECK(std::string(error) == "unknown sequence");
    // A fully prefed sequence can be forked up to the sequence cap.
    for (int chunks = 0; chunks < 4; ++chunks) {
        auto item = scheduler.step();
        if (!item || item->kind != WorkItem::Kind::Prefill) break;
        CHECK(!scheduler.advance(*item, item->tokens).has_value());
    }
    CHECK(scheduler.fork(id, &error).has_value());
    CHECK(!scheduler.fork(id, &error).has_value());
    CHECK(std::string(error) == "sequence limit reached");
}

// The decode budget and the context each end a sequence; the scheduler must
// stop handing out work when either is spent, and report the ending on the step
// that spent it -- the caller still owns a session and a response for that id.
void check_budget_and_context_end_the_work() {
    BlockManager manager(4, 32);
    Scheduler scheduler(&manager, 2, limits(4));
    const char* error = nullptr;
    CHECK(scheduler.submit({4, 0, 2, 6}, &error).has_value());  // context allows 2 more
    std::vector<SequenceOutcome> outcomes;
    while (auto item = scheduler.step()) {
        const auto outcome = scheduler.advance(*item, item->tokens);
        if (outcome) outcomes.push_back(*outcome);
    }
    CHECK(outcomes.size() == 1);
    CHECK(outcomes[0] == SequenceOutcome::MaxTokens);
    CHECK(scheduler.active() == 0);
    CHECK(manager.free_blocks() == 32);

    // The token budget ends it the same way: one decode is the whole budget and
    // the step that produced it reports the ending.
    Scheduler budget(&manager, 8, limits(4));
    CHECK(budget.submit({4, 0, 1, 32}, &error).has_value());
    auto prefill = budget.step();
    CHECK(prefill.has_value() && prefill->kind == WorkItem::Kind::Prefill);
    CHECK(!budget.advance(*prefill, prefill->tokens).has_value());
    auto decode = budget.step();
    CHECK(decode.has_value() && decode->kind == WorkItem::Kind::Decode);
    CHECK(budget.advance(*decode, decode->tokens) == SequenceOutcome::MaxTokens);
    CHECK(budget.active() == 0);
    CHECK(manager.free_blocks() == 32);

    // A prompt that fills the context ends on its last prefill step: the ending
    // is reported there and the sequence is freed. The frontend refuses this
    // shape, but a direct scheduler caller can still ask for it.
    Scheduler filling(&manager, 4, limits(4));
    CHECK(filling.submit({8, 0, 1, 8}, &error).has_value());
    std::vector<SequenceOutcome> fill_outcomes;
    while (auto item = filling.step()) {
        const auto outcome = filling.advance(*item, item->tokens);
        if (outcome) fill_outcomes.push_back(*outcome);
    }
    CHECK(fill_outcomes.size() == 1);
    CHECK(fill_outcomes[0] == SequenceOutcome::MaxTokens);
    CHECK(filling.active() == 0);
    CHECK(manager.free_blocks() == 32);
}

void check_argument_errors() {
    BlockManager manager(4, 4);
    expect_invalid_argument([&] { Scheduler bad(nullptr, 4); },
                            "a scheduler without a manager");
    Scheduler scheduler(&manager, 8, limits(2));
    const char* error = nullptr;
    const int id = *scheduler.submit({6, 0, 2, 8}, &error);
    auto item = scheduler.step();
    CHECK(item.has_value());
    expect_invalid_argument([&] { scheduler.advance(*item, item->tokens + 1); },
                            "advance past the handed-out tokens");
    // A decode item over a sequence that is still prefilling is a caller bug,
    // not a different phase: refuse it instead of booking prompt tokens as
    // generated ones.
    WorkItem mislabelled = *item;
    mislabelled.kind = WorkItem::Kind::Decode;
    expect_invalid_argument([&] { scheduler.advance(mislabelled, 1); },
                            "a work item whose kind contradicts the phase");
    expect_invalid_argument([&] { scheduler.finish(id, SequenceOutcome::Running); },
                            "a non-terminal outcome");
    expect_invalid_argument([&] { scheduler.finish(7, SequenceOutcome::Eos); },
                            "finish of an unknown id");
    expect_invalid_argument([&] { scheduler.advance(*item, -1); },
                            "a negative token count");
}
// A group holds one prefill chunk when prefill work exists, then decodes;
// prefill cannot be starved by a decode-only stream.
void check_step_batch_prioritizes_prefill_and_batches_decode() {
    BlockManager manager(4, 64);
    Scheduler scheduler(&manager, 4, limits(8));
    const char* error = nullptr;
    // A 20-token prompt = five 4-token chunks, alongside three decode-ready
    // sequences (prompt_fed == prompt_length, a cache-hit shape).
    const int long_id = *scheduler.submit({20, 0, 4, 64}, &error);
    *scheduler.submit({4, 4, 4, 32}, &error);
    *scheduler.submit({4, 4, 4, 32}, &error);
    *scheduler.submit({4, 4, 4, 32}, &error);

    std::vector<WorkItem> group;
    int prefill_chunks = 0;
    int decode_items = 0;
    while (prefill_chunks < 5 || decode_items == 0) {
        scheduler.step_batch(2, group);
        CHECK(!group.empty());
        CHECK(group.size() <= 2);
        std::vector<int> ids;
        for (const WorkItem& item : group) {
            ids.push_back(item.sequence_id);
            if (item.kind == WorkItem::Kind::Prefill) {
                CHECK(item.sequence_id == long_id);
                ++prefill_chunks;
            } else {
                CHECK(item.kind == WorkItem::Kind::Decode);
                ++decode_items;
            }
            // A decode sequence may spend its budget inside this group; the
            // outcome is legitimate, and the sequence must then be gone.
            if (scheduler.advance(item, item.tokens)) {
                CHECK(scheduler.find(item.sequence_id) == nullptr);
            }
        }
        std::sort(ids.begin(), ids.end());
        CHECK(std::unique(ids.begin(), ids.end()) == ids.end());
        // While the long prompt is prefilling, every group starts with its
        // chunk: the decode stream cannot starve it.
        if (prefill_chunks < 5) {
            CHECK(group.front().kind == WorkItem::Kind::Prefill);
            CHECK(group.front().sequence_id == long_id);
        }
        CHECK(prefill_chunks <= 5);
    }
    CHECK(prefill_chunks == 5);
    CHECK(decode_items > 0);

    // A decode-only pool yields a decode-only group.
    BlockManager decode_manager(4, 16);
    Scheduler decode_scheduler(&decode_manager, 8, limits(4));
    const int only = *decode_scheduler.submit({4, 4, 2, 32}, &error);
    decode_scheduler.step_batch(8, group);
    CHECK(group.size() == 1);
    CHECK(group[0].sequence_id == only);
    CHECK(group[0].kind == WorkItem::Kind::Decode);

    // max <= 0 is a no-op.
    decode_scheduler.step_batch(0, group);
    CHECK(group.empty());
}

// Two or more pending prompt chunks coalesce ahead of ready decodes in one
// group. A wave whose collected prefills all complete their prompts is
// prefill-only even with decode-ready sequences and spare capacity; a wave
// containing a partial (long-prompt) chunk keeps the decode fill. Single-
// prefill mixed groups and decode-only groups keep the original order.
void check_step_batch_coalesces_multiple_prefills() {
    const char* error = nullptr;
    std::vector<WorkItem> group;

    // Two completing prefills (one on each side of a decode-ready sequence)
    // at max_batch=3: both prefills come first in cursor order and, because
    // each completes its prompt, the group is prefill-only -- the ready decode
    // is not padded into the spare slot.
    {
        BlockManager manager(4, 64);
        Scheduler scheduler(&manager, 4, limits(8));
        const int prefill_a = *scheduler.submit({4, 0, 2, 32}, &error);
        const int decode_ready = *scheduler.submit({4, 4, 2, 32}, &error);
        const int prefill_b = *scheduler.submit({4, 0, 2, 32}, &error);
        scheduler.step_batch(3, group);
        CHECK(group.size() == 2);
        CHECK(group[0].kind == WorkItem::Kind::Prefill);
        CHECK(group[0].sequence_id == prefill_a);
        CHECK(group[0].tokens == 4 && group[0].prompt_offset == 0);
        CHECK(group[1].kind == WorkItem::Kind::Prefill);
        CHECK(group[1].sequence_id == prefill_b);
        CHECK(group[1].tokens == 4 && group[1].prompt_offset == 0);
        for (const WorkItem& item : group) {
            CHECK(!scheduler.advance(item, item.tokens).has_value());
        }
        // All three sequences are decode-ready now; the next group carries
        // all three decodes together.
        scheduler.step_batch(3, group);
        CHECK(group.size() == 3);
        for (const WorkItem& item : group) {
            CHECK(item.kind == WorkItem::Kind::Decode);
        }
        CHECK(group[0].sequence_id == prefill_a);
        CHECK(group[1].sequence_id == decode_ready);
        CHECK(group[2].sequence_id == prefill_b);
    }

    // max_batch=2 with two completing pending prefills fills both slots with
    // prefills and leaves the ready decode for the next group.
    {
        BlockManager manager(4, 64);
        Scheduler scheduler(&manager, 4, limits(8));
        const int prefill_a = *scheduler.submit({4, 0, 2, 32}, &error);
        *scheduler.submit({4, 4, 2, 32}, &error);
        const int prefill_b = *scheduler.submit({4, 0, 2, 32}, &error);
        scheduler.step_batch(2, group);
        CHECK(group.size() == 2);
        CHECK(group[0].kind == WorkItem::Kind::Prefill);
        CHECK(group[0].sequence_id == prefill_a);
        CHECK(group[1].kind == WorkItem::Kind::Prefill);
        CHECK(group[1].sequence_id == prefill_b);
    }

    // A multi-prefill wave containing a long partial prompt keeps iter-33's
    // decode fill: its prefills are collected first, then the ready decode
    // fills the leftover slot (spare capacity remains).
    {
        BlockManager manager(4, 64);
        Scheduler scheduler(&manager, 4, limits(8));
        const int long_prefill = *scheduler.submit({20, 0, 2, 64}, &error);
        const int short_prefill = *scheduler.submit({4, 0, 2, 32}, &error);
        const int decode_ready = *scheduler.submit({4, 4, 2, 32}, &error);
        scheduler.step_batch(4, group);
        CHECK(group.size() == 3);
        CHECK(group[0].kind == WorkItem::Kind::Prefill);
        CHECK(group[0].sequence_id == long_prefill);
        CHECK(group[0].tokens == 4 && group[0].prompt_offset == 0);
        CHECK(group[1].kind == WorkItem::Kind::Prefill);
        CHECK(group[1].sequence_id == short_prefill);
        CHECK(group[1].tokens == 4 && group[1].prompt_offset == 0);
        CHECK(group[2].kind == WorkItem::Kind::Decode);
        CHECK(group[2].sequence_id == decode_ready);
    }

    // One pending prefill plus two ready decodes keeps the exact original
    // order: the single prefill chunk first, then the decode items.
    {
        BlockManager manager(4, 64);
        Scheduler scheduler(&manager, 4, limits(8));
        const int prefill = *scheduler.submit({20, 0, 2, 64}, &error);
        const int decode_a = *scheduler.submit({4, 4, 4, 32}, &error);
        const int decode_b = *scheduler.submit({4, 4, 4, 32}, &error);
        scheduler.step_batch(3, group);
        CHECK(group.size() == 3);
        CHECK(group[0].kind == WorkItem::Kind::Prefill);
        CHECK(group[0].sequence_id == prefill);
        CHECK(group[1].kind == WorkItem::Kind::Decode);
        CHECK(group[1].sequence_id == decode_a);
        CHECK(group[2].kind == WorkItem::Kind::Decode);
        CHECK(group[2].sequence_id == decode_b);
    }

    // Decode-only groups are unchanged: no prefill slots, just decodes in
    // round-robin cursor order.
    {
        BlockManager manager(4, 32);
        Scheduler scheduler(&manager, 4, limits(8));
        const int decode_a = *scheduler.submit({4, 4, 4, 32}, &error);
        const int decode_b = *scheduler.submit({4, 4, 4, 32}, &error);
        scheduler.step_batch(4, group);
        CHECK(group.size() == 2);
        CHECK(group[0].kind == WorkItem::Kind::Decode);
        CHECK(group[0].sequence_id == decode_a);
        CHECK(group[1].kind == WorkItem::Kind::Decode);
        CHECK(group[1].sequence_id == decode_b);
    }
}

// Background serving takes a prompt in one larger chunk: a 20-token prompt that
// the foreground path would feed in 5 chunks of 4 is one prefill step here.
void check_background_prefill_takes_larger_chunks() {
    using instinct::scheduler::ServeMode;
    BlockManager manager(4, 64);
    Scheduler scheduler(&manager, 4, limits(4), ServeMode::Background);
    const char* error = nullptr;
    scheduler.submit({20, 0, 2, 64}, &error);
    const std::vector<WorkItem> order = drain(scheduler);
    CHECK(order.size() == 1 + 2);
    CHECK(order[0].kind == WorkItem::Kind::Prefill);
    CHECK(order[0].tokens == 20);
}

// The mode switch parses exactly the two names, refuses anything else without
// touching the output, and a scheduler defaults to the foreground path.
void check_serve_mode_parses_and_defaults() {
    using instinct::scheduler::ServeMode;
    using instinct::scheduler::parse_serve_mode;
    ServeMode mode = ServeMode::Background;
    CHECK(parse_serve_mode("foreground", &mode));
    CHECK(mode == ServeMode::Foreground);
    CHECK(parse_serve_mode("background", &mode));
    CHECK(mode == ServeMode::Background);

    mode = ServeMode::Foreground;
    CHECK(!parse_serve_mode("Background", &mode));
    CHECK(!parse_serve_mode("", &mode));
    CHECK(!parse_serve_mode("batch", &mode));
    CHECK(mode == ServeMode::Foreground);

    BlockManager default_manager(4, 16);
    Scheduler default_scheduler(&default_manager, 8, limits(4));
    CHECK(default_scheduler.mode() == ServeMode::Foreground);

    BlockManager background_manager(4, 16);
    Scheduler background_scheduler(&background_manager, 8, limits(4),
                                   ServeMode::Background);
    CHECK(background_scheduler.mode() == ServeMode::Background);
}

}  // namespace

// A caller that wants a checkpoint at prompt position P needs a chunk that ends
// exactly there, whatever the chunk size would have been.
void check_prefill_stops_exactly_at_a_requested_position() {
    BlockManager manager(4, 64);
    Scheduler scheduler(&manager, 8, limits(4));
    const char* error = nullptr;
    const int id = *scheduler.submit({30, 0, 2, 64}, &error);

    // Without a stop the first chunk is the full chunk size.
    CHECK(!scheduler.stop_prefill_at(id, 0));    // behind the fed tokens
    CHECK(!scheduler.stop_prefill_at(id, 30));   // the end of the prompt is on_prompt's
    CHECK(!scheduler.stop_prefill_at(9999, 10)); // no such sequence
    CHECK(scheduler.stop_prefill_at(id, 11));

    std::vector<int> ends;
    int fed = 0;
    while (fed < 30) {
        auto item = scheduler.step();
        CHECK(item.has_value());
        if (!item) break;
        fed += item->tokens;
        ends.push_back(fed);
        (void)scheduler.advance(*item, item->tokens);
    }
    // 8, then 3 to reach the requested 11, then full chunks again.
    CHECK(ends.size() >= 3 && ends[0] == 8 && ends[1] == 11 && ends[2] == 19);
    // A position already reached is refused.
    CHECK(scheduler.find(id) == nullptr || !scheduler.stop_prefill_at(id, 5));
}

int main() {
    try {
        check_chunked_prefill_interleaves();
    check_prefill_stops_exactly_at_a_requested_position();
        check_round_robin_alternates();
        check_admission_is_atomic();
        check_finish_reclaims_and_keeps_the_loop_valid();
        check_fork_starts_at_the_prompt();
        check_submit_prefilled_starts_after_the_prefix();
        check_fork_refuses_unprefed_and_unknown();
        check_budget_and_context_end_the_work();
        check_step_batch_prioritizes_prefill_and_batches_decode();
        check_step_batch_coalesces_multiple_prefills();
        check_argument_errors();
        check_serve_mode_parses_and_defaults();
        check_background_prefill_takes_larger_chunks();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "scheduler loop tests passed\n";
    return 0;
}