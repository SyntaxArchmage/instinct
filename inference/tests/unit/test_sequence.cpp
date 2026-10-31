#include "scheduler/sequence.h"

#include <iostream>
#include <stdexcept>

using instinct::scheduler::AdmissionLimits;
using instinct::scheduler::BlockManager;
using instinct::scheduler::Sequence;
using instinct::scheduler::SequenceOutcome;
using instinct::scheduler::admit;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

template <typename F>
void expect_invalid_argument(F&& call, const char* what) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("accepted: ") + what);
}

AdmissionLimits limits(int sequences = 1, int headroom = 4) {
    AdmissionLimits result;
    result.max_sequences = sequences;
    result.min_decode_headroom = headroom;
    return result;
}

// A prompt is fed in chunks so other sequences can interleave; each chunk is
// capped by the chunk size and by what is left.
void check_chunked_prefill() {
    BlockManager manager(4, 64);
    const char* error = nullptr;
    auto admitted = admit(&manager, 0, 10, 8, 32, 0, limits(), &error);
    CHECK(admitted.has_value());
    Sequence& sequence = *admitted;
    CHECK(sequence.next_prefill_chunk(4) == 4);
    CHECK(sequence.prompt_fed() == 4);
    CHECK(sequence.next_prefill_chunk(4) == 4);
    CHECK(sequence.next_prefill_chunk(4) == 2);  // the last chunk is short
    CHECK(sequence.prompt_fed() == 10);
    CHECK(!sequence.next_prefill_chunk(4).has_value());
    CHECK(sequence.context_used() == 10);
}

// Admission reserves the whole context the sequence could ever use, so a
// decode step never fails for want of a block.
void check_admission_reserves_the_whole_context() {
    BlockManager manager(4, 16);  // 16 blocks: 64 tokens
    const int free_before = manager.free_blocks();
    const char* error = nullptr;
    auto admitted = admit(&manager, 0, 20, 8, 32, 0, limits(), &error);
    CHECK(admitted.has_value());
    // 20 prompt + 4 headroom = 24 tokens, which is 6 blocks of 4.
    const int reserved = free_before - manager.free_blocks();
    CHECK(reserved == 6);
}

void check_admission_rejects_without_side_effects() {
    BlockManager manager(4, 2);  // 8 tokens only
    const char* error = nullptr;
    CHECK(!admit(&manager, 0, 9, 4, 32, 0, limits(), &error).has_value());
    CHECK(std::string(error) == "kv pool exhausted");
    CHECK(manager.free_blocks() == 2);

    // The sequence cap rejects first, and also allocates nothing.
    error = nullptr;
    CHECK(!admit(&manager, 0, 4, 4, 32, 1, limits(1), &error).has_value());
    CHECK(std::string(error) == "sequence limit reached");
    CHECK(manager.free_blocks() == 2);

    // A prompt past the model's context is refused before allocation.
    error = nullptr;
    CHECK(!admit(&manager, 0, 40, 4, 32, 0, limits(), &error).has_value());
    CHECK(std::string(error) == "prompt exceeds context_length");
    CHECK(manager.free_blocks() == 2);
}

// The decode budget and the context are two different bounds; whichever is
// tighter ends the sequence, and the caller records which.
void check_decode_bounds() {
    BlockManager manager(4, 64);
    auto admitted = admit(&manager, 0, 4, 3, 8, 0, limits(1, 8));
    CHECK(admitted.has_value());
    Sequence& sequence = *admitted;
    CHECK(sequence.next_prefill_chunk(4) == 4);
    CHECK(sequence.advance_decode(1));
    CHECK(sequence.advance_decode(1));
    CHECK(sequence.advance_decode(1));
    CHECK(sequence.generated() == 3);
    CHECK(!sequence.advance_decode(1));  // budget spent
    sequence.finish(SequenceOutcome::MaxTokens);
    CHECK(sequence.finished());
    CHECK(sequence.outcome() == SequenceOutcome::MaxTokens);
}

void check_finish_releases_every_block() {
    BlockManager manager(4, 8);
    {
        auto admitted = admit(&manager, 0, 6, 4, 16, 0, limits(1, 4));
        CHECK(admitted.has_value());
        CHECK(manager.free_blocks() < 8);
        admitted->finish(SequenceOutcome::Eos);
        // A finished sequence holds no KV at all, so the pool is whole again.
        CHECK(manager.free_blocks() == 8);
    }
    CHECK(manager.free_blocks() == 8);
}

// Group sampling forks a prefilled prompt: the copy must share the full blocks
// and keep its own tail, and must not re-feed the prompt.
void check_prefix_fork_continues_the_prompt() {
    BlockManager manager(4, 16);
    auto prompt = admit(&manager, 0, 6, 4, 16, 0, limits(4, 4));
    CHECK(prompt.has_value());
    while (prompt->next_prefill_chunk(4)) {}
    CHECK(prompt->prompt_fed() == 6);

    auto sample = admit(&manager, 1, 6, 4, 16, 1, limits(4, 4));
    CHECK(sample.has_value());
    CHECK(sample->share_prefix(*prompt));
    CHECK(sample->prompt_fed() == 6);
    // The copy holds its own full-context reservation, so it has at least the
    // prompt's blocks and shares the full ones.
    CHECK(sample->blocks().blocks() >= prompt->blocks().blocks());
    CHECK(sample->blocks().block_ids()[0] == prompt->blocks().block_ids()[0]);
    CHECK(!sample->next_prefill_chunk(4).has_value());  // already fed
    CHECK(sample->advance_decode(1));
    // The copy's full blocks are shared with the prompt (2 of them); only its
    // own tail and its reserved headroom come out of the pool.
    const int shared = prompt->blocks().length() / 4;
    const int owned = sample->blocks().blocks() - shared;
    CHECK(manager.free_blocks() ==
          16 - prompt->blocks().blocks() - owned);
}

void check_finished_sequence_holds_no_prefix() {
    BlockManager manager(4, 8);
    auto prompt = admit(&manager, 0, 8, 4, 16, 0, limits(4, 4));
    CHECK(prompt.has_value());
    while (prompt->next_prefill_chunk(8)) {}
    auto sample = admit(&manager, 1, 8, 4, 16, 1, limits(4, 4));
    CHECK(sample->share_prefix(*prompt));
    sample->finish(SequenceOutcome::Stop);
    prompt->finish(SequenceOutcome::Eos);
    CHECK(manager.free_blocks() == 8);
}

void check_argument_errors() {
    BlockManager manager(4, 8);
    expect_invalid_argument([&] { Sequence bad(0, nullptr, 4, 4, 8); },
                            "a sequence without a manager");
    expect_invalid_argument([&] { Sequence bad(0, &manager, 0, 4, 8); },
                            "a zero-length prompt");
    expect_invalid_argument([&] { Sequence bad(0, &manager, 9, 4, 8); },
                            "a prompt past the context");
}
}  // namespace

int main() {
    try {
        check_chunked_prefill();
        check_admission_reserves_the_whole_context();
        check_admission_rejects_without_side_effects();
        check_decode_bounds();
        check_finish_releases_every_block();
        check_prefix_fork_continues_the_prompt();
        check_finished_sequence_holds_no_prefix();
        check_argument_errors();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "sequence scheduler tests passed\n";
    return 0;
}