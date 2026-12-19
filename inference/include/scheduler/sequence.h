#pragma once

#include "scheduler/kv_blocks.h"

#include <optional>
#include <vector>

namespace instinct::scheduler {
// What ends a sequence. Eos and Stop are the model's or the request's own
// stopping condition; MaxTokens is the budget or the context running out;
// Cancelled is the client's. "Skipped" is not a state: a cancelled sequence
// frees its blocks immediately, it does not idle waiting for anyone.
enum class SequenceOutcome { Running, Eos, Stop, MaxTokens, Cancelled };

// One request's position in the scheduler: how far its prompt has been fed,
// how many tokens it has produced, and which blocks its KV occupies.
//
// Prefill is chunked because that is what makes concurrency possible later:
// the prompt is fed in slices so several sequences can take turns instead of
// one holding the executor for its whole prompt. The state machine is pure
// bookkeeping -- nothing here calls a model, so it is testable on its own.
class Sequence {
public:
    // `max_new_tokens` and `context_length` are the request's own bounds;
    // `prompt_length` is how many prompt tokens will be fed in total;
    // `reserved_tokens` is what admission sets aside for it, and the
    // constructor reserves that much up front -- a sequence that runs out of
    // blocks mid-decode has no checkpoint to retreat to. `prompt_fed` starts at
    // 0, or at `prompt_length` for a sequence whose KV the caller already
    // produced (a cache hit). Prefer admit().
    Sequence(int id, BlockManager* manager, int prompt_length,
             int max_new_tokens, int context_length, int reserved_tokens = 0,
             int prompt_fed = 0);

    int id() const { return id_; }
    SequenceOutcome outcome() const { return outcome_; }
    bool finished() const { return outcome_ != SequenceOutcome::Running; }

    int prompt_length() const { return prompt_length_; }
    int max_new_tokens() const { return max_new_tokens_; }
    int context_length() const { return context_length_; }
    int prompt_fed() const { return prompt_fed_; }
    // A prompt position the next prefill chunk must end at, so the caller can
    // take a checkpoint there (0 for none). Cleared by the caller once reached.
    int stop_at() const { return stop_at_; }
    void set_stop_at(int position) { stop_at_ = position; }
    int generated() const { return generated_; }
    int context_used() const { return prompt_length_ + generated_; }
    const BlockTable& blocks() const { return table_; }

    // Whether this sequence can be handed more work: its prompt is still being
    // fed, or afterwards both its token budget and its context leave room for
    // another token. The one definition -- the scheduler selects by it and ends
    // by it, so the two cannot disagree about a sequence being finished.
    bool has_work() const {
        if (prompt_fed_ < prompt_length_) return true;
        return generated_ < max_new_tokens_ && context_used() < context_length_;
    }

    // Records that `tokens` prompt tokens were fed; the scheduler sizes the
    // chunk, so this reports what was fed rather than asking for a chunk. False
    // when the count would run past the prompt.
    bool advance_prefill(int tokens);

    // Advances past one decode step that produced a token (or was rejected by
    // a stopping condition). `tokens` is how many tokens this step consumed:
    // 1 for plain decode, more for a verified speculative step. False when the
    // step would overrun the token budget or the context -- which the scheduler
    // never hands out, so Scheduler::advance treats a false here as a contract
    // violation rather than a sequence ending.
    bool advance_decode(int tokens);

    // Records how the sequence ended and releases its blocks at once: a
    // finished sequence holds no KV, shared blocks included.
    void finish(SequenceOutcome outcome);

    // Forks `other`'s prefix into this sequence before it has fed a token.
    // `other` must have fully prefed its prompt. The fork trades this
    // sequence's own reservation for the shared blocks plus the rest of it,
    // so a fork costs the tail block instead of a re-prefill.
    bool share_prefix(const Sequence& other);

private:
    int id_;
    BlockManager* manager_;
    int prompt_length_;
    int prompt_fed_ = 0;
    int stop_at_ = 0;
    int max_new_tokens_;
    int context_length_;
    int generated_ = 0;
    int reserved_tokens_ = 0;  // tokens admission set aside, as a total
    SequenceOutcome outcome_ = SequenceOutcome::Running;
    BlockTable table_;
};

// The admission decision, separated from the queue so it can be reasoned
// about: a sequence is admitted only if the pool can hold its prompt and at
// least one token of output, and only if there is room under the sequence cap.
// Nothing is allocated on rejection.
struct AdmissionLimits {
    int max_sequences = 1;       // how many run at once
    int min_decode_headroom = 1; // tokens reserved past the prompt; best effort
                                 // when the context leaves less room than this

    // The cap rule, so admission and forking cannot drift apart.
    bool allows(int active_sequences) const {
        return active_sequences < max_sequences;
    }
};

// Reserves the prompt plus the minimum decode headroom immediately, so a
// sequence cannot be admitted and then stall for want of one block. Returns
// nullopt, without side effects, when it does not fit, or when a prompt that is
// already in KV would have nothing left to hand out. `prompt_fed` is the
// prefix the caller put into KV itself.
std::optional<Sequence> admit(BlockManager* manager, int id,
                              int prompt_length, int max_new_tokens,
                              int context_length, int active_sequences,
                              const AdmissionLimits& limits,
                              const char** error = nullptr,
                              int prompt_fed = 0);
}  // namespace instinct::scheduler