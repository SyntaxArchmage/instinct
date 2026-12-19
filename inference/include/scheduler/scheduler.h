#pragma once

#include "scheduler/kv_blocks.h"
#include "scheduler/sequence.h"

#include <optional>
#include <string_view>
#include <vector>

namespace instinct::scheduler {
// One unit of model work the scheduler has picked for the executor. The
// executor feeds prompt tokens for Prefill (`tokens` of them, starting at
// `prompt_offset`) or runs `tokens` decode steps' worth of KV for Decode, then
// calls Scheduler::advance(). The scheduler never calls a model itself.
//
// A WorkItem describes one sequence. step() returns one at a time; step_batch()
// returns a small round-robin group for one executor step: when two or more
// sequences are prefilling, their pending prefill chunks fill the group ahead
// of any ready decodes (up to max), and if every collected chunk completes its
// prompt the group is prefill-only; otherwise one prefill chunk goes first when
// prefill work exists, then decodes. The executor advances every item in the
// group; prefill items run one at a time, decodes may run as one group
// forward.
struct WorkItem {
    enum class Kind { Prefill, Decode };
    int sequence_id = -1;
    Kind kind = Kind::Prefill;
    int tokens = 0;         // prompt tokens to feed, or decode tokens consumed
    // Where the chunk starts within the prompt. The caller knows the prompt
    // length it submitted, so "this chunk completes the prompt" -- and
    // therefore that it must ask for logits -- is a comparison against that.
    int prompt_offset = 0;
};

// What to admit. Named fields because admission's bounds are adjacent
// integers, and a swapped pair (prompt length vs max_new_tokens) would be
// silent until the sequence ran out of room.
struct AdmissionRequest {
    int prompt_length = 0;
    // How many of the prompt's tokens are already in KV: 0 for a fresh prompt,
    // or a cache-hit prefix the caller cloned its state from. The sequence
    // starts at the chunk after them, so a fully matched prompt decodes
    // immediately.
    int prompt_fed = 0;
    int max_new_tokens = 0;
    int context_length = 0;
};

// Which serving path the executor runs. Foreground is the default serving
// policy; background is the throughput-first path for unattended work. This
// step only carries the choice: both values run the same policy until later
// steps diverge them one measured change at a time.
enum class ServeMode { Foreground, Background };

// Parses "foreground" or "background". Returns false, leaving *out unchanged,
// for any other text.
bool parse_serve_mode(std::string_view text, ServeMode* out);

// Admission, selection and completion for several sequences sharing one block
// pool. Selection is round-robin over whatever is runnable, so one long prompt
// cannot hold the executor while short requests wait -- that interleaving is
// what makes chunked prefill worth doing, and it is only bookkeeping, so it is
// testable without a model.
//
// Round-robin equalizes turns, not work: a prefill chunk and a decode step cost
// very different amounts. That is the right first policy (it is what produces
// the interleaving above), but it means a decode-only sequence waits a whole
// prefill chunk when its turn comes after one. step_batch() gives a mixed
// group with a single prefiller one prefill chunk then decodes, coalesces two
// or more pending prefill chunks ahead of decodes into one group, and returns
// an all-completing multi-prefill wave prefill-only (not padded with decodes)
// so the prefills finish before the full-width decode wave begins; token-budget
// fairness is the next policy seam.
//
// Thread model: not thread-safe, and every call must happen on the executor
// thread. Admission happens on the connection thread today; wiring this in
// means admission has to arrive on the executor too (the server's TaskQueue
// mutex is where that boundary already lives), not a lock added around this
// class.
class Scheduler {
public:
    // `prefill_chunk` caps how many prompt tokens one step feeds. `mode`
    // selects the serving path; it defaults to the foreground policy.
    Scheduler(BlockManager* manager, int prefill_chunk,
              AdmissionLimits limits = {},
              ServeMode mode = ServeMode::Foreground,
              int background_prefill_chunk = 128);

    ServeMode mode() const { return mode_; }

    // Tries to admit a request. Returns its id, or nullopt with `error` set
    // and nothing allocated. A request whose prompt is already in KV carries
    // `prompt_fed`: the sequence then starts at the chunk after it, which is
    // how a prompt-cache hit skips the work it already paid for. The blocks are
    // reserved as if the whole prompt had to be fed -- the pool is the caller's
    // claim about memory, not a record of which tokens were computed.
    std::optional<int> submit(const AdmissionRequest& request,
                              const char** error = nullptr);

    // The next unit of work, or nullopt when nothing is runnable.
    std::optional<WorkItem> step();

    // Hands out up to `max` work items for one executor step, in round-robin
    // order. When two or more sequences have pending prompt chunks, up to max
    // Prefill items are collected first (even alongside ready decodes); if
    // every collected prefill completes its prompt the group is returned
    // prefill-only without padding spare slots with decodes, otherwise any
    // remaining slots carry Decode items. When zero or one sequence is
    // prefilling, the original one-prefill-slot-then-decodes order applies.
    // A group may therefore carry multiple prefill chunks when multiple
    // sequences are prefilling. Prefill gets a slot every group, so a
    // decode-only stream cannot starve a new request; with max == 1 it
    // degenerates to prefill-first. At most one item per sequence. `out` is
    // cleared first; the caller must advance() every item before the next call
    // (a group is one in-flight hand-out window).
    void step_batch(int max, std::vector<WorkItem>& out);

    // Records that the executor did `tokens` for the item step()/step_batch()
    // handed out. The item is the contract: the scheduler refuses a count
    // larger than the item's own, and refuses an item whose kind no longer
    // matches the sequence's phase (a prefill step reported after the prompt
    // already completed, say).
    //
    // Returns nullopt while the sequence has work left, and the outcome when
    // this step was its last -- in which case the sequence is already gone from
    // the set and its blocks are back in the pool, and the caller only has a
    // session and a response left to close. A step that would overrun the
    // budget or the context throws: a caller that reports what step() handed
    // out never produces one.
    std::optional<SequenceOutcome> advance(const WorkItem& item, int tokens);

    // Ends a sequence and releases its blocks. Only a terminal outcome is
    // accepted (not Running).
    void finish(int id, SequenceOutcome outcome);

    // Forks the fully prefed `source` into a new sequence that continues from
    // the fork's prompt (group sampling / spec branches).
    std::optional<int> fork(int source, const char** error = nullptr);

    // Makes the sequence's next prefill chunk end exactly at prompt position
    // `position` (the one after the tokens already fed, and before the end of the
    // prompt). False when the sequence is gone or the position is behind it.
    bool stop_prefill_at(int id, int position);

    int active() const { return static_cast<int>(sequences_.size()); }
    const Sequence* find(int id) const;

private:
    int index_of(int id) const;
    int add(Sequence sequence);
    std::optional<WorkItem> work_for(Sequence& sequence);
    std::size_t next_cursor(std::size_t index) const;
    // Shared removal: finish the outcome, swap the last one in, clamp the
    // cursor. Invalidates every Sequence* the caller holds.
    void remove_at(std::size_t index, SequenceOutcome outcome);

    BlockManager* manager_;
    int prefill_chunk_;
    AdmissionLimits limits_;
    ServeMode mode_;
    int background_prefill_chunk_;
    std::vector<Sequence> sequences_;
    int next_id_ = 0;
    // Selection cursor: the index to look at first, so successive steps visit
    // different sequences instead of always starting at the front.
    std::size_t cursor_ = 0;
};
}  // namespace instinct::scheduler