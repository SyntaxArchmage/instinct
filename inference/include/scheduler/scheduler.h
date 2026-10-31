#pragma once

#include "scheduler/kv_blocks.h"
#include "scheduler/sequence.h"

#include <optional>
#include <vector>

namespace instinct::scheduler {
// One unit of model work the scheduler has picked for the executor. The
// executor feeds prompt tokens for Prefill (`tokens` of them, starting at
// `prompt_offset`) or runs `tokens` decode steps' worth of KV for Decode, then
// calls Scheduler::advance(). The scheduler never calls a model itself.
struct WorkItem {
    enum class Kind { Prefill, Decode };
    int sequence = 0;
    Kind kind = Kind::Prefill;
    int tokens = 0;         // prompt tokens to feed, or decode tokens consumed
    int prompt_offset = 0;  // where the chunk starts within the prompt
};

// Admission, selection and completion for several sequences sharing one block
// pool. Selection is round-robin over whatever is runnable, so one long prompt
// cannot hold the executor while short requests wait -- that interleaving is
// the whole point of chunked prefill, and it is only bookkeeping, so it is
// testable without a model.
class Scheduler {
public:
    // `prefill_chunk` caps how many prompt tokens one step feeds.
    Scheduler(BlockManager* manager, int prefill_chunk,
              AdmissionLimits limits = {});

    // Tries to admit a request. Returns its id, or nullopt with `error` set
    // and nothing allocated.
    std::optional<int> submit(int prompt_length, int max_new_tokens,
                              int context_length, const char** error = nullptr);

    // The next unit of work, or nullopt when nothing is runnable. A sequence
    // admitted with a fully fed prompt decodes; one still prefilling is fed
    // its next chunk.
    std::optional<WorkItem> step();

    // Records that the executor did `tokens` for `id` (the WorkItem's count).
    // False when the step would overrun the sequence's budget or context; the
    // caller then finishes it.
    bool advance(int id, int tokens);

    // Ends a sequence and releases its blocks.
    void finish(int id, SequenceOutcome outcome);

    // Forks the fully prefed `source` into a new sequence that continues from
    // the fork's prompt (group sampling / spec branches).
    std::optional<int> fork(int source, const char** error = nullptr);

    int active() const { return static_cast<int>(sequences_.size()); }
    const Sequence* find(int id) const;

private:
    int index_of(int id) const;
    int add(Sequence sequence);
    std::optional<WorkItem> work_for(Sequence& sequence);

    BlockManager* manager_;
    int prefill_chunk_;
    AdmissionLimits limits_;
    std::vector<Sequence> sequences_;
    int next_id_ = 0;
    // Selection cursor: the index to look at first, so successive steps visit
    // different sequences instead of always starting at the front.
    std::size_t cursor_ = 0;
};
}  // namespace instinct::scheduler