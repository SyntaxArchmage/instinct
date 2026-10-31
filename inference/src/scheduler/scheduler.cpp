#include "scheduler/scheduler.h"

#include "detail.h"

#include <algorithm>

namespace instinct::scheduler {
namespace {
using detail::refuse;
using detail::require;
}  // namespace

Scheduler::Scheduler(BlockManager* manager, int prefill_chunk,
                     AdmissionLimits limits)
    : manager_(manager), prefill_chunk_(prefill_chunk), limits_(limits) {
    require(manager != nullptr, "scheduler: Scheduler needs a manager");
    require(prefill_chunk > 0, "scheduler: prefill_chunk must be positive");
    // The cap bounds the vector, so reserving it once keeps every later submit
    // from reallocating -- which would also invalidate the ids it hands out.
    sequences_.reserve(std::max(1, limits_.max_sequences));
}

std::optional<int> Scheduler::submit(int prompt_length, int max_new_tokens,
                                     int context_length, const char** error) {
    // The sequence cap counts live sequences only; a finished one has already
    // given its blocks and its slot back.
    auto admitted = admit(manager_, next_id_, prompt_length, max_new_tokens,
                          context_length, active(), limits_, error);
    if (!admitted) return std::nullopt;
    return add(std::move(*admitted));
}

int Scheduler::add(Sequence sequence) {
    sequences_.push_back(std::move(sequence));
    ++next_id_;
    return sequences_.back().id();
}

int Scheduler::index_of(int id) const {
    for (std::size_t index = 0; index < sequences_.size(); ++index) {
        if (sequences_[index].id() == id) return static_cast<int>(index);
    }
    return -1;
}

const Sequence* Scheduler::find(int id) const {
    const int index = index_of(id);
    return index < 0 ? nullptr : &sequences_[static_cast<std::size_t>(index)];
}

std::optional<WorkItem> Scheduler::work_for(Sequence& sequence) {
    WorkItem item;
    item.sequence = sequence.id();
    if (sequence.prompt_fed() < sequence.prompt_length()) {
        const int remaining = sequence.prompt_length() - sequence.prompt_fed();
        item.kind = WorkItem::Kind::Prefill;
        item.tokens = std::min(remaining, prefill_chunk_);
        item.prompt_offset = sequence.prompt_fed();
        return item;
    }
    if (sequence.generated() < sequence.max_new_tokens()) {
        item.kind = WorkItem::Kind::Decode;
        item.tokens = 1;
        return item;
    }
    // Nothing left to do: the caller must finish it, not step it again.
    return std::nullopt;
}

std::optional<WorkItem> Scheduler::step() {
    const std::size_t count = sequences_.size();
    if (count == 0) return std::nullopt;
    // Two straight runs from the cursor instead of `%` per iteration: the
    // modulus is a division, and this is the per-step hot path.
    for (std::size_t index = cursor_; index < count; ++index) {
        auto item = work_for(sequences_[index]);
        if (!item) continue;
        cursor_ = index + 1 == count ? 0 : index + 1;
        return item;
    }
    for (std::size_t index = 0; index < cursor_; ++index) {
        auto item = work_for(sequences_[index]);
        if (!item) continue;
        cursor_ = index + 1;
        return item;
    }
    return std::nullopt;
}

bool Scheduler::advance(int id, int tokens) {
    const int index = index_of(id);
    require(index >= 0, "scheduler: advance of an unknown sequence");
    Sequence* sequence = &sequences_[static_cast<std::size_t>(index)];
    // A prefill step feeds prompt tokens; once the prompt is complete the same
    // call path becomes a decode step. Deciding from the sequence state (not
    // the caller's memory of the work item) keeps the two in step.
    if (sequence->prompt_fed() < sequence->prompt_length()) {
        return sequence->advance_prefill(tokens);
    }
    return sequence->advance_decode(tokens);
}

void Scheduler::finish(int id, SequenceOutcome outcome) {
    const int index = index_of(id);
    require(index >= 0, "scheduler: finish of an unknown sequence");
    auto slot = static_cast<std::size_t>(index);
    sequences_[slot].finish(outcome);
    // Drop it at once: a finished sequence must not keep a slot or a cursor
    // position, and holding it would make `active()` a lie. Swapping with the
    // last one makes this O(1) -- round-robin needs a set, not an order.
    if (slot + 1 != sequences_.size()) {
        sequences_[slot] = std::move(sequences_.back());
    }
    sequences_.pop_back();
    if (cursor_ >= sequences_.size()) cursor_ = 0;
}

std::optional<int> Scheduler::fork(int source, const char** error) {
    const Sequence* origin = find(source);
    if (origin == nullptr) return refuse(error, "unknown sequence");
    if (origin->prompt_fed() != origin->prompt_length()) {
        return refuse(error, "sequence has not finished its prompt");
    }
    if (!limits_.allows(active())) return refuse(error, "sequence limit reached");
    // The fork continues `origin`'s prompt, so it starts where origin is and
    // only needs room for its own output (the prompt's blocks are shared). The
    // context still caps it, exactly as it would have capped admission.
    const int reserved = std::min(origin->prompt_length() + origin->max_new_tokens(),
                                  origin->context_length());
    Sequence forked(next_id_, manager_, origin->prompt_length(),
                    origin->max_new_tokens(), origin->context_length(), reserved);
    if (!forked.share_prefix(*origin)) return refuse(error, "kv pool exhausted");
    return add(std::move(forked));
}
}  // namespace instinct::scheduler