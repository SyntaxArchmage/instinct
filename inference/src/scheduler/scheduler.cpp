#include "scheduler/scheduler.h"

#include "detail.h"

#include <algorithm>

namespace instinct::scheduler {
namespace {
using detail::refuse;
using detail::require;
}  // namespace

bool parse_serve_mode(std::string_view text, ServeMode* out) {
    if (text == "foreground") {
        *out = ServeMode::Foreground;
        return true;
    }
    if (text == "background") {
        *out = ServeMode::Background;
        return true;
    }
    return false;
}

Scheduler::Scheduler(BlockManager* manager, int prefill_chunk,
                     AdmissionLimits limits, ServeMode mode,
                     int background_prefill_chunk)
    : manager_(manager), prefill_chunk_(prefill_chunk), limits_(limits),
      mode_(mode), background_prefill_chunk_(background_prefill_chunk) {
    require(background_prefill_chunk > 0,
            "scheduler: background_prefill_chunk must be positive");
    require(manager != nullptr, "scheduler: Scheduler needs a manager");
    require(prefill_chunk > 0, "scheduler: prefill_chunk must be positive");
    // The cap bounds the vector, so reserving it once keeps every later submit
    // from reallocating -- which would also invalidate the Sequence* that
    // `find` returns.
    sequences_.reserve(std::max(1, limits_.max_sequences));
}

std::optional<int> Scheduler::submit(const AdmissionRequest& request,
                                     const char** error) {
    // The sequence cap counts live sequences only; a finished one has already
    // given its blocks and its slot back.
    auto admitted = admit(manager_, next_id_, request.prompt_length,
                          request.max_new_tokens, request.context_length, active(),
                          limits_, error, request.prompt_fed);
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

bool Scheduler::stop_prefill_at(int id, int position) {
    const int index = index_of(id);
    if (index < 0) return false;
    Sequence& sequence = sequences_[static_cast<std::size_t>(index)];
    if (position <= sequence.prompt_fed() || position >= sequence.prompt_length()) return false;
    sequence.set_stop_at(position);
    return true;
}

const Sequence* Scheduler::find(int id) const {
    const int index = index_of(id);
    return index < 0 ? nullptr : &sequences_[static_cast<std::size_t>(index)];
}

std::optional<WorkItem> Scheduler::work_for(Sequence& sequence) {
    WorkItem item;
    item.sequence_id = sequence.id();
    const int fed = sequence.prompt_fed();
    if (fed < sequence.prompt_length()) {
        const int remaining = sequence.prompt_length() - fed;
        int chunk = mode_ == ServeMode::Background
                        ? std::min(remaining, background_prefill_chunk_)
                        : std::min(remaining, prefill_chunk_);
        if (sequence.stop_at() > fed) chunk = std::min(chunk, sequence.stop_at() - fed);
        item.kind = WorkItem::Kind::Prefill;
        item.tokens = chunk;
        item.prompt_offset = fed;
        return item;
    }
    if (sequence.has_work()) {
        item.kind = WorkItem::Kind::Decode;
        item.tokens = 1;
        return item;
    }
    // Nothing left to do: the prompt is fed and the budget spent. advance()
    // ends such a sequence on the step that spent it, so this is unreachable
    // in a well-driven loop.
    return std::nullopt;
}

std::size_t Scheduler::next_cursor(std::size_t index) const {
    return index + 1 == sequences_.size() ? 0 : index + 1;
}

std::optional<WorkItem> Scheduler::step() {
    const std::size_t count = sequences_.size();
    // Two straight runs from the cursor instead of `%` per iteration: the
    // modulus is a division, and this is the per-step hot path.
    for (std::size_t index = cursor_; index < count; ++index) {
        auto item = work_for(sequences_[index]);
        if (!item) continue;
        cursor_ = next_cursor(index);
        return item;
    }
    for (std::size_t index = 0; index < cursor_; ++index) {
        auto item = work_for(sequences_[index]);
        if (!item) continue;
        cursor_ = next_cursor(index);
        return item;
    }
    return std::nullopt;
}

void Scheduler::step_batch(int max, std::vector<WorkItem>& out) {
    out.clear();
    if (max <= 0) return;
    const std::size_t count = sequences_.size();
    if (count == 0) return;
    const std::size_t limit = static_cast<std::size_t>(max);
    out.reserve(std::min(limit, count));

    // Count pending prompt chunks so a mixed wave can coalesce them: with two
    // or more sequences still prefilling, every pending prefill gets its slot
    // ahead of ready decodes (up to max), so a burst that starts with one
    // admitted request does not ramp one prefill per group with narrow decodes
    // between them. Zero or one pending prefill keeps the original policy byte
    // for byte below.
    std::size_t prefill_count = 0;
    std::size_t index = cursor_;
    for (std::size_t visited = 0; visited < count; ++visited) {
        if (auto item = work_for(sequences_[index]);
            item && item->kind == WorkItem::Kind::Prefill) {
            ++prefill_count;
        }
        index = next_cursor(index);
    }
    if (prefill_count >= 2) {
        bool all_completing = true;
        index = cursor_;
        for (std::size_t visited = 0;
             visited < count && out.size() < limit; ++visited) {
            if (auto item = work_for(sequences_[index]);
                item && item->kind == WorkItem::Kind::Prefill) {
                const Sequence& sequence = sequences_[index];
                if (sequence.prompt_fed() + item->tokens !=
                    sequence.prompt_length()) {
                    all_completing = false;
                }
                out.push_back(*item);
                cursor_ = next_cursor(index);
            }
            index = next_cursor(index);
        }
        if (out.size() >= limit) return;
        // A wave whose collected prefills all complete their prompts is
        // returned as a prefill-only group: no ready decode is padded into
        // the spare slots, so every sequence finishes its prompt together and
        // the full-width decode wave starts without a narrow ramp step.
        if (out.size() >= 2 && all_completing) return;
        // Partial-prefill groups keep iter-33's decode fill so long prompts
        // cannot starve ready decodes. Sequences already emitted as Prefill
        // still report Prefill until the caller advances them, so this pass
        // naturally skips them.
        index = cursor_;
        for (std::size_t visited = 0;
             visited < count && out.size() < limit; ++visited) {
            if (auto item = work_for(sequences_[index]);
                item && item->kind == WorkItem::Kind::Decode) {
                out.push_back(*item);
            }
            index = next_cursor(index);
        }
        cursor_ = index;
        return;
    }

    // One prefill chunk gets a slot whenever prefill work exists, so a
    // decode-only stream cannot starve a new request. The scan starts at the
    // cursor, so the oldest turn wins; the decode fill starts after it.
    index = cursor_;
    for (std::size_t visited = 0; visited < count; ++visited) {
        if (auto item = work_for(sequences_[index]);
            item && item->kind == WorkItem::Kind::Prefill) {
            out.push_back(*item);
            cursor_ = next_cursor(index);
            break;
        }
        index = next_cursor(index);
    }
    if (out.size() >= limit) return;

    index = cursor_;
    for (std::size_t visited = 0;
         visited < count && out.size() < limit; ++visited) {
        // Reuse work_for so a decode item's shape has one builder; prefill
        // items are filtered out and already represented by the slot above.
        if (auto item = work_for(sequences_[index]);
            item && item->kind == WorkItem::Kind::Decode) {
            out.push_back(*item);
        }
        index = next_cursor(index);
    }
    cursor_ = index;
}

void Scheduler::remove_at(std::size_t index, SequenceOutcome outcome) {
    sequences_[index].finish(outcome);
    // Swapping with the last one makes this O(1) -- round-robin needs a set,
    // not an order -- but it invalidates any Sequence* the caller holds.
    if (index + 1 != sequences_.size()) {
        sequences_[index] = std::move(sequences_.back());
    }
    sequences_.pop_back();
    if (cursor_ >= sequences_.size()) cursor_ = 0;
}

std::optional<SequenceOutcome> Scheduler::advance(const WorkItem& item,
                                                  int tokens) {
    const int index = index_of(item.sequence_id);
    require(index >= 0, "scheduler: advance of an unknown sequence");
    require(tokens >= 0 && tokens <= item.tokens,
            "scheduler: advance past the work item's token count");
    const auto slot = static_cast<std::size_t>(index);
    Sequence& sequence = sequences_[slot];
    // The scheduler decided this step's phase in step(); trusting the caller's
    // memory of it instead would let a re-chunked prefill be booked as decode
    // and quietly corrupt the generated count.
    const bool prefilling = sequence.prompt_fed() < sequence.prompt_length();
    require(prefilling == (item.kind == WorkItem::Kind::Prefill),
            "scheduler: work item kind does not match the sequence's phase");
    const bool applied = prefilling ? sequence.advance_prefill(tokens)
                                    : sequence.advance_decode(tokens);
    // Unreachable for a caller that reports what step() handed out: work_for
    // never sizes a step past the budget or the context. Anything else is a
    // contract violation, not a sequence ending.
    require(applied, "scheduler: the step overruns the budget or the context");
    // The step this call booked was the last one: the sequence is out of prompt
    // and budget, and there is nothing to hand out for it again. Ending it here
    // -- rather than on some later poll -- is what tells the caller, in the one
    // call that caused it, that its session is done.
    if (sequence.has_work()) return std::nullopt;
    remove_at(slot, SequenceOutcome::MaxTokens);
    return SequenceOutcome::MaxTokens;
}

void Scheduler::finish(int id, SequenceOutcome outcome) {
    const int index = index_of(id);
    require(index >= 0, "scheduler: finish of an unknown sequence");
    remove_at(static_cast<std::size_t>(index), outcome);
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