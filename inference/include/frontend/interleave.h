#pragma once

#include "frontend/generate.h"

#include "scheduler/scheduler.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instinct::frontend {
// What one InterleavedSessions::run_once() did.
enum class InterleavedEvent {
    Idle,        // nothing admitted is runnable
    Progressed,  // a prompt chunk was fed or a token was sampled
    Finished,    // a sequence ended; its result is in the caller's out-param
    Cancelled,   // the client's cancel predicate or token sink stopped it
    Failed,      // a model call failed; that sequence was released
};

// A sequence that reached its end. Its session is already gone from the driver.
// The GenerateResult is what the serial driver returns too, so a server can
// serialize or time this path with the same code.
struct InterleavedResult {
    int sequence_id = -1;
    GenerateResult result;
    // Prompt tokens this sequence actually fed the model: 0 for a cache hit
    // that covered the whole prompt, fewer than the prompt's length when a
    // cancellation stopped it partway. Reporting the request's prompt length
    // instead would claim work that never happened.
    int prompt_fed = 0;
    // The model call failed rather than the sequence ending on its own. A
    // server must answer 5xx instead of a truncated result, and the scheduler
    // still releases the blocks (the outcome it records is Cancelled, which is
    // all its vocabulary offers).
    bool failed = false;
    std::string error;  // the model's reason, when failed
};

// Runs several sessions through a Scheduler so their prompt chunks interleave:
// a long prompt no longer holds the model while short requests wait. This is
// the executor side of the scheduler -- it owns the Sessions (and therefore
// each sequence's model state), while the Scheduler owns admission, block
// bookkeeping and which sequence goes next.
//
// The scheduler is not thread-safe, so every call here must come from the
// executor thread. The driver makes one forward call per run_once(), never a
// batch: interleaving is what a serial backend can offer today.
//
// Tokens must be identical to the serial driver (generate_stream): chunking a
// prompt does not change the KV it produces, so the logits at the end of the
// prompt, and every greedy token after them, are the same. The test asserts it.
// Timings are likewise per sequence: prefill_ns and decode_ns count only the
// completed calls made for that sequence, so a server can report prompt_ms /
// predicted_ms unchanged even though other sequences ran in between. Serial's
// prefill_ns also contains the per-chunk cancel checks; here it is model time
// only, which is why the two are the same up to a few microseconds, not equal.
//
// Not here yet: speculative decode (the MTP driver owns its own loop and is
// refused at submit). A prompt-cache hit is supported through submit()'s
// `prefix_source`: the state is cloned and the scheduler starts after the
// adopted prefix. What is still missing is the other half of that cache -- the
// block-level one, whose adoption would have to move pool block ids into the
// sequence's table (design 11 still lists that primitive as OPEN).
template <typename ModelT>
class InterleavedSessions {
public:
    // Called after each sampled token; returning false cancels that sequence
    // (a disconnected client). Exceptions propagate.
    using TokenSink = std::function<bool(int sequence_id, const StepResult&)>;
    // Called once, after the sequence's last prompt chunk is fed and before its
    // first token is sampled. At that instant the session is a completed prompt
    // with nothing generated -- the only shape a prompt cache accepts -- so the
    // server clones it into the cache here. Polling cannot do this: the next
    // step() generates a token and the state stops being a valid source. The
    // session is handed over rather than left to be found by id: it is the
    // value the sink needs, and the driver already has it.
    using PromptSink =
        std::function<void(int sequence_id, const Session<ModelT>& session)>;
    // Checked before each prompt chunk and each decode step, so a disconnect
    // stops within one chunk instead of after the whole prompt -- the same
    // granularity GenerateRequest::cancel promises the serial driver.
    using CancelCheck = std::function<bool(int sequence_id)>;

    // `scheduler` must outlive the driver and must not be driven by anyone else
    // while it is used here. Requires a non-null scheduler.
    InterleavedSessions(const ModelT& model, scheduler::Scheduler* scheduler,
                        TokenSink on_token = {}, CancelCheck cancel = {},
                        PromptSink on_prompt = {})
        : model_(model),
          scheduler_(scheduler),
          on_token_(std::move(on_token)),
          cancel_(std::move(cancel)),
          on_prompt_(std::move(on_prompt)) {
        if (scheduler_ == nullptr) {
            throw std::invalid_argument("interleaved sessions need a scheduler");
        }
    }

    // Admits a request: creates its Session and asks the scheduler for a slot.
    // Returns the sequence id, or nullptr error set and nothing held.
    // Speculative requests are refused: the MTP driver owns its own decode loop.
    //
    // `prefix_source`, when given, is a session whose completed prompt is a
    // prefix of this request (a prompt-cache hit). Its state is cloned into the
    // new session and the scheduler starts after the adopted tokens, so the
    // matched prefix is not re-run. `reused` reports how many tokens came from
    // it (0 when there was no source); a source that does not match the request
    // is refused rather than silently re-prefilled.
    //
    // The error channel is a std::string because the messages are assembled at
    // runtime (a rejected request, a model's reason for a failed clone); a
    // `const char**` would hand out a pointer into a string that dies here.
    std::optional<int> submit(const GenerateRequest& request,
                              std::string* error = nullptr,
                              const Session<ModelT>* prefix_source = nullptr,
                              std::uint32_t* reused = nullptr) {
        if (reused != nullptr) *reused = 0;
        if (request.speculative) {
            return refuse(error, "interleaved sessions do not drive MTP");
        }
        // The same request contract the serial driver enforces, so a request
        // generate_stream accepts is not quietly refused here.
        if (!validate_request(request, error)) return std::nullopt;
        const int prefix_len = prefix_source == nullptr ? 0 : prefix_source->position();
        if (prefix_len > request.prompt_len) {
            return refuse(error, "cached prompt is not a request prefix");
        }
        // The session is built and adopted before admission, so a source that
        // does not actually match the request never holds a block or a slot:
        // adopt_prefilled verifies the token fingerprint against the prefix.
        std::optional<Slot> pending;
        try {
            // The prompt is copied, not borrowed: the sequence outlives the
            // caller's request and its chunks are fed across many steps.
            pending.emplace(model_, request);
        } catch (const std::exception& exception) {
            if (error != nullptr) *error = exception.what();
            return std::nullopt;
        }
        if (prefix_len > 0) {
            // A source that covers the whole prompt is a completed prompt; a
            // shorter one is only a prefix the scheduler will finish feeding,
            // so the session stays open for those chunks.
            const bool adopted =
                prefix_len == request.prompt_len
                    ? pending->session.adopt_prefilled(
                          *prefix_source, pending->prompt(), prefix_len, error)
                    : pending->session.adopt_prefix(
                          *prefix_source, pending->prompt(), prefix_len, error);
            if (!adopted) return std::nullopt;
        }
        // The scheduler's refusals are all literals, so it speaks `const char**`;
        // the frontend's channel is a std::string, so the message is copied
        // here rather than handing the caller a pointer into this frame.
        const char* scheduler_error = nullptr;
        auto id = scheduler_->submit(
            {request.prompt_len, prefix_len, request.max_new_tokens,
             static_cast<int>(model_.config().context_length)},
            &scheduler_error);
        if (!id) {
            if (error != nullptr && scheduler_error != nullptr) {
                *error = scheduler_error;
            }
            return std::nullopt;
        }
        sessions_.emplace(*id, std::move(*pending));
        if (reused != nullptr) *reused = static_cast<std::uint32_t>(prefix_len);
        return id;
    }

    // Performs one unit of work: the next prompt chunk, one decode token, or the
    // release of a sequence that has ended. On Finished, the caller's `finished`
    // out-param holds that sequence's result.
    InterleavedEvent run_once(InterleavedResult* finished = nullptr,
                              std::string* error = nullptr) {
        auto item = scheduler_->step();
        if (!item) return InterleavedEvent::Idle;
        const auto entry = sessions_.find(item->sequence_id);
        if (entry == sessions_.end()) {
            throw std::invalid_argument(
                "interleaved sessions: scheduler handed out an unknown sequence");
        }
        if (cancel_ && cancel_(entry->first)) {
            drop(entry, FinishReason::Cancelled, finished);
            return InterleavedEvent::Cancelled;
        }
        Slot& slot = entry->second;
        if (item->kind == scheduler::WorkItem::Kind::Prefill) {
            const bool last = item->prompt_offset + item->tokens == slot.prompt_len();
            const auto started = std::chrono::steady_clock::now();
            const bool ok = slot.session.prefill(slot.prompt() + item->prompt_offset,
                                                 item->tokens, last, error);
            // Only a completed call is charged, matching the serial driver: it
            // discards the whole result on a model failure, so a failed chunk's
            // time is never observable there either.
            if (ok) {
                slot.prefill_ns += elapsed_ns(started);
                slot.prompt_fed += item->tokens;
            }
            if (!ok) {
                drop(entry, FinishReason::Cancelled, finished);
                return InterleavedEvent::Failed;
            }
            // Normally a prefill step cannot end a sequence, but the contract
            // allows it (a prompt exactly filling the context), so the outcome
            // is honoured rather than assumed away: discarding it would leave
            // the session in the map while the scheduler had already freed its
            // blocks.
            if (auto outcome = scheduler_->advance(*item, item->tokens)) {
                drop(entry, finish_reason_of(*outcome), finished);
                return InterleavedEvent::Finished;
            }
            // The prompt is complete and the sequence is still live: this is
            // the one instant its state is a cache-valid source.
            if (last && on_prompt_) on_prompt_(entry->first, slot.session);
            return InterleavedEvent::Progressed;
        }
        StepResult step;
        const auto started = std::chrono::steady_clock::now();
        const bool ok = slot.session.step(&step, error);
        // Same rule as prefill: a failed step contributes no time.
        if (ok) slot.decode_ns += elapsed_ns(started);
        if (!ok) {
            drop(entry, FinishReason::Cancelled, finished);
            return InterleavedEvent::Failed;
        }
        // A terminal token is sampled from the current logits and never
        // decoded; the serial driver counts steps the same way.
        if (!step.done) ++slot.decode_steps;
        if (on_token_ && !on_token_(entry->first, step)) {
            drop(entry, FinishReason::Cancelled, finished);
            return InterleavedEvent::Cancelled;
        }
        // The session's own ending is the reason the client asked for, so it
        // wins: booking the token through advance() and then letting the
        // scheduler's budget relabel an EOS as MaxTokens would be a lie.
        if (slot.session.finished()) {
            drop(entry, slot.session.finish_reason(), finished);
            return InterleavedEvent::Finished;
        }
        // The scheduler's bound can end a sequence instead; it does so in the
        // call that booked the last reachable token.
        if (auto outcome = scheduler_->advance(*item, 1)) {
            drop(entry, finish_reason_of(*outcome), finished);
            return InterleavedEvent::Finished;
        }
        return InterleavedEvent::Progressed;
    }

    // Releases a sequence early (a client that went away). Unknown ids are a
    // no-op: a redundant cancel must not throw on a shutdown path.
    void cancel(int sequence_id) {
        const auto entry = sessions_.find(sequence_id);
        if (entry == sessions_.end()) return;
        drop(entry, FinishReason::Cancelled, nullptr);
    }

    int active() const { return scheduler_->active(); }
    bool holds(int sequence_id) const { return sessions_.count(sequence_id) != 0; }
    // The sequence's session, for readouts only: the caller must not drive it.
    const Session<ModelT>* find(int sequence_id) const {
        const auto entry = sessions_.find(sequence_id);
        return entry == sessions_.end() ? nullptr : &entry->second.session;
    }

private:
    // The scheduler's vocabulary stays private to the mapping helpers below; a
    // public header of the frontend must not hand it to every includer.
    using SequenceOutcome = scheduler::SequenceOutcome;

    struct Slot {
        Slot(const ModelT& model, const GenerateRequest& request)
            : session(model, request.max_new_tokens, request.eos_token,
                      request.sampling, request.stop_tokens),
              tokens(request.prompt, request.prompt + request.prompt_len) {}

        Session<ModelT> session;
        std::vector<std::int32_t> tokens;  // the prompt, owned: outlives the request
        std::uint64_t prefill_ns = 0;
        std::uint64_t decode_ns = 0;
        std::uint32_t decode_steps = 0;
        // Prompt tokens this sequence's own model calls fed, the adopted
        // prefix excluded: what a server reports as prompt_n.
        int prompt_fed = 0;

        const std::int32_t* prompt() const { return tokens.data(); }
        int prompt_len() const { return static_cast<int>(tokens.size()); }
    };
    using SlotMap = std::unordered_map<int, Slot>;
    using SlotIterator = typename SlotMap::iterator;

    // The request contract is validated once, above, through the same
    // `validate_request` the serial driver calls -- there is no second copy of
    // the refusal text here.

    static std::optional<int> refuse(std::string* error, const char* message) {
        if (error != nullptr) *error = message;
        return std::nullopt;
    }

    // The one place a sequence leaves the driver: the scheduler releases its
    // blocks under its own vocabulary, the result is handed out when asked for,
    // and the session (with its model state) is destroyed. The reason recorded
    // here is the frontend's, which is what a client reads.
    void drop(SlotIterator entry, FinishReason reason,
              InterleavedResult* finished) {
        // The sequence leaves the driver before the scheduler is told: a caller
        // that reacts to the result (cancel, submit) must not find it still
        // live, and a rehash of `sessions_` would invalidate `entry`. The
        // scheduler still owns the blocks, so nothing can reuse them before
        // finish() below returns them.
        const int sequence_id = entry->first;
        const Session<ModelT>& session = entry->second.session;
        InterleavedResult result;
        result.sequence_id = sequence_id;
        result.result.tokens = session.tokens();
        result.result.logprobs = session.logprobs();
        result.result.finish_reason = reason;
        result.result.prefill_ns = entry->second.prefill_ns;
        result.result.decode_ns = entry->second.decode_ns;
        result.result.decode_steps = entry->second.decode_steps;
        result.prompt_fed = entry->second.prompt_fed;
        // The session's sticky flag is authoritative: a model failure raises it
        // whatever the caller passed, and its message is the one that was
        // recorded when the failure happened.
        result.failed = session.failed();
        if (result.failed) result.error = session.error();
        sessions_.erase(entry);
        scheduler_->finish(sequence_id, outcome_of(reason));
        if (finished != nullptr) *finished = std::move(result);
    }

    // A session that ended by itself already has a terminal reason; the
    // scheduler's vocabulary only needs a terminal outcome to release blocks.
    static SequenceOutcome outcome_of(FinishReason reason) {
        switch (reason) {
            case FinishReason::Eos: return SequenceOutcome::Eos;
            case FinishReason::Stop: return SequenceOutcome::Stop;
            case FinishReason::Cancelled: return SequenceOutcome::Cancelled;
            case FinishReason::MaxTokens:
            case FinishReason::None: return SequenceOutcome::MaxTokens;
        }
        return SequenceOutcome::MaxTokens;
    }

    // The reverse, for a sequence the scheduler ended with its own bound.
    static FinishReason finish_reason_of(SequenceOutcome outcome) {
        switch (outcome) {
            case SequenceOutcome::Eos: return FinishReason::Eos;
            case SequenceOutcome::Stop: return FinishReason::Stop;
            case SequenceOutcome::Cancelled: return FinishReason::Cancelled;
            case SequenceOutcome::MaxTokens:
            case SequenceOutcome::Running: return FinishReason::MaxTokens;
        }
        return FinishReason::MaxTokens;
    }

    const ModelT& model_;
    scheduler::Scheduler* scheduler_;
    TokenSink on_token_;
    CancelCheck cancel_;
    PromptSink on_prompt_;
    SlotMap sessions_;
};
}  // namespace instinct::frontend
