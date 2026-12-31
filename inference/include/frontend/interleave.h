#pragma once

#include "frontend/generate.h"

#include "scheduler/scheduler.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instinct::frontend {
namespace detail {
// A model may expose a device-side greedy tail for the group decode; the
// driver uses it when every pending session is a plain greedy sampler.
template <typename M, typename = void>
struct has_batch_argmax : std::false_type {};
template <typename M>
struct has_batch_argmax<
    M, std::void_t<decltype(std::declval<const M&>().decode_batch_argmax(
           std::declval<const std::int32_t*>(), 0,
           std::declval<typename Session<M>::State* const*>(),
           std::declval<typename M::BatchState*>(),
           std::declval<std::int32_t*>(), std::declval<std::string*>()))>>
    : std::true_type {};

// A model may carry a prompt chunk through a decode step.
template <typename M, typename = void>
struct has_forward_mixed : std::false_type {};
template <typename M>
struct has_forward_mixed<
    M, std::void_t<decltype(std::declval<const M&>().forward_mixed(
           std::declval<const std::int32_t*>(), 0, std::declval<typename Session<M>::State*>(),
           std::declval<float*>(), std::declval<const std::int32_t*>(), 0,
           std::declval<typename Session<M>::State* const*>(),
           std::declval<typename M::BatchState*>(), std::declval<float*>(),
           std::declval<std::string*>()))>> : std::true_type {};
}  // namespace detail

// What one driver call did. run_once() can return Finished/Cancelled for its
// single item; run_batch()/run() fold those into the finished vector and only
// report Idle/Progressed/Failed.
enum class InterleavedEvent {
    Idle,        // nothing admitted is runnable
    Progressed,  // a prompt chunk was fed, a token was sampled, or a sample started
    Finished,    // a request ended; its results are in the caller's out-param
    Cancelled,   // the client's cancel predicate or token sink stopped it
    Failed,      // a model call failed; that request was released
};

// A request that reached its end: every sample it admitted, in sample order.
// The id is the one submit() returned -- the driver's unit of ownership is the
// request, so its unit of completion is too, even though the scheduler works in
// sequences.
struct InterleavedResult {
    int request_id = -1;
    std::vector<GenerateResult> results;
    // A model call failed rather than the request ending on its own. A server
    // must answer 5xx instead of a truncated result, and the scheduler still
    // releases the blocks.
    bool failed = false;
    std::string error;  // the model's reason, when failed
};

// Runs several requests through a Scheduler so their prompt chunks interleave:
// a long prompt no longer holds the model while short requests wait. This is
// the executor side of the scheduler -- it owns the Sessions (and therefore
// each sequence's model state), while the Scheduler owns admission, block
// bookkeeping and which sequence goes next.
//
// A request may ask for several samples (best-of-n / group sampling). They
// share one prompt: the first sample prefills it, the rest clone its state and
// sample with seed + i, which is what generate_samples does. The samples run
// one at a time, so the request holds a single sequence slot rather than n: on
// a serial backend that is the same work, and holding n slots at once would
// only starve the requests that arrived beside it. Each sample is admitted into
// the slot its predecessor released in the same call, so succession cannot be
// refused and the request never has to wait between samples.
//
// The scheduler is not thread-safe, so every call here must come from the
// executor thread. run_once() makes one forward call for one sequence;
// run_batch() hands out a scheduler group (its prefill chunks when present --
// several when multiple sequences are prefilling; a completing multi-prefill
// group is prefill-only and not padded with decodes, partial-prefill groups
// may still carry decodes -- then decode items) and calls
// ModelT::decode_batch once for the decode set. Both
// use the same Sessions. In a batch, decode_ns is the group's wall time
// attributed to every sequence in it: an upper bound on that sequence's own
// model time.
//
// Tokens must be identical to the serial driver (generate_stream): chunking a
// prompt does not change the KV it produces, so the logits at the end of the
// prompt, and every greedy token after them, are the same. The test asserts it.
// The one shape that used to diverge -- a prompt that exactly fills the
// context -- is now refused by the shared request contract before submit, so
// the scheduler's token-less ending is not reachable from this driver.
// Timings are likewise per sequence: prefill_ns and decode_ns count only the
// completed calls made for that sequence, so a server can report prompt_ms /
// predicted_ms unchanged even though other sequences ran in between. Serial's
// prefill_ns also contains the per-chunk cancel checks; here it is model time
// only, which is why the two are the same up to a few microseconds, not equal.
//
// Not here yet: speculative decode (the MTP driver owns its own loop and is
// refused at submit). A prompt-cache hit is supported through Admission's
// `prefix_source`: the state is cloned and the scheduler starts after the
// adopted prefix. What is still missing is the other half of that cache -- the
// block-level one, whose adoption would have to move pool block ids into the
// sequence's table (design 11 still lists that primitive as OPEN).
template <typename ModelT>
class InterleavedSessions {
public:
    // Called after each sampled token, with the id submit() returned; returning
    // false cancels that request (a disconnected client). Exceptions propagate.
    using TokenSink = std::function<bool(int request_id, const StepResult&)>;
    // Called once, after the request's last prompt chunk is fed and before its
    // first token is sampled. At that instant the session is a completed prompt
    // with nothing generated -- the only shape a prompt cache accepts -- so the
    // server clones it into the cache here. Polling cannot do this: the next
    // step() generates a token and the state stops being a valid source. The
    // session is handed over rather than left to be found by id: it is the
    // value the sink needs, and the driver already has it.
    using PromptSink =
        std::function<void(int request_id, const Session<ModelT>& session)>;
    // Called when a sample ends, before its session is destroyed, with the
    // session still holding the prompt and everything it generated. The server
    // uses it to cache the finished sequence for the next turn. Not called for
    // a failed sample.
    using SampleSink = std::function<void(int request_id, const Session<ModelT>& session,
                                          FinishReason reason)>;
    // Called when a prefill reaches a position set with request_checkpoint(),
    // between two chunks: the session then holds exactly the first `position`
    // prompt tokens, a valid source for a request that shares that prefix. The
    // logits are not those of the next token, so the entry must not answer an
    // exact repeat.
    using CheckpointSink =
        std::function<void(int request_id, const Session<ModelT>& session, int position)>;
    // Checked before each prompt chunk and each decode step, so a disconnect
    // stops within one chunk instead of after the whole prompt -- the same
    // granularity GenerateRequest::cancel promises the serial driver.
    using CancelCheck = std::function<bool(int request_id)>;

    // What a submit asks for beyond the request itself.
    struct Admission {
        // A session whose completed prompt is a prefix of this request (a
        // prompt-cache hit). Its state is cloned and the scheduler starts after
        // the adopted tokens, so the matched prefix is not re-run. A source
        // that does not match the request is refused rather than silently
        // re-prefilled.
        const Session<ModelT>* prefix_source = nullptr;
        // How many samples to run. Sample i samples with seed + i, so a fixed
        // seed reproduces the whole group.
        int samples = 1;
    };

    // `scheduler` must outlive the driver and must not be driven by anyone else
    // while it is used here. Requires a non-null scheduler. `max_batch` caps
    // one run_batch() group; 1 degenerates to one item per call.
    InterleavedSessions(const ModelT& model, scheduler::Scheduler* scheduler,
                        TokenSink on_token = {}, CancelCheck cancel = {},
                        PromptSink on_prompt = {}, int max_batch = 1,
                        SampleSink on_sample = {}, CheckpointSink on_checkpoint = {})
        : model_(model),
          scheduler_(scheduler),
          on_token_(std::move(on_token)),
          cancel_(std::move(cancel)),
          on_prompt_(std::move(on_prompt)),
          on_sample_(std::move(on_sample)),
          on_checkpoint_(std::move(on_checkpoint)),
          max_batch_(max_batch < 1 ? 1 : max_batch),
          vocab_(static_cast<int>(model.config().vocab_size)) {
        if (scheduler_ == nullptr) {
            throw std::invalid_argument("interleaved sessions need a scheduler");
        }
    }

    // Admits a request: creates its first sample's Session and asks the
    // scheduler for a slot. Returns the request id, or nullopt with `error`
    // set and nothing held. Speculative requests are refused: the MTP driver
    // owns its own decode loop.
    //
    // The error channel is a std::string because the messages are assembled at
    // runtime (a rejected request, a model's reason for a failed clone); a
    // `const char**` would hand out a pointer into a string that dies here.
    std::optional<int> submit(const GenerateRequest& request,
                              std::string* error = nullptr,
                              Admission admission = {}) {
        if (request.speculative) {
            return refuse(error, "interleaved sessions do not drive MTP");
        }
        // The same request contract the serial driver enforces, so a request
        // generate_stream accepts is not quietly refused here.
        if (!validate_samples(request, admission.samples, error)) {
            return std::nullopt;
        }
        if (!validate_request(model_, request, error)) return std::nullopt;
        const int prefix_len = admission.prefix_source == nullptr
                                   ? 0
                                   : admission.prefix_source->position();
        if (prefix_len > request.prompt_len) {
            return refuse(error, "cached prompt is not a request prefix");
        }
        // The slot is asked for before anything expensive is built: a refused
        // request must not pay a prompt copy or a state clone that is then
        // thrown away. What the admission checks (the prompt's length, the
        // adopted prefix, the budget) it already knows.
        auto sequence =
            admit(request.prompt_len, prefix_len, request.max_new_tokens, error);
        if (!sequence) return std::nullopt;
        // Everything past this point can fail for the request's own reasons
        // (an unusable session, a cache source that does not match); the slot
        // goes back on every such path unless the request is registered.
        PendingSequence pending(scheduler_, *sequence);
        // A source that does not actually match the request is refused by
        // adopt_prefilled here, before the request is registered.
        std::optional<Session<ModelT>> first = make_session(
            model_, request, request.sampling, error);
        if (!first) return std::nullopt;
        if (prefix_len > 0) {
            // A source that covers the whole prompt is a completed prompt; a
            // shorter one is only a prefix the scheduler will finish feeding,
            // so the session stays open for those chunks.
            const bool adopted =
                prefix_len == request.prompt_len
                    ? first->adopt_prefilled(*admission.prefix_source,
                                             request.prompt, prefix_len, error)
                    : first->adopt_prefix(*admission.prefix_source,
                                          request.prompt, prefix_len, error);
            if (!adopted) return std::nullopt;
        }
        Request entry;
        entry.id = next_request_id_++;
        // The prompt is copied, not borrowed: the sequence outlives the
        // caller's request and its chunks are fed across many steps.
        entry.prompt.assign(request.prompt, request.prompt + request.prompt_len);
        // Only the sampling surface is kept: the prompt a sample is prefilled
        // with is `Request::prompt`, so `request.prompt` would be a second,
        // unfollowed pointer into it.
        entry.request = request;
        entry.request.prompt = nullptr;
        entry.request.prompt_len = 0;
        entry.samples = admission.samples;
        entry.results.reserve(static_cast<std::size_t>(admission.samples));
        // A prompt that arrived complete (a full cache hit) never runs a
        // prefill chunk, so the group's clone source is taken here instead of
        // on the prompt-complete hook.
        if (admission.samples > 1 && prefix_len == request.prompt_len &&
            !capture_source(entry, *first, error)) {
            return std::nullopt;
        }
        entry.current = *sequence;
        // Sample 0 is the one just admitted; start_sample() advances the index
        // as it starts each later one.
        entry.next = 1;
        // The request goes in first: its address is what the slot points at,
        // and an unordered_map keeps element addresses across later inserts.
        Request& stored = requests_.emplace(entry.id, std::move(entry))
                              .first->second;
        sessions_.emplace(*sequence, Slot{std::move(*first), &stored});
        pending.keep();
        return stored.id;
    }

    // Performs one unit of work on the serial path: the next prompt chunk, one
    // decode token, or the succession of a sample that has ended. On the
    // request's last sample finishing, the caller's `finished` out-param holds
    // all of its results.
    InterleavedEvent run_once(InterleavedResult* finished = nullptr,
                              std::string* error = nullptr) {
        auto item = scheduler_->step();
        if (!item) return InterleavedEvent::Idle;
        auto entry = slot_for(item->sequence_id);
        if (item->kind == scheduler::WorkItem::Kind::Prefill) {
            return finish_once(feed_prefill(*item, error), finished);
        }
        Request& request = *entry->second.request;
        if (cancel_ && cancel_(request.id)) {
            return finish_once(end_item(entry, request, FinishReason::Cancelled),
                               finished);
        }
        StepResult step;
        const auto started = std::chrono::steady_clock::now();
        // A single greedy sequence takes the same device argmax tail as a group:
        // one ids-only decode per step, so the host never sees a logits row. The
        // terminal token is not decoded, and every other sampling mode (and
        // models without the tail) keeps Session::step's host path.
        bool ok = false;
        bool argmax_done = false;
        if constexpr (detail::has_batch_argmax<ModelT>::value) {
            Slot& slot = entry->second;
            if (slot.session.greedy_sampling()) {
                argmax_done = true;
                if (!slot.session.sample_next(&step, error)) {
                    ok = false;
                } else if (step.done) {
                    ok = true;
                } else {
                    typename Session<ModelT>::State* state = slot.session.state();
                    std::int32_t id = -1;
                    ok = model_.decode_batch_argmax(&step.token, 1, &state,
                                                    &batch_scratch_, &id, error);
                    if (ok) ok = slot.session.accept_sampled(id, error);
                }
            }
        }
        if (!argmax_done) ok = entry->second.session.step(&step, error);
        // Same rule as prefill: a failed step contributes no time.
        if (ok) entry->second.decode_ns += elapsed_ns(started);
        if (!ok) {
            return finish_once(end_item(entry, request, FinishReason::Cancelled),
                               finished);
        }
        return finish_once(post_token(entry, *item, step), finished);
    }

    // Processes one scheduler group: its prefill chunks (if any -- multiple
    // when several sequences are prefilling, and a completing multi-prefill
    // group is prefill-only) run one at a time, then every decode item
    // samples, the decode set runs one ModelT::decode_batch, and each row is
    // installed and emitted. Finished
    // requests are appended to `finished`; drain until Idle. A token sink may
    // cancel another session in the group, so later rows are re-found by id.
    InterleavedEvent run_batch(
        std::vector<InterleavedResult>* finished = nullptr,
        std::string* error = nullptr) {
        scheduler_->step_batch(max_batch_, group_);
        if (group_.empty()) return InterleavedEvent::Idle;
        bool failed = false;
        const auto collect = [&](ItemOutcome outcome) {
            if (outcome.event == InterleavedEvent::Failed) failed = true;
            if (outcome.finished && finished != nullptr) {
                finished->push_back(std::move(*outcome.finished));
            }
        };

        // A group with one prompt chunk and some decodes can run as one forward.
        const scheduler::WorkItem* lead = nullptr;
        if constexpr (detail::has_forward_mixed<ModelT>::value) {
            if (mixed_prefill_) {
                int chunks = 0, decodes = 0;
                for (const scheduler::WorkItem& item : group_) {
                    if (item.kind == scheduler::WorkItem::Kind::Prefill) {
                        ++chunks;
                        lead = &item;
                    } else {
                        ++decodes;
                    }
                }
                if (chunks != 1 || decodes == 0) lead = nullptr;
            }
        }
        for (const scheduler::WorkItem& item : group_) {
            if (item.kind != scheduler::WorkItem::Kind::Prefill || &item == lead) continue;
            collect(feed_prefill(item, error));
        }

        pending_.clear();
        for (const scheduler::WorkItem& item : group_) {
            if (item.kind != scheduler::WorkItem::Kind::Decode) continue;
            auto entry = sessions_.find(item.sequence_id);
            if (entry == sessions_.end()) continue;  // a callback cancelled it
            Request& request = *entry->second.request;
            if (cancel_ && cancel_(request.id)) {
                collect(end_item(entry, request, FinishReason::Cancelled));
                continue;
            }
            StepResult step;
            const auto started = std::chrono::steady_clock::now();
            const bool ok = entry->second.session.sample_next(&step, error);
            if (ok) entry->second.decode_ns += elapsed_ns(started);
            if (!ok) {
                collect(end_item(entry, request, FinishReason::Cancelled));
                continue;
            }
            if (step.done) {
                collect(post_token(entry, item, step));
                continue;
            }
            pending_.push_back({item, step});
        }
        if (pending_.empty()) {
            if (lead != nullptr) collect(feed_prefill(*lead, error));
            return failed ? InterleavedEvent::Failed
                          : InterleavedEvent::Progressed;
        }
        // A terminal token's sink may have cancelled a later session; compact
        // those rows so batch index and pending index stay aligned.
        pending_.erase(
            std::remove_if(
                pending_.begin(), pending_.end(),
                [&](const PendingDecode& pending) {
                    return sessions_.find(pending.item.sequence_id) ==
                           sessions_.end();
                }),
            pending_.end());
        if (lead != nullptr) {
            auto entry = slot_for(lead->sequence_id);
            if (cancel_ && cancel_(entry->second.request->id)) {
                collect(end_item(entry, *entry->second.request, FinishReason::Cancelled));
                lead = nullptr;
            }
        }
        if (pending_.empty()) {
            if (lead != nullptr) collect(feed_prefill(*lead, error));
            return failed ? InterleavedEvent::Failed
                          : InterleavedEvent::Progressed;
        }

        // One pending sequence normally takes the serial decode path:
        // decode_batch(1) would add the row copy and batch-scratch overhead
        // for no sharing. A greedy token is the exception: the device argmax
        // tail costs one setup pass and saves the 1 MB logits D2H plus the
        // host scan, so it goes through decode_batch_argmax(1) instead.
        if (pending_.size() == 1 && lead == nullptr) {
            const PendingDecode& pending = pending_.front();
            auto entry = slot_for(pending.item.sequence_id);
            Request& request = *entry->second.request;
            Slot& slot = entry->second;
            const auto started = std::chrono::steady_clock::now();
            // A single greedy sequence takes the same device tail as a group:
            // the host never sees the logits row.
            bool ok = false;
            bool argmax_done = false;
            if constexpr (detail::has_batch_argmax<ModelT>::value) {
                if (slot.session.greedy_sampling()) {
                    typename Session<ModelT>::State* state = slot.session.state();
                    std::int32_t id = -1;
                    ok = model_.decode_batch_argmax(&pending.step.token, 1, &state,
                                                    &batch_scratch_, &id, error);
                    if (ok) ok = slot.session.accept_sampled(id, error);
                    argmax_done = true;
                }
            }
            if (!argmax_done) ok = slot.session.decode_pending(error);
            if (ok) slot.decode_ns += elapsed_ns(started);
            if (!ok) {
                const std::string message = message_of(error, "decode failed");
                (void)slot.session.reject_decoded(message);
                collect(end_item(entry, request, FinishReason::Cancelled));
                return InterleavedEvent::Failed;
            }
            collect(post_token(entry, pending.item, pending.step));
            return failed ? InterleavedEvent::Failed
                          : InterleavedEvent::Progressed;
        }

        batch_tokens_.clear();
        batch_states_.clear();
        // A plain greedy group can take the device argmax tail: the host only
        // sees token ids instead of [batch, vocab] logits.
        bool all_greedy = true;
        for (const PendingDecode& pending : pending_) {
            auto entry = slot_for(pending.item.sequence_id);
            batch_tokens_.push_back(pending.step.token);
            batch_states_.push_back(entry->second.session.state());
            all_greedy = all_greedy && entry->second.session.greedy_sampling();
        }
        if (batch_states_.empty()) {
            return failed ? InterleavedEvent::Failed
                          : InterleavedEvent::Progressed;
        }
        const int batch = static_cast<int>(batch_states_.size());
        const bool use_argmax =
            lead == nullptr && all_greedy && detail::has_batch_argmax<ModelT>::value;
        const std::size_t needed =
            static_cast<std::size_t>(batch) * static_cast<std::size_t>(vocab_);
        if (!use_argmax && batch_logits_.size() < needed) {
            batch_logits_.resize(needed);
        }
        if (use_argmax && batch_ids_.size() < static_cast<std::size_t>(batch)) {
            batch_ids_.resize(static_cast<std::size_t>(batch));
        }
        const auto batch_started = std::chrono::steady_clock::now();
        bool ok = false;
        if constexpr (detail::has_batch_argmax<ModelT>::value) {
            if (use_argmax) {
                ok = model_.decode_batch_argmax(
                    batch_tokens_.data(), batch, batch_states_.data(),
                    &batch_scratch_, batch_ids_.data(), error);
            }
        }
        if constexpr (detail::has_forward_mixed<ModelT>::value) {
            if (lead != nullptr) {
                auto entry = slot_for(lead->sequence_id);
                Request& request = *entry->second.request;
                Session<ModelT>& session = entry->second.session;
                const bool last = lead->prompt_offset + lead->tokens == request.prompt_length();
                ok = model_.forward_mixed(
                    request.prompt.data() + lead->prompt_offset, lead->tokens, session.prefill_state(),
                    last ? session.prompt_logits() : nullptr, batch_tokens_.data(), batch,
                    batch_states_.data(), &batch_scratch_, batch_logits_.data(), error);
                ++mixed_steps_;
            }
        }
        if (!ok && !use_argmax && lead == nullptr) {
            ok = model_.decode_batch(
                batch_tokens_.data(), batch, batch_states_.data(),
                &batch_scratch_, batch_logits_.data(), error);
        }
        const std::uint64_t batch_ns = elapsed_ns(batch_started);
        if (!ok) {
            const std::string message =
                message_of(error, "batch decode failed");
            if (lead != nullptr) {
                auto entry = slot_for(lead->sequence_id);
                collect(end_item(entry, *entry->second.request, FinishReason::Cancelled));
            }
            for (const PendingDecode& pending : pending_) {
                auto entry = sessions_.find(pending.item.sequence_id);
                if (entry == sessions_.end()) continue;
                Request& request = *entry->second.request;
                (void)entry->second.session.reject_decoded(message);
                collect(end_item(entry, request, FinishReason::Cancelled));
            }
            return InterleavedEvent::Failed;
        }
        for (std::size_t row = 0; row < pending_.size(); ++row) {
            auto entry = sessions_.find(pending_[row].item.sequence_id);
            if (entry == sessions_.end()) continue;  // cancelled in between
            Slot& slot = entry->second;
            slot.decode_ns += batch_ns;
            const bool accepted =
                use_argmax
                    ? slot.session.accept_sampled(batch_ids_[row], error)
                    : slot.session.accept_decoded(
                          batch_logits_.data() +
                              row * static_cast<std::size_t>(vocab_),
                          error);
            if (!accepted) {
                const std::string message =
                    message_of(error, "accept_decoded failed");
                (void)slot.session.reject_decoded(message);
                collect(end_item(entry, *slot.request,
                                 FinishReason::Cancelled));
                continue;
            }
            collect(post_token(entry, pending_[row].item, pending_[row].step));
        }
        if (lead != nullptr && sessions_.count(lead->sequence_id) != 0) {
            auto entry = slot_for(lead->sequence_id);
            const Request& request = *entry->second.request;
            const bool ok_chunk = entry->second.session.commit_prefill(
                request.prompt.data() + lead->prompt_offset, lead->tokens,
                lead->prompt_offset + lead->tokens == request.prompt_length(), error);
            collect(finish_prefill(*lead, ok_chunk, batch_ns, error));
        }
        return failed ? InterleavedEvent::Failed
                      : InterleavedEvent::Progressed;
    }

    // One executor step: the serial path at max_batch == 1, a scheduler group
    // otherwise. Both append finished requests to `finished`.
    InterleavedEvent run(std::vector<InterleavedResult>* finished = nullptr,
                         std::string* error = nullptr) {
        if (max_batch_ > 1) return run_batch(finished, error);
        InterleavedResult one;
        const auto event = run_once(&one, error);
        if (finished != nullptr && one.request_id >= 0) {
            finished->push_back(std::move(one));
        }
        return event;
    }

    // Releases a request early (a client that went away), every sample it has
    // not run included. Unknown ids are a no-op: a redundant cancel must not
    // throw on a shutdown path. The caller has already answered; nothing is
    // delivered.
    void cancel(int request_id) {
        const auto request_entry = requests_.find(request_id);
        if (request_entry == requests_.end()) return;
        if (const auto slot = sessions_.find(request_entry->second.current);
            slot != sessions_.end()) {
            const int sequence_id = slot->first;
            sessions_.erase(slot);
            scheduler_->finish(sequence_id, SequenceOutcome::Cancelled);
        }
        requests_.erase(request_entry);
    }

    // Carry a lone prompt chunk through the decode step it shares a group with.
    void set_mixed_prefill(bool on) { mixed_prefill_ = on; }
    std::size_t mixed_steps() const { return mixed_steps_; }

    // Live sequences, which is what the executor's admission cap bounds: a
    // group holds one at a time, not one per sample. A request is always either
    // holding a sequence or leaving the driver within the same call, so the
    // scheduler's count is the driver's.
    int active() const { return scheduler_->active(); }
    bool holds(int request_id) const { return requests_.count(request_id) != 0; }
    // How many prompt tokens the request's running sample has fed, or -1.
    int prefill_progress(int request_id) const {
        const Session<ModelT>* session = find(request_id);
        return session == nullptr ? -1 : session->position();
    }
    struct PrefillObservation {
        int position;
        std::uint32_t fresh_tokens;
        std::uint64_t elapsed_ns;
    };
    // Successful model work for the running sample only; adopted tokens and
    // acquire/checkpoint time are excluded. Counters reset at sample rollover;
    // gone requests have no observation.
    std::optional<PrefillObservation> prefill_observation(int request_id) const {
        const auto request = requests_.find(request_id);
        if (request == requests_.end()) return std::nullopt;
        const auto slot = sessions_.find(request->second.current);
        if (slot == sessions_.end()) return std::nullopt;
        return PrefillObservation{slot->second.session.position(),
                                  slot->second.prompt_fed, slot->second.prefill_ns};
    }
    // Asks for on_checkpoint at prompt position `position`: the next prefill
    // chunk is cut to end there. False when the request is gone or that position
    // is already behind it (or at the end of the prompt, which on_prompt covers).
    bool request_checkpoint(int request_id, int position) {
        const auto request_entry = requests_.find(request_id);
        if (request_entry == requests_.end() || !on_checkpoint_) return false;
        Request& request = request_entry->second;
        if (request.current < 0 || position >= request.prompt_length()) return false;
        const auto slot = sessions_.find(request.current);
        if (slot == sessions_.end() || position <= slot->second.session.position()) return false;
        request.checkpoints.insert(position);
        return scheduler_->stop_prefill_at(request.current, *request.checkpoints.begin());
    }
    // Batch form for periodic checkpoints: asks for on_checkpoint at
    // first, first+step, ... below min(limit, prompt length), skipping positions
    // already behind the sequence, and updates the scheduler once.
    int request_checkpoints(int request_id, int first, int limit, int step) {
        if (step <= 0) return 0;
        const auto request_entry = requests_.find(request_id);
        if (request_entry == requests_.end() || !on_checkpoint_) return 0;
        Request& request = request_entry->second;
        if (request.current < 0) return 0;
        const auto slot = sessions_.find(request.current);
        if (slot == sessions_.end()) return 0;
        const int prompt_len = request.prompt_length();
        const int fed = slot->second.session.position();
        const int stop = std::min(prompt_len, limit);
        int added = 0;
        for (int position = first; position < stop; position += step) {
            if (position <= fed) continue;
            if (request.checkpoints.insert(position).second) ++added;
        }
        if (added > 0 &&
            !scheduler_->stop_prefill_at(request.current, *request.checkpoints.begin())) {
            return 0;
        }
        return added;
    }
    // The running sample's session, for readouts only: the caller must not
    // drive it.
    const Session<ModelT>* find(int request_id) const {
        const auto request_entry = requests_.find(request_id);
        if (request_entry == requests_.end()) return nullptr;
        const auto slot = sessions_.find(request_entry->second.current);
        return slot == sessions_.end() ? nullptr : &slot->second.session;
    }

private:
    // The scheduler's vocabulary stays private to the mapping helpers below; a
    // public header of the frontend must not hand it to every includer.
    using SequenceOutcome = scheduler::SequenceOutcome;

    // One admitted request: the prompt every sample shares, the request its
    // samples were built from, and the samples finished so far.
    struct Request {
        std::vector<std::int32_t> prompt;  // the prompt, owned
        GenerateRequest request;  // sampling/bounds only; its prompt is unused
        int id = -1;                       // what submit() returned
        int samples = 1;
        int next = 0;      // sample index to start next
        std::set<int> checkpoints;  // prompt positions to hand to on_checkpoint
        int current = -1;  // sequence id of the running sample, -1 otherwise
        std::vector<GenerateResult> results;
        // The completed prompt, cloned once per sample after the first. Absent
        // for a single-sample request, which never needs it.
        std::optional<Session<ModelT>> source;
        bool failed = false;
        std::string error;

        int prompt_length() const { return static_cast<int>(prompt.size()); }
    };

    struct Slot {
        Slot(Session<ModelT> session, Request* request)
            : session(std::move(session)), request(request) {}

        Session<ModelT> session;
        // The request this sample belongs to. A pointer, not an id: the map
        // keeps element addresses stable, so the per-step path is one lookup,
        // not two.
        Request* request;
        std::uint64_t prefill_ns = 0;
        std::uint64_t decode_ns = 0;
        std::uint32_t decode_steps = 0;
        // Prompt tokens this sample's own model calls fed, the adopted prefix
        // excluded: what a server reports as prompt_n.
        std::uint32_t prompt_fed = 0;
    };

    using SlotMap = std::unordered_map<int, Slot>;
    using SlotIterator = typename SlotMap::iterator;
    using RequestMap = std::unordered_map<int, Request>;

    // An admitted sequence that is not yet owned by a request. Admission comes
    // first (it is the only expensive thing that can be refused for free), so
    // every failure between it and registration has to hand the slot back --
    // this makes that automatic instead of a release() call per early return.
    struct PendingSequence {
        PendingSequence(scheduler::Scheduler* scheduler, int id)
            : scheduler(scheduler), id(id) {}
        ~PendingSequence() {
            if (!kept) {
                scheduler->finish(id, scheduler::SequenceOutcome::Cancelled);
            }
        }
        PendingSequence(const PendingSequence&) = delete;
        PendingSequence& operator=(const PendingSequence&) = delete;

        void keep() { kept = true; }

        scheduler::Scheduler* scheduler;
        int id;
        bool kept = false;
    };

    // One slot, asked for. The scheduler's refusals are all literals, so it
    // speaks `const char**`; the frontend's channel is a std::string, so the
    // message is copied rather than handing the caller a pointer into this
    // frame.
    std::optional<int> admit(int prompt_len, int prompt_fed,
                             int max_new_tokens, std::string* error) {
        const char* scheduler_error = nullptr;
        auto sequence = scheduler_->submit(
            {prompt_len, prompt_fed, max_new_tokens,
             static_cast<int>(model_.config().context_length)},
            &scheduler_error);
        if (!sequence && error != nullptr && scheduler_error != nullptr) {
            *error = scheduler_error;
        }
        return sequence;
    }

    static std::optional<int> refuse(std::string* error, const char* message) {
        if (error != nullptr) *error = message;
        return std::nullopt;
    }

    // Clones a session whose prompt is complete into the group's source. The
    // session must be exactly that state (nothing generated), which is what a
    // full cache hit and the prompt-complete hook both guarantee.
    bool capture_source(Request& request, const Session<ModelT>& session,
                        std::string* error) {
        auto source = make_session(model_, request.request,
                                   request.request.sampling, error);
        if (!source) return false;
        if (!source->adopt_prefilled(session, request.prompt.data(),
                                     request.prompt_length(), error)) {
            return false;
        }
        request.source.emplace(std::move(*source));
        return true;
    }

    // Records a finished sample and releases its sequence. Either the request
    // continues with its next sample or it ends and is delivered.
    InterleavedEvent end_sample(SlotIterator slot_entry, Request& request,
                                FinishReason reason,
                                InterleavedResult* finished) {
        const int sequence_id = slot_entry->first;
        Slot& slot = slot_entry->second;
        const Session<ModelT>& session = slot.session;
        GenerateResult result;
        result.tokens = session.tokens();
        result.logprobs = session.logprobs();
        result.finish_reason = reason;
        result.prefill_ns = slot.prefill_ns;
        result.decode_ns = slot.decode_ns;
        result.decode_steps = slot.decode_steps;
        result.prompt_fed = slot.prompt_fed;
        // The session's sticky flag is authoritative: a model failure raises it
        // whatever the caller passed, and its message is the one that was
        // recorded when the failure happened.
        request.failed = session.failed();
        if (request.failed) request.error = session.error();
        if (on_sample_ && !request.failed) on_sample_(request.id, session, reason);
        // The sequence leaves the driver before the scheduler is told: a caller
        // that reacts to the result (cancel, submit) must not find it still
        // live, and a rehash of `sessions_` would invalidate `slot_entry`.
        sessions_.erase(slot_entry);
        // An `advance()` outcome means the scheduler already removed the
        // sequence and returned its blocks in that same call, so only a sample
        // the driver ended itself has anything left to release. Asking the
        // scheduler is what makes the distinction: a live id is exactly one it
        // has not released, and ids are never reused.
        if (scheduler_->find(sequence_id) != nullptr) {
            scheduler_->finish(sequence_id, outcome_of(reason));
        }
        request.current = -1;
        request.results.push_back(std::move(result));
        // A cancelled or failed sample ends the request: the samples after it
        // never run. A cancel reports them as cancelled, exactly as
        // generate_samples does; a failure answers 5xx and needs no results.
        if (reason == FinishReason::Cancelled && !request.failed) {
            while (static_cast<int>(request.results.size()) < request.samples) {
                request.results.push_back(cancelled_result());
            }
        }
        if (request.failed || reason == FinishReason::Cancelled) {
            // deliver() destroys the request, so the outcome is read first.
            const bool failed = request.failed;
            deliver(request, finished);
            return failed ? InterleavedEvent::Failed
                          : InterleavedEvent::Cancelled;
        }
        if (request.next >= request.samples) {
            deliver(request, finished);
            return InterleavedEvent::Finished;
        }
        std::string start_error;
        if (start_sample(request, &start_error)) {
            return InterleavedEvent::Progressed;
        }
        request.failed = true;
        request.error = start_error;
        deliver(request, finished);
        return InterleavedEvent::Failed;
    }

    // One item's result: the driver event and, when the item ended the
    // request, the delivered result.
    struct ItemOutcome {
        InterleavedEvent event = InterleavedEvent::Progressed;
        std::optional<InterleavedResult> finished;
    };

    SlotIterator slot_for(int sequence_id) {
        auto entry = sessions_.find(sequence_id);
        if (entry == sessions_.end()) {
            throw std::invalid_argument(
                "interleaved sessions: scheduler handed out an unknown sequence");
        }
        return entry;
    }

    static std::string message_of(std::string* error, const char* fallback) {
        return error != nullptr && !error->empty() ? *error : fallback;
    }

    ItemOutcome end_item(SlotIterator entry, Request& request,
                         FinishReason reason) {
        InterleavedResult result;
        const auto event = end_sample(entry, request, reason, &result);
        ItemOutcome outcome;
        outcome.event = event;
        if (result.request_id >= 0) {
            outcome.finished.emplace(std::move(result));
        }
        return outcome;
    }

    static InterleavedEvent finish_once(ItemOutcome outcome,
                                        InterleavedResult* finished) {
        if (outcome.finished && finished != nullptr) {
            *finished = std::move(*outcome.finished);
        }
        return outcome.event;
    }

    // Feed one prefill chunk; shared by the serial and group paths.
    ItemOutcome feed_prefill(const scheduler::WorkItem& item,
                             std::string* error) {
        auto entry = slot_for(item.sequence_id);
        Request& request = *entry->second.request;
        if (cancel_ && cancel_(request.id)) {
            return end_item(entry, request, FinishReason::Cancelled);
        }
        Slot& slot = entry->second;
        const int prompt_len = request.prompt_length();
        const bool last = item.prompt_offset + item.tokens == prompt_len;
        const auto started = std::chrono::steady_clock::now();
        const bool ok = slot.session.prefill(
            request.prompt.data() + item.prompt_offset, item.tokens, last,
            error);
        return finish_prefill(item, ok, elapsed_ns(started), error);
    }

    // What follows a chunk's forward, however it was run.
    ItemOutcome finish_prefill(const scheduler::WorkItem& item, bool ok, std::uint64_t ns,
                               std::string* error) {
        auto entry = slot_for(item.sequence_id);
        Request& request = *entry->second.request;
        Slot& slot = entry->second;
        const bool last = item.prompt_offset + item.tokens == request.prompt_length();
        // Only a completed call is charged: a failed chunk is discarded, so its
        // time must not be observable.
        if (ok) {
            slot.prefill_ns += ns;
            slot.prompt_fed += item.tokens;
        }
        if (!ok) {
            return end_item(entry, request, FinishReason::Cancelled);
        }
        // A prefill step can end a sequence only for a direct caller whose
        // prompt exactly fills the context; honour the outcome.
        if (auto outcome = scheduler_->advance(item, item.tokens)) {
            return end_item(entry, request, finish_reason_of(*outcome));
        }
        // A requested checkpoint: this chunk ended exactly where it was asked to,
        // so the session holds that many prompt tokens and nothing else.
        if (!last && !request.checkpoints.empty() &&
            *request.checkpoints.begin() == item.prompt_offset + item.tokens) {
            const int position = *request.checkpoints.begin();
            request.checkpoints.erase(request.checkpoints.begin());
            if (on_checkpoint_) on_checkpoint_(request.id, slot.session, position);
            scheduler_->stop_prefill_at(item.sequence_id,
                                        request.checkpoints.empty()
                                            ? 0 : *request.checkpoints.begin());
        }
        // The completed prompt is the one instant its state is a cache-valid
        // source and a group can clone its remaining samples from.
        if (last) {
            if (request.samples > 1 && !request.source &&
                !capture_source(request, slot.session, error)) {
                return end_item(entry, request, FinishReason::Cancelled);
            }
            if (on_prompt_) on_prompt_(request.id, slot.session);
        }
        return ItemOutcome{};
    }

    // Emit a sampled/decoded token and advance or finish its sequence. Shared
    // by the serial and group paths; the caller has already installed logits.
    ItemOutcome post_token(SlotIterator entry, const scheduler::WorkItem& item,
                           const StepResult& step) {
        Request& request = *entry->second.request;
        Slot& slot = entry->second;
        // A terminal token is sampled from the current logits and never
        // decoded; both paths count steps the same way.
        if (!step.done) ++slot.decode_steps;
        if (on_token_ && !on_token_(request.id, step)) {
            return end_item(entry, request, FinishReason::Cancelled);
        }
        // The session's own ending wins over the scheduler's budget: relabelling
        // an EOS as MaxTokens would be a lie.
        if (slot.session.finished()) {
            return end_item(entry, request, slot.session.finish_reason());
        }
        if (auto outcome = scheduler_->advance(item, 1)) {
            return end_item(entry, request, finish_reason_of(*outcome));
        }
        return ItemOutcome{};
    }

    // Starts the request's next sample into the slot its predecessor just
    // released: it is the only caller, and end_sample() is what released the
    // slot, so the cap cannot refuse it and the pool cannot either (the same
    // reservation was already held). A refusal is therefore not the request's
    // own: it means the pool is too small for the cap, and the request fails
    // instead of waiting for blocks that nothing will free.
    //
    // The slot is asked for before the state is cloned, so a refusal costs
    // nothing -- and the clone is the expensive half (a whole sequence's KV).
    bool start_sample(Request& request, std::string* error) {
        const int prompt_len = request.prompt_length();
        // Its sequence starts with the whole prompt already in KV, so it
        // decodes immediately instead of re-prefilling what the group paid for.
        auto sequence = admit(prompt_len, prompt_len,
                              request.request.max_new_tokens, error);
        if (!sequence) return false;
        PendingSequence pending(scheduler_, *sequence);
        std::optional<Session<ModelT>> session = make_session(
            model_, request.request, sample_params(request.request, request.next),
            error);
        if (!session) return false;
        if (!session->adopt_prefilled(*request.source, request.prompt.data(),
                                      prompt_len, error)) {
            return false;
        }
        ++request.next;
        request.current = *sequence;
        // The last sample to start is the last one to clone: the source state
        // (a whole sequence's worth of KV) must not stay resident through its
        // decode, where nothing reads it again.
        if (request.next >= request.samples) request.source.reset();
        sessions_.emplace(*sequence, Slot{std::move(*session), &request});
        pending.keep();
        return true;
    }

    // The one place a request leaves the driver: its results are handed out
    // when asked for, and every session it held is already gone.
    void deliver(Request& request, InterleavedResult* finished) {
        const int id = request.id;
        if (finished != nullptr) {
            finished->request_id = id;
            finished->results = std::move(request.results);
            finished->failed = request.failed;
            finished->error = std::move(request.error);
        }
        requests_.erase(id);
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
    SampleSink on_sample_;
    CheckpointSink on_checkpoint_;
    SlotMap sessions_;
    RequestMap requests_;
    int next_request_id_ = 0;
    int max_batch_;
    int vocab_;
    bool mixed_prefill_ = false;
    std::size_t mixed_steps_ = 0;
    typename ModelT::BatchState batch_scratch_;
    std::vector<float> batch_logits_;
    std::vector<std::int32_t> batch_ids_;
    std::vector<std::int32_t> batch_tokens_;
    std::vector<typename Session<ModelT>::State*> batch_states_;
    std::vector<scheduler::WorkItem> group_;
    struct PendingDecode {
        scheduler::WorkItem item;
        StepResult step;
    };
    std::vector<PendingDecode> pending_;
};
}  // namespace instinct::frontend
