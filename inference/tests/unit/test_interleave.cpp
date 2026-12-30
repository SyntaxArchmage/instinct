#include "frontend/interleave.h"

#include "gguf_fixture.h"
#include "qwen38_fixture.h"
#include "scheduler_fixture.h"

#include "frontend/generate.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/model.h"
#include "scheduler/kv_blocks.h"
#include "scheduler/scheduler.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::frontend::FinishReason;
using instinct::frontend::GenerateResult;
using instinct::frontend::GenerateRequest;
using instinct::frontend::generate;
using instinct::frontend::InterleavedEvent;
using instinct::frontend::InterleavedResult;
using instinct::frontend::InterleavedSessions;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::Model;
using instinct::models::qwen38::ModelState;
using instinct::scheduler::AdmissionLimits;
using instinct::scheduler::BlockManager;
using instinct::scheduler::Scheduler;
using instinct::test::TensorSpec;
using instinct::test::TempFile;
using instinct::test::make_file;
using instinct::test::qwen38_metadata;
using instinct::test::tiny_config;
using instinct::test::tiny_model_specs;

namespace {

// Enough blocks for a handful of tiny sequences; the prompt tokens are what
// matter here, not pool pressure.
constexpr int kBlockTokens = 4;
constexpr int kBlockCount = 256;
constexpr int kChunk = 4;

GenerateRequest request(const std::vector<std::int32_t>& prompt, int max_new_tokens) {
    GenerateRequest request{};
    request.prompt = prompt.data();
    request.prompt_len = static_cast<int>(prompt.size());
    request.max_new_tokens = max_new_tokens;
    request.eos_token = -1;
    request.sampling = instinct::frontend::kGreedySampling;
    request.prefill_chunk = kChunk;
    return request;
}

// Runs the driver until nothing is left, returning the requests in the order
// they ended. The round cap makes a stalled loop fail instead of hanging.
// `stop` names an event that ends the drain instead of being a test failure:
// a cancellation and a failure each have their own case to assert.
std::vector<InterleavedResult> drain(InterleavedSessions<Model>& driver,
                                     int rounds = 400,
                                     std::optional<InterleavedEvent> stop =
                                         std::nullopt) {
    std::vector<InterleavedResult> finished;
    while (driver.active() > 0 && rounds-- > 0) {
        InterleavedResult result;
        const auto event = driver.run_once(&result);
        if (result.request_id >= 0) finished.push_back(result);
        if (stop && event == *stop) break;
        CHECK(event != InterleavedEvent::Failed);
    }
    CHECK(driver.active() == 0);
    return finished;
}

// Drains a group driver; run() appends finished requests in place.
template <typename ModelT>
std::vector<InterleavedResult> drain_batch(InterleavedSessions<ModelT>& driver,
                                           int rounds = 400) {
    std::vector<InterleavedResult> finished;
    while (driver.active() > 0 && rounds-- > 0) {
        const auto event = driver.run(&finished);
        CHECK(event != InterleavedEvent::Failed);
        if (event == InterleavedEvent::Idle) break;
    }
    CHECK(driver.active() == 0);
    return finished;
}

// A group's samples must reproduce the serial group driver token for token:
// same prompt, same seed + i, so cloning the prompt cannot change the answer.
void check_group_matches(const InterleavedResult& done,
                         const std::vector<GenerateResult>& expected) {
    CHECK(done.results.size() == expected.size());
    for (std::size_t index = 0; index < expected.size(); ++index) {
        CHECK(done.results[index].tokens == expected[index].tokens);
    }
}

// The request's prompt work, as a server reports it: the samples' own counts
// summed. Only the sample that ran the prefill fed any.
int prompt_fed_of(const InterleavedResult& done) {
    return static_cast<int>(instinct::frontend::total_prompt_fed(done.results));
}
// Wraps Model to record the largest decode_batch width. The CPU fallback loops
// decode(), so without this a driver that never groups would still pass the
// token-parity test.
class RecordingModel {
public:
    using State = ModelState;
    using BatchState = Model::BatchState;

    RecordingModel(const Model& model, int* max_batch)
        : model_(model), max_batch_(max_batch) {}

    const Config& config() const { return model_.config(); }
    State new_state() const { return model_.new_state(); }
    bool forward(const std::int32_t* tokens, int seq, State* state, float* logits,
                 std::string* error) const {
        return model_.forward(tokens, seq, state, logits, error);
    }
    bool decode(std::int32_t token, State* state, float* logits,
                std::string* error) const {
        return model_.decode(token, state, logits, error);
    }
    bool clone_state(const State& source, State* destination) const {
        return model_.clone_state(source, destination);
    }
    bool decode_batch(const std::int32_t* tokens, int batch,
                      State* const* states, BatchState* scratch, float* logits,
                      std::string* error) const {
        if (batch > *max_batch_) *max_batch_ = batch;
        return model_.decode_batch(tokens, batch, states, scratch, logits,
                                   error);
    }

private:
    const Model& model_;
    int* max_batch_;
};

}  // namespace

int main() {
    try {
        const Config config = tiny_config();
        const std::vector<TensorSpec> specs = tiny_model_specs(config);
        TempFile temp(make_file(specs, qwen38_metadata(config)));
        const auto gguf = instinct::loader::parse_gguf(temp.path);
        CHECK(gguf.has_value());
        instinct::loader::MappedFile file(temp.path);
        std::string error;
        auto model = Model::load(*gguf, file, &error);
        CHECK(model.has_value());

        // Interleaved generation must produce exactly what the serial driver
        // does: same prompt, same greedy tokens, same finish reason. That is the
        // whole claim of chunked prefill -- it changes who runs when, not what
        // the model computes.
        std::vector<std::int32_t> long_prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9};
        std::vector<std::int32_t> short_prompt = {11, 12, 13};
        const GenerateRequest long_request = request(long_prompt, 4);
        const GenerateRequest short_request = request(short_prompt, 3);

        const auto expected_long = generate(*model, long_request, &error);
        CHECK(expected_long.has_value());
        const auto expected_short = generate(*model, short_request, &error);
        CHECK(expected_short.has_value());

        BlockManager manager(kBlockTokens, kBlockCount);
        AdmissionLimits limits;
        limits.max_sequences = 4;
        limits.min_decode_headroom = 4;
        Scheduler scheduler(&manager, kChunk, limits);

        std::vector<std::pair<int, std::int32_t>> streamed;
        InterleavedSessions<Model> driver(
            *model, &scheduler,
            [&](int sequence_id, const instinct::frontend::StepResult& step) {
                streamed.emplace_back(sequence_id, step.token);
                return true;
            });
        std::string submit_error;
        const auto long_id = driver.submit(long_request, &submit_error);
        const auto short_id = driver.submit(short_request, &submit_error);
        CHECK(long_id.has_value() && short_id.has_value());
        CHECK(driver.active() == 2);
        CHECK(driver.holds(*long_id) && driver.holds(*short_id));

        const std::vector<InterleavedResult> finished = drain(driver);
        CHECK(finished.size() == 2);

        const InterleavedResult* long_result = nullptr;
        const InterleavedResult* short_result = nullptr;
        for (const InterleavedResult& result : finished) {
            if (result.request_id == *long_id) long_result = &result;
            if (result.request_id == *short_id) short_result = &result;
        }
        CHECK(long_result != nullptr && short_result != nullptr);
        CHECK(long_result->results.size() == 1);
        CHECK(short_result->results.size() == 1);
        const GenerateResult& long_done = long_result->results.front();
        const GenerateResult& short_done = short_result->results.front();
        CHECK(long_done.tokens == expected_long->tokens);
        CHECK(long_done.logprobs == expected_long->logprobs);
        CHECK(long_done.finish_reason == FinishReason::MaxTokens);
        CHECK(short_done.tokens == expected_short->tokens);
        CHECK(short_done.logprobs == expected_short->logprobs);
        CHECK(short_done.finish_reason == FinishReason::MaxTokens);

        // Timing is attributed per sequence, not per executor call. Exact
        // steps here, not a comparison against the serial run: a regression in
        // `generate()` would make both sides 0 and the check pass vacuously.
        // The last sampled token is never decoded, so 4 output tokens are 3
        // steps and 3 tokens are 2. The 9-token prompt is 3 chunks (4/4/1) and
        // the 3-token one is 1, so the long prefill cost more of its own time.
        CHECK(long_done.decode_steps == 3);
        CHECK(short_done.decode_steps == 2);
        CHECK(long_done.prefill_ns > short_done.prefill_ns);
        CHECK(long_done.decode_ns > 0);
        CHECK(short_done.decode_ns > 0);
        // Prompt tokens are attributed the same way: each sequence reports the
        // tokens its own model calls fed, so a server can report prompt_n
        // without knowing what ran in between.
        CHECK(prompt_fed_of(*long_result) == static_cast<int>(long_prompt.size()));
        CHECK(prompt_fed_of(*short_result) == static_cast<int>(short_prompt.size()));

        // The short prompt finished first even though it arrived second: that
        // is the interleaving, and it is what a client feels as TTFT.
        CHECK(finished.front().request_id == *short_id);

        // Every sampled token reached the sink, in the order it was emitted.
        std::vector<std::int32_t> long_tokens;
        std::vector<std::int32_t> short_tokens;
        for (const auto& [sequence_id, token] : streamed) {
            (sequence_id == *long_id ? long_tokens : short_tokens).push_back(token);
        }
        CHECK(long_tokens == expected_long->tokens);
        CHECK(short_tokens == expected_short->tokens);

        // The pool came back whole: a finished sequence holds no KV.
        CHECK(manager.free_blocks() == kBlockCount);

        // Cancelling releases a live sequence immediately and is idempotent, so
        // a redundant cancel on a shutdown path cannot throw.
        const auto cancelled_id = driver.submit(long_request, &submit_error);
        CHECK(cancelled_id.has_value());
        CHECK(driver.active() == 1);
        CHECK(driver.find(*cancelled_id) != nullptr);
        driver.cancel(*cancelled_id);
        CHECK(driver.active() == 0);
        CHECK(!driver.holds(*cancelled_id));
        CHECK(!driver.prefill_observation(*cancelled_id).has_value());
        driver.cancel(*cancelled_id);  // no-op
        CHECK(manager.free_blocks() == kBlockCount);

        // Admission refusal is atomic and surfaces through the error channel.
        BlockManager tight(kBlockTokens, 2);  // 8 tokens only
        Scheduler cramped(&tight, kChunk, limits);
        InterleavedSessions<Model> small(*model, &cramped);
        const auto refused = small.submit(long_request, &submit_error);
        CHECK(!refused.has_value());
        CHECK(submit_error == "kv pool exhausted");
        CHECK(tight.free_blocks() == 2);
        CHECK(small.active() == 0);

        // The cancel predicate is consulted before each chunk and step, so a
        // disconnect during a long prefill stops within one chunk.
        int checked = 0;
        InterleavedSessions<Model> watching(
            *model, &scheduler, {},
            [&checked](int) {
                ++checked;
                // Let the first sequence finish, then cancel everything.
                return checked > 8;
            });
        CHECK(watching.submit(long_request, &submit_error).has_value());
        CHECK(watching.submit(short_request, &submit_error).has_value());
        std::vector<InterleavedResult> cancelled_results;
        for (int rounds = 0; watching.active() > 0 && rounds < 200; ++rounds) {
            InterleavedResult result;
            watching.run_once(&result);
            if (result.request_id >= 0) cancelled_results.push_back(result);
        }
        CHECK(checked > 8);  // the predicate really gated the work
        CHECK(cancelled_results.size() >= 1);  // at least one ended as cancelled
        CHECK(watching.active() == 0);
        CHECK(manager.free_blocks() == kBlockCount);

        // A cache hit: the source's completed prompt is cloned into the new
        // sequence, which starts after it. Tokens must be identical to the
        // serial run -- adopting a prefix must not change what is computed.
        instinct::frontend::PrefillOutcome outcome =
            instinct::frontend::PrefillOutcome::Failed;
        auto source = instinct::frontend::prefill_source(*model, long_request,
                                                         &outcome, &error);
        CHECK(source.has_value());
        CHECK(outcome == instinct::frontend::PrefillOutcome::Complete);
        GenerateRequest prefix_request = request(long_prompt, 2);
        const auto prefixed_id =
            driver.submit(prefix_request, &submit_error, {&*source, 1});
        CHECK(prefixed_id.has_value());
        const auto cached_observation = driver.prefill_observation(*prefixed_id);
        CHECK(cached_observation.has_value());
        CHECK(cached_observation->position == static_cast<int>(long_prompt.size()));
        CHECK(cached_observation->fresh_tokens == 0);
        CHECK(cached_observation->elapsed_ns == 0);
        const std::vector<InterleavedResult> prefixed = drain(driver);
        CHECK(!driver.prefill_observation(*prefixed_id).has_value());
        CHECK(prefixed.size() == 1);
        const auto serial = generate(*model, prefix_request, &error);
        CHECK(serial.has_value());
        CHECK(prefixed.front().results.front().tokens == serial->tokens);
        CHECK(prefixed.front().results.front().decode_steps == 1);
        // The prefix was not re-run: a re-prefill would charge prompt time and
        // claim prompt tokens this sequence never fed.
        CHECK(prefixed.front().results.front().prefill_ns == 0);
        CHECK(prompt_fed_of(prefixed.front()) == 0);
        CHECK(manager.free_blocks() == kBlockCount);

        // A client-driven stop is a cancellation, not a model failure: the two
        // channels a server answers differently (cancelled result vs 5xx). The
        // result still carries its tokens and timings, and the slot comes back.
        BlockManager cancelling_manager(kBlockTokens, kBlockCount);
        Scheduler cancelling_scheduler(&cancelling_manager, kChunk, limits);
        InterleavedSessions<Model> cancelling(
            *model, &cancelling_scheduler,
            [](int, const instinct::frontend::StepResult&) { return false; });
        CHECK(cancelling.submit(long_request, &submit_error).has_value());
        InterleavedResult cancelled;
        int rounds = 0;
        while (cancelling.active() > 0 && rounds++ < 64) {
            CHECK(cancelling.run_once(&cancelled) != InterleavedEvent::Failed);
        }
        CHECK(cancelling.active() == 0);
        CHECK(!cancelled.failed);
        CHECK(cancelled.error.empty());
        CHECK(cancelled.results.front().finish_reason == FinishReason::Cancelled);
        // One token, then the sink stopped.
        CHECK(cancelled.results.front().tokens.size() == 1);
        CHECK(cancelling_manager.free_blocks() == kBlockCount);

        // The prompt sink fires exactly once per sequence, at the moment the prompt is
        // complete and nothing has been generated yet -- the only state a prompt
        // cache can clone. Firing later would hand it a state with a token in it.
        BlockManager prompt_manager(kBlockTokens, kBlockCount);
        Scheduler prompt_scheduler(&prompt_manager, kChunk, limits);
        std::vector<int> prompt_ids;
        std::vector<std::pair<int, int>> prompt_shapes;  // id -> generated count
        InterleavedSessions<Model> prompting(
            *model, &prompt_scheduler, {}, {},
            [&](int sequence_id,
                const instinct::frontend::Session<Model>& session) {
                prompt_ids.push_back(sequence_id);
                prompt_shapes.emplace_back(sequence_id, session.generated());
                CHECK(session.position() > 0);
            });
        CHECK(prompting.submit(long_request, &submit_error).has_value());
        CHECK(prompting.submit(short_request, &submit_error).has_value());
        int prompt_rounds = 0;
        while (prompting.active() > 0 && prompt_rounds++ < 400) {
            InterleavedResult ignored_result;
            (void)prompting.run_once(&ignored_result);
        }
        CHECK(prompt_ids.size() == 2);
        CHECK(prompt_shapes.size() == 2);
        for (const auto& [sequence_id, generated] : prompt_shapes) {
            CHECK(generated == 0);  // a cache-valid source has produced nothing
            (void)sequence_id;
        }
        CHECK(prompt_ids[0] != prompt_ids[1]);
        CHECK(prompt_manager.free_blocks() == kBlockCount);

        // A group request is one request, one sequence at a time: the samples
        // clone the completed prompt and run one after another, and the tokens
        // must be exactly what the serial group driver (generate_samples)
        // produces with the same seeds.
        instinct::frontend::SamplingParams varied = instinct::frontend::kGreedySampling;
        varied.temperature = 1.0f;
        varied.seed = 7;
        GenerateRequest group_request = request(long_prompt, 3);
        group_request.sampling = varied;
        const auto expected_group =
            instinct::frontend::generate_samples(*model, group_request, 3, &error);
        CHECK(expected_group.has_value());
        for (int group_limits : {4, 1}) {
            BlockManager group_manager(kBlockTokens, kBlockCount);
            AdmissionLimits group_admission = limits;
            group_admission.max_sequences = group_limits;
            Scheduler group_scheduler(&group_manager, kChunk, group_admission);
            InterleavedSessions<Model> grouping(*model, &group_scheduler);
            const auto group_id =
                grouping.submit(group_request, &submit_error, {nullptr, 3});
            CHECK(group_id.has_value());
            // One live sequence, never n -- even at a cap of one, where the
            // samples take turns on the single slot.
            CHECK(grouping.active() == 1);
            bool observed_first_prefill = false;
            bool observed_sample_reset = false;
            for (int rounds = 0; rounds < 100 && !observed_sample_reset; ++rounds) {
                InterleavedResult unfinished;
                CHECK(grouping.run_once(&unfinished) != InterleavedEvent::Failed);
                CHECK(unfinished.request_id < 0);
                const auto observation = grouping.prefill_observation(*group_id);
                CHECK(observation.has_value());
                if (observation->fresh_tokens > 0) observed_first_prefill = true;
                if (observed_first_prefill && observation->fresh_tokens == 0) {
                    CHECK(observation->position == static_cast<int>(long_prompt.size()));
                    CHECK(observation->elapsed_ns == 0);
                    observed_sample_reset = true;
                }
            }
            CHECK(observed_sample_reset);
            const std::vector<InterleavedResult> grouped = drain(grouping, 800);
            CHECK(grouped.size() == 1);
            check_group_matches(grouped.front(), *expected_group);
            // The prompt was fed once for the whole group, by its first sample.
            CHECK(prompt_fed_of(grouped.front()) ==
                  static_cast<int>(long_prompt.size()));
            // A cap of one proves succession: each sample is admitted only
            // after its predecessor's slot came back, so the group never needs
            // more than the one slot it was given.
            CHECK(group_manager.free_blocks() == kBlockCount);
        }

        // A group beside another request at a cap of two: the group holds
        // exactly one slot, which is what lets the plain request be admitted at
        // all under a cap of two. Both then interleave, and each sees only its
        // own tokens.
        {
            BlockManager shared_manager(kBlockTokens, kBlockCount);
            AdmissionLimits shared_limits = limits;
            shared_limits.max_sequences = 2;
            Scheduler shared_scheduler(&shared_manager, kChunk, shared_limits);
            InterleavedSessions<Model> sharing(*model, &shared_scheduler);
            const auto shared_group =
                sharing.submit(group_request, &submit_error, {nullptr, 3});
            const auto shared_plain = sharing.submit(short_request, &submit_error);
            CHECK(shared_group.has_value() && shared_plain.has_value());
            // Two live sequences under a cap of two: had the group taken one
            // slot per sample, this would be the third sequence and refused.
            CHECK(sharing.active() == 2);
            const std::vector<InterleavedResult> shared_done =
                drain(sharing, 1200);
            CHECK(shared_done.size() == 2);
            for (const InterleavedResult& result : shared_done) {
                if (result.request_id == *shared_group) {
                    check_group_matches(result, *expected_group);
                } else {
                    CHECK(result.request_id == *shared_plain);
                    CHECK(result.results.size() == 1);
                    CHECK(result.results.front().tokens == expected_short->tokens);
                }
            }
            CHECK(shared_manager.free_blocks() == kBlockCount);
        }

        // A prompt that leaves no room for the requested budget is refused by
        // the shared frontend contract at submit, before the scheduler sees it.
        const std::vector<std::int32_t> full_prompt(
            static_cast<std::size_t>(config.context_length), 3);
        const GenerateRequest full_request = request(full_prompt, 1);
        {
            BlockManager edge_manager(kBlockTokens, kBlockCount);
            Scheduler edge_scheduler(&edge_manager, kChunk, limits);
            InterleavedSessions<Model> edge(*model, &edge_scheduler);
            CHECK(!edge.submit(full_request, &submit_error).has_value());
            CHECK(submit_error.find("exceeds context_length") !=
                  std::string::npos);
            CHECK(edge_manager.free_blocks() == kBlockCount);
        }

        // A group whose prompt fills the context is refused for the same
        // reason, with no sample admitted and no blocks held.
        {
            BlockManager group_edge_manager(kBlockTokens, kBlockCount);
            Scheduler group_edge_scheduler(&group_edge_manager, kChunk, limits);
            InterleavedSessions<Model> group_edge(*model, &group_edge_scheduler);
            GenerateRequest group_full = full_request;
            group_full.sampling = varied;
            std::string group_error;
            const auto id = group_edge.submit(group_full, &group_error, {nullptr, 2});
            CHECK(!id.has_value());
            CHECK(group_error.find("exceeds context_length") != std::string::npos);
            CHECK(group_edge_manager.free_blocks() == kBlockCount);
        }

        // A group cancelled between samples reports one result per sample: the
        // ones that never ran are empty Cancelled results, exactly as
        // generate_samples reports them.
        {
            BlockManager group_cancel_manager(kBlockTokens, kBlockCount);
            Scheduler group_cancel_scheduler(&group_cancel_manager, kChunk, limits);
            int checks = 0;
            InterleavedSessions<Model> group_cancel(
                *model, &group_cancel_scheduler, {},
                [&](int) { return ++checks > kChunk; });
            CHECK(group_cancel
                      .submit(group_request, &submit_error, {nullptr, 3})
                      .has_value());
            const std::vector<InterleavedResult> group_done =
                drain(group_cancel, 400, InterleavedEvent::Cancelled);
            CHECK(group_done.size() == 1);
            const InterleavedResult& result = group_done.front();
            // One result per sample; the sample that ran keeps what it did and
            // the padded ones contribute nothing, which is what lets a caller
            // sum the vector.
            CHECK(result.results.size() == 3);
            for (const GenerateResult& sample : result.results) {
                CHECK(sample.finish_reason == FinishReason::Cancelled);
            }
            CHECK(!result.results.front().tokens.empty());
            // The cancel check fires during decode, after the prompt was fed:
            // a cancelled request still reports the prompt work it did. The
            // padded samples did none.
            CHECK(result.results.front().prompt_fed ==
                  static_cast<std::uint32_t>(long_prompt.size()));
            for (std::size_t i = 1; i < result.results.size(); ++i) {
                CHECK(result.results[i].tokens.empty());
                CHECK(result.results[i].prompt_fed == 0);
                CHECK(result.results[i].prefill_ns == 0);
                CHECK(result.results[i].decode_ns == 0);
                CHECK(result.results[i].decode_steps == 0);
            }
            CHECK(group_cancel_manager.free_blocks() == kBlockCount);
        }

        // A one-sequence group takes the serial decode path; it must match the
        // serial driver token for token.
        {
            BlockManager single_manager(kBlockTokens, kBlockCount);
            AdmissionLimits single_limits;
            single_limits.max_sequences = 4;
            single_limits.min_decode_headroom = 4;
            Scheduler single_scheduler(&single_manager, kChunk, single_limits);
            InterleavedSessions<Model> single(
                *model, &single_scheduler, {}, {}, {}, 2);
            const auto id = single.submit(long_request, &error);
            CHECK(id.has_value());
            const std::vector<InterleavedResult> done = drain_batch(single);
            CHECK(done.size() == 1);
            CHECK(done.front().results.size() == 1);
            CHECK(done.front().results.front().tokens == expected_long->tokens);
            CHECK(single_manager.free_blocks() == kBlockCount);
        }

        // One run_batch group must reproduce the serial driver. The tiny CPU
        // model's decode_batch loops decode(); the driver samples every decode
        // session first, then installs the group's rows.
        {
            // Longer budgets than the first block: the short prompt starts
            // decoding while the long prompt is still prefilling, so both must
            // be alive for one two-wide batch.
            const GenerateRequest batch_long_request = request(long_prompt, 8);
            const GenerateRequest batch_short_request = request(short_prompt, 8);
            const auto batch_expected_long =
                generate(*model, batch_long_request, &error);
            const auto batch_expected_short =
                generate(*model, batch_short_request, &error);
            CHECK(batch_expected_long.has_value() &&
                  batch_expected_short.has_value());
            BlockManager batch_manager(kBlockTokens, kBlockCount);
            AdmissionLimits batch_limits;
            batch_limits.max_sequences = 4;
            batch_limits.min_decode_headroom = 4;
            Scheduler batch_scheduler(&batch_manager, kChunk, batch_limits);
            int max_batch = 0;
            RecordingModel recording(*model, &max_batch);
            InterleavedSessions<RecordingModel> batched(
                recording, &batch_scheduler, {}, {}, {}, 2);
            const auto batched_long =
                batched.submit(batch_long_request, &error);
            const auto batched_short =
                batched.submit(batch_short_request, &error);
            CHECK(batched_long.has_value() && batched_short.has_value());
            const std::vector<InterleavedResult> done = drain_batch(batched);
            CHECK(done.size() == 2);
            // The CPU fallback loops decode(), so record the width to prove the
            // group actually formed rather than passing with batch == 1.
            CHECK(max_batch >= 2);
            for (const InterleavedResult& result : done) {
                const GenerateResult* expected = nullptr;
                if (result.request_id == *batched_long) {
                    expected = &*batch_expected_long;
                } else if (result.request_id == *batched_short) {
                    expected = &*batch_expected_short;
                }
                CHECK(expected != nullptr);
                CHECK(result.results.size() == 1);
                CHECK(result.results.front().tokens == expected->tokens);
                CHECK(result.results.front().logprobs == expected->logprobs);
                CHECK(result.results.front().finish_reason ==
                      expected->finish_reason);
            }
            CHECK(batch_manager.free_blocks() == kBlockCount);
        }

        // Requested checkpoints chain across chunks: the scheduler cuts the
        // prefill exactly at each requested position and the callback sees the
        // session holding that many prompt tokens.
        {
            BlockManager checkpoint_manager(kBlockTokens, kBlockCount);
            Scheduler checkpoint_scheduler(&checkpoint_manager, kChunk, limits);
            std::vector<std::pair<int, int>> checkpoints;
            InterleavedSessions<Model> checkpointing(
                *model, &checkpoint_scheduler, {}, {}, {}, 1, {},
                [&](int id, const instinct::frontend::Session<Model>& session,
                    int position) {
                    checkpoints.emplace_back(id, position);
                    CHECK(session.position() == position);
                });
            const auto checkpoint_id =
                checkpointing.submit(long_request, &submit_error);
            CHECK(checkpoint_id.has_value());
            CHECK(checkpointing.request_checkpoint(*checkpoint_id, 6));
            CHECK(checkpointing.request_checkpoint(*checkpoint_id, 7));
            CHECK(!checkpointing.request_checkpoint(*checkpoint_id, 0));
            CHECK(!checkpointing.request_checkpoint(*checkpoint_id, 9));
            const auto initial_observation = checkpointing.prefill_observation(*checkpoint_id);
            CHECK(initial_observation.has_value());
            CHECK(initial_observation->fresh_tokens == 0);
            InterleavedResult unfinished;
            CHECK(checkpointing.run_once(&unfinished) != InterleavedEvent::Failed);
            const auto observed = checkpointing.prefill_observation(*checkpoint_id);
            CHECK(observed.has_value());
            CHECK(observed->position == kChunk);
            CHECK(observed->fresh_tokens == kChunk);
            CHECK(observed->elapsed_ns > 0);
            const auto checkpoint_done = drain(checkpointing);
            CHECK(checkpoint_done.size() == 1);
            CHECK(checkpoint_done.front().results.front().tokens ==
                  expected_long->tokens);
            CHECK(checkpoint_done.front().results.front().prefill_ns >= observed->elapsed_ns);
            CHECK(!checkpointing.prefill_observation(*checkpoint_id).has_value());
            CHECK(!checkpointing.prefill_observation(-1).has_value());
            const std::vector<std::pair<int, int>> expected_checkpoints{
                {*checkpoint_id, 6}, {*checkpoint_id, 7}};
            CHECK(checkpoints == expected_checkpoints);
            CHECK(checkpoint_manager.free_blocks() == kBlockCount);
        }
        {
            BlockManager batch_ck_manager(kBlockTokens, kBlockCount);
            Scheduler batch_ck_scheduler(&batch_ck_manager, kChunk, limits);
            std::vector<int> checkpoint_positions;
            InterleavedSessions<Model> batch_ck(
                *model, &batch_ck_scheduler, {}, {}, {}, 1, {},
                [&](int, const instinct::frontend::Session<Model>& session,
                    int position) {
                    checkpoint_positions.push_back(position);
                    CHECK(session.position() == position);
                });
            const auto id = batch_ck.submit(long_request, &submit_error);
            CHECK(id.has_value());
            CHECK(batch_ck.request_checkpoints(*id, 2, 9, 3) == 3);
            const auto done = drain(batch_ck);
            CHECK(done.size() == 1);
            CHECK(done.front().results.front().tokens == expected_long->tokens);
            CHECK((checkpoint_positions == std::vector<int>{2, 5, 8}));
            CHECK(batch_ck_manager.free_blocks() == kBlockCount);
        }

        // A speculative request is refused rather than silently driven by the
        // wrong decode loop.
        GenerateRequest speculative = long_request;
        speculative.speculative = true;
        const auto rejected = small.submit(speculative, &submit_error);
        CHECK(!rejected.has_value());
        CHECK(submit_error.find("MTP") != std::string::npos);
    } catch (const std::exception& failure) {
        std::cerr << "FAILED: " << failure.what() << '\n';
        return 1;
    }
    std::cout << "interleaved sessions tests passed\n";
    return 0;
}
