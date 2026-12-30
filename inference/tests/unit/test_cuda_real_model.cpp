#include "qwen3.8-27b/cuda/model.h"
#include "qwen3.8-27b/cuda/paged_model.h"

#include "cuda_fixture.h"
#include "gguf_fixture.h"
#include "frontend/generate.h"
#include "frontend/interleave.h"
#include "kernel/cuda/fa3_attention.h"
#include "kernel/plan.h"
#include "kernel/plan/plan_table.h"
#include "kernel/quant.h"
#include "qwen3.8-27b/model.h"
#include "qwen3.8-27b/weights.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "scheduler/kv_blocks.h"
#include "scheduler/scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <sstream>
#include <utility>
#include <vector>

namespace {
std::pair<double, double> logits_diff(const std::vector<float>& actual,
                                      const std::vector<float>& expected) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double diff =
            std::fabs(static_cast<double>(actual[i]) - expected[i]);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / (1.0 + std::fabs(expected[i])));
    }
    return {max_abs, max_rel};
}

// One entry per model call the frontend made, in order: a prompt chunk or a
// decode step with its group width. The composed case asserts the whole width
// sequence, not just its maximum -- a driver that formed the full group once
// and narrowed afterwards would pass a maximum-only assertion.
struct GroupTrace {
    struct Step {
        bool prefill = false;
        bool group = false;       // a batch decode call, not the serial fallback
        bool argmax = false;      // the ids-only tail, not the host-logits entry
        int batch = 0;            // decode rows; 0 for a prompt chunk
        int gdn_calls = 0;        // group GDN core calls in this step
        int attention_calls = 0;  // group attention core calls in this step
    };
    std::vector<Step> steps;

    int max_decode() const {
        int widest = 0;
        for (const Step& step : steps) {
            if (!step.prefill && step.batch > widest) widest = step.batch;
        }
        return widest;
    }
    // Decode widths in call order.
    std::vector<int> decode_widths() const {
        std::vector<int> widths;
        for (const Step& step : steps) {
            if (!step.prefill) widths.push_back(step.batch);
        }
        return widths;
    }
};

// The model the composed case drives: every call lands in the trace, so the
// assertions can see each decode step's width, not only the widest one.
class RecordingDeviceModel {
public:
    using State = instinct::models::qwen38::cuda::DeviceModelState;
    using BatchState = instinct::models::qwen38::cuda::DeviceBatchState;

    RecordingDeviceModel(const instinct::models::qwen38::cuda::DeviceModel& model,
                         GroupTrace* trace)
        : model_(model), trace_(trace) {}

    const instinct::models::qwen38::Config& config() const { return model_.config(); }
    State new_state() const { return model_.new_state(); }
    bool has_draft_head() const { return model_.has_draft_head(); }
    bool forward(const std::int32_t* tokens, int seq, State* state, float* logits,
                 std::string* error) const {
        trace_->steps.push_back({true, false, false, 0, 0, 0});
        return model_.forward(tokens, seq, state, logits, error);
    }
    bool decode(std::int32_t token, State* state, float* logits,
                std::string* error) const {
        // A serial decode is a one-row group: record it too, so a fallback to
        // this path inside a batch cannot hide a narrow step. It has no batch
        // scratch, so it carries no group-core counts.
        trace_->steps.push_back({false, false, false, 1, 0, 0});
        return model_.decode(token, state, logits, error);
    }
    bool clone_state(const State& source, State* destination) const {
        return model_.clone_state(source, destination);
    }
    bool decode_batch(const std::int32_t* tokens, int batch, State* const* states,
                      BatchState* scratch, float* logits,
                      std::string* error) const {
        const bool ok =
            model_.decode_batch(tokens, batch, states, scratch, logits, error);
        trace_->steps.push_back({false, true, false, batch,
                                 scratch->gdn_group_calls,
                                 scratch->attention_group_calls});
        return ok;
    }
    bool decode_batch_argmax(const std::int32_t* tokens, int batch,
                             State* const* states, BatchState* scratch,
                             std::int32_t* ids, std::string* error) const {
        const bool ok = model_.decode_batch_argmax(tokens, batch, states, scratch,
                                                   ids, error);
        trace_->steps.push_back({false, true, true, batch,
                                 scratch->gdn_group_calls,
                                 scratch->attention_group_calls});
        return ok;
    }

private:
    const instinct::models::qwen38::cuda::DeviceModel& model_;
    GroupTrace* trace_;
};

// The model's layer split, which is also a decode step's group-call count: one
// group GDN call per GDN layer and one group attention call per full-attention
// layer, whatever the group width.
struct LayerSplit {
    int gdn = 0;
    int attention = 0;
};

LayerSplit layer_split(const instinct::models::qwen38::Config& config) {
    const std::uint32_t main_layers =
        instinct::models::qwen38::main_layer_count(config);
    LayerSplit split;
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        if (instinct::models::qwen38::is_full_attention_layer(config, layer)) {
            ++split.attention;
        }
    }
    split.gdn = static_cast<int>(main_layers) - split.attention;
    return split;
}

void check_gdn_sharing(
    const instinct::models::qwen38::Config& config,
    const instinct::models::qwen38::cuda::DeviceModelState& source,
    const instinct::models::qwen38::cuda::DeviceModelState& branch,
    bool shared) {
    int checked = 0;
    for (std::size_t layer = 0; layer < source.layers.size(); ++layer) {
        const auto* original = source.layers[layer].gdn();
        const auto* other = branch.layers[layer].gdn();
        if (!original && !other) continue;
        CHECK(original && other);
        CHECK((original->window.data() == other->window.data()) == shared);
        CHECK((original->recurrent.data() == other->recurrent.data()) ==
              shared);
        CHECK(!original->scan_source && !other->scan_source);
        ++checked;
    }
    CHECK(checked == layer_split(config).gdn);
}

#if defined(INSTINCT_WITH_CROQTILE)
using instinct::kernel::kTypeQ4_0;
using instinct::kernel::kTypeQ4_1;
using instinct::kernel::kTypeQ5_K;
using instinct::kernel::plan::Arm;
using instinct::kernel::plan::Op;
using instinct::kernel::plan::kEpilogueNone;
using instinct::kernel::plan::kEpilogueResidual;
using instinct::kernel::plan::kEpilogueSiluMul;

// The table's rows, re-included here so the routing expectation follows the
// same measured seq intervals the dispatcher serves.
constexpr instinct::kernel::plan::Row kPlanRows[] = {
#define PLAN_ROW(op, dtype, s0_lo, s0_hi, s1, s2, flags, arm) \
    instinct::kernel::plan::Row{{op, dtype, s0_lo, s1, s2, flags}, s0_hi, arm},
#include "kernel/plan/plan_table.inc"
#undef PLAN_ROW
};

// Number of arm calls one `seq`-token chunk should issue: one per model
// projection whose (dtype, out, in, epilogue) key a table row covers at that
// width, derived from the loaded file's block tensors.
std::uint64_t registered_calls(const instinct::loader::GgufModel& gguf,
                               const instinct::models::qwen38::Config& config,
                               int seq) {
    const auto covered = [&](const instinct::loader::GgufTensor* tensor,
                             std::int32_t flags) -> std::uint64_t {
        if (tensor == nullptr) return 0;
        const instinct::kernel::plan::Key key{
            instinct::kernel::plan::Op::Linear,
            tensor->type,
            seq,
            static_cast<std::int64_t>(tensor->ne[1]),
            static_cast<std::int64_t>(tensor->ne[0]),
            flags};
        for (const instinct::kernel::plan::Row& row : kPlanRows) {
            if (instinct::kernel::plan::row_covers(row, key) &&
                row.arm == instinct::kernel::plan::Arm::CroqTileQ4Wgmma) {
                return 1;
            }
        }
        return 0;
    };
    const std::uint32_t layers =
        instinct::models::qwen38::main_layer_count(config);
    std::uint64_t calls = 0;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        std::string error;
        const auto block =
            instinct::models::qwen38::resolve_block(gguf, config, layer, &error);
        if (!block) throw std::runtime_error("resolve_block: " + error);
        calls += covered(block->ffn_gate, kEpilogueNone);
        calls += covered(block->ffn_up, kEpilogueSiluMul);
        calls += covered(block->ffn_down, kEpilogueResidual);
        if (block->full_attention) {
            calls += covered(block->wq, kEpilogueNone);
            calls += covered(block->wk, kEpilogueNone);
            calls += covered(block->wv, kEpilogueNone);
            calls += covered(block->wo, kEpilogueResidual);
        } else {
            calls += covered(block->wqkv, kEpilogueNone);
            calls += covered(block->z, kEpilogueNone);
            calls += covered(block->ssm_out, kEpilogueResidual);
        }
    }
    return calls;
}

// The deployed prefill chunks must take the registered rows end to end, not
// only through test_kernel_plan's synthetic shapes: a full 128-token chunk
// issues every row, and a partial (96-token) chunk issues only the rows whose
// measured interval covers it. The per-arm counter is the plan's only
// deployed-path evidence (design 21 §4); the expectation comes from the loaded
// file's block tensors plus the same table, so a wrong shape or interval shows
// up as a count mismatch instead of a silent fallback.
void check_prefill_plan_routing(
    const instinct::loader::GgufModel& gguf,
    const instinct::models::qwen38::cuda::DeviceModel& model) {
    using instinct::kernel::plan::Arm;
    const instinct::models::qwen38::Config& config = model.config();
    // 128 is the deployed chunk; 96 is the tail a 1000-token prompt ends on,
    // and 32 is the deployed batch-tier prompt prefill width (the nine measured
    // [16,128] rows route there while the exact-128 k/v pair row stays
    // Default).
    for (const int seq : {instinct::frontend::kDefaultPrefillChunk, 96, 32}) {
        std::vector<std::int32_t> tokens(static_cast<std::size_t>(seq));
        for (int i = 0; i < seq; ++i) {
            tokens[static_cast<std::size_t>(i)] = 1000 + (i * 37) % 20000;
        }
        auto state = model.new_state();
        std::vector<float> logits(config.vocab_size);
        std::string error;
        const std::uint64_t before =
            instinct::kernel::plan::invocations(Arm::CroqTileQ4Wgmma);
        if (!model.forward(tokens.data(), seq, &state, logits.data(), &error)) {
            throw std::runtime_error("prefill plan routing forward: " + error);
        }
        const std::uint64_t routed =
            instinct::kernel::plan::invocations(Arm::CroqTileQ4Wgmma) - before;
        const std::uint64_t expected = registered_calls(gguf, config, seq);
        std::printf(
            "real CUDA prefill plan routing: seq=%d routed=%llu expected=%llu\n",
            seq, static_cast<unsigned long long>(routed),
            static_cast<unsigned long long>(expected));
        CHECK(routed == expected);
    }
    // The partial chunks below 128 route only the measured-interval rows, so
    // they must route strictly fewer calls than the full chunk.
    CHECK(registered_calls(gguf, config, 96) <
          registered_calls(gguf, config, instinct::frontend::kDefaultPrefillChunk));
}
#endif

// The deployed c=2/4/8 path end to end: the scheduler builds the per-session
// state pointers, pasts and scratch that decode_batch consumes, so an ordering
// or bookkeeping mistake there would pass every model-level gate. Every
// session's greedy stream must equal a serial single-session run of the same
// prompt, the group must form at width c, and it must stay at width c on every
// decode step until a session legitimately finishes.
void check_interleaved_streams(
    const instinct::models::qwen38::cuda::DeviceModel& model) {
    constexpr int kChunk = 4;  // one prefill round per session, so they overlap
    constexpr int kBlockTokens = 16;
    // The scheduler feeds one prefill chunk per round, so a session prefilled
    // in round j decodes while the later ones are still prefilling. The decode
    // budget must outlast the last prefill round, or the group never reaches
    // width c and the stream comparison would pass without ever grouping.
    constexpr int kNewTokens = 12;
    constexpr int kRounds = 400;
    std::string error;
    const LayerSplit split = layer_split(model.config());
    CHECK(split.attention > 0);
    CHECK(split.gdn > 0);
    for (const int concurrency : {2, 4, 8}) {
        const int block_count = 8 * concurrency;
        std::vector<std::vector<std::int32_t>> prompts(
            static_cast<std::size_t>(concurrency));
        std::vector<instinct::frontend::GenerateRequest> requests(
            static_cast<std::size_t>(concurrency));
        for (int index = 0; index < concurrency; ++index) {
            // Length 4 = exactly one chunk, distinct per session: a state or
            // pointer mix-up shows up as a different stream, not a coincidence.
            std::vector<std::int32_t> prompt;
            for (int i = 0; i < kChunk; ++i) {
                prompt.push_back(2000 + 137 * index + i * (3 + 2 * (index % 2)));
            }
            prompts[static_cast<std::size_t>(index)] = prompt;
            requests[static_cast<std::size_t>(index)] =
                instinct::frontend::GenerateRequest{
                    prompts[static_cast<std::size_t>(index)].data(), kChunk,
                    kNewTokens, -1, {0.0f, 0, 1.0f, 0}};
            requests[static_cast<std::size_t>(index)].prefill_chunk = kChunk;
        }
        // Serial references through the same frontend: one session per prompt.
        std::vector<std::vector<std::int32_t>> expected(
            static_cast<std::size_t>(concurrency));
        for (int index = 0; index < concurrency; ++index) {
            const auto serial = instinct::frontend::generate(
                model, requests[static_cast<std::size_t>(index)], &error);
            if (!serial) {
                throw std::runtime_error("interleaved serial reference: " + error);
            }
            expected[static_cast<std::size_t>(index)] = serial->tokens;
        }
        GroupTrace trace;
        RecordingDeviceModel recording(model, &trace);
        instinct::scheduler::BlockManager manager(kBlockTokens, block_count);
        instinct::scheduler::AdmissionLimits limits;
        limits.max_sequences = concurrency;
        limits.min_decode_headroom = kNewTokens + 1;
        instinct::scheduler::Scheduler scheduler(&manager, kChunk, limits);
        instinct::frontend::InterleavedSessions<RecordingDeviceModel> driver(
            recording, &scheduler, {}, {}, {}, concurrency);
        std::vector<int> ids(static_cast<std::size_t>(concurrency));
        for (int index = 0; index < concurrency; ++index) {
            const auto id = driver.submit(
                requests[static_cast<std::size_t>(index)], &error);
            if (!id) throw std::runtime_error("interleaved submit: " + error);
            ids[static_cast<std::size_t>(index)] = *id;
        }
        std::vector<instinct::frontend::InterleavedResult> finished;
        // Round boundaries, as ranges into trace.steps: the scheduler feeds one
        // prompt chunk per round and the driver batches that round's decode set,
        // so a round is at most one prompt chunk plus one decode call. The
        // full-width window is bounded by the last round that fed a prompt chunk
        // and the round that first reported a finished session -- that session's
        // result is appended one round after its last decode, so the reporting
        // round's decode is already narrow.
        std::vector<std::pair<int, int>> round_calls;
        int last_prefill_round = -1;
        int first_completion_round = -1;
        for (int rounds = 0; driver.active() > 0 && rounds < kRounds; ++rounds) {
            const std::size_t round_start = trace.steps.size();
            const std::size_t before = finished.size();
            const auto event = driver.run(&finished, &error);
            bool prefilled = false;
            for (std::size_t index = round_start; index < trace.steps.size();
                 ++index) {
                if (trace.steps[index].prefill) prefilled = true;
            }
            if (prefilled) last_prefill_round = rounds;
            if (first_completion_round < 0 && finished.size() > before) {
                first_completion_round = rounds;
            }
            round_calls.emplace_back(static_cast<int>(round_start),
                                     static_cast<int>(trace.steps.size()));
            if (event == instinct::frontend::InterleavedEvent::Failed) {
                throw std::runtime_error("interleaved run: " + error);
            }
            if (event == instinct::frontend::InterleavedEvent::Idle) break;
        }
        CHECK(driver.active() == 0);
        CHECK(finished.size() == static_cast<std::size_t>(concurrency));
        for (const instinct::frontend::InterleavedResult& done : finished) {
            int index = -1;
            for (int candidate = 0; candidate < concurrency; ++candidate) {
                if (ids[static_cast<std::size_t>(candidate)] == done.request_id) {
                    index = candidate;
                }
            }
            CHECK(index >= 0);
            CHECK(done.results.size() == 1);
            const std::vector<std::int32_t>& stream = done.results.front().tokens;
            const bool same =
                stream == expected[static_cast<std::size_t>(index)];
            std::printf(
                "interleaved greedy c=%d session=%d: %s (%zu tokens)\n",
                concurrency, index, same ? "matches serial" : "DIVERGED",
                stream.size());
            CHECK(same);
        }
        // Per-step invariant: in every round after the last prompt chunk and
        // before the first session's completion is reported, each decode step
        // must carry all `concurrency` rows. A maximum-only assertion would let
        // a driver that formed the full group once and narrowed later pass; the
        // prompt-phase prefix and the draining tail are printed with the widths
        // so the two legitimate narrow ends stay visible.
        const std::vector<int> widths = trace.decode_widths();
        CHECK(last_prefill_round >= 0);
        CHECK(first_completion_round > last_prefill_round);
        std::vector<int> full_window;
        for (int round = last_prefill_round + 1; round < first_completion_round;
             ++round) {
            for (int index = round_calls[static_cast<std::size_t>(round)].first;
                 index < round_calls[static_cast<std::size_t>(round)].second;
                 ++index) {
                CHECK(!trace.steps[static_cast<std::size_t>(index)].prefill);
                full_window.push_back(
                    trace.steps[static_cast<std::size_t>(index)].batch);
            }
        }
        std::string sequence;
        for (const int width : widths) {
            if (!sequence.empty()) sequence += ' ';
            sequence += std::to_string(width);
        }
        // Both cores' one-pass contract, per step: every GDN layer and every
        // full-attention layer must run its group core exactly once, whatever
        // the width. A regression that looped over sequences with the
        // per-sequence block would report batch times the layer count -- and
        // would otherwise produce identical logits, widths and streams.
        int group_steps = 0;
        int observed_gdn = 0;
        int observed_attention = 0;
        for (const GroupTrace::Step& step : trace.steps) {
            if (!step.group) continue;
            ++group_steps;
            CHECK(step.gdn_calls == split.gdn);
            CHECK(step.attention_calls == split.attention);
            observed_gdn = step.gdn_calls;
            observed_attention = step.attention_calls;
        }
        CHECK(group_steps > 0);
        std::printf(
            "interleaved greedy c=%d: group width %d, decode widths [%s], "
            "%zu full-width steps after the last prompt chunk, %d GDN + %d "
            "attention group calls per step, pool %d/%d free\n",
            concurrency, trace.max_decode(), sequence.c_str(), full_window.size(),
            observed_gdn, observed_attention, manager.free_blocks(), block_count);
        // The group must actually form at width c, and it must stay there
        // until a session legitimately finishes -- a maximum-only assertion
        // would let a driver narrow on later steps.
        CHECK(trace.max_decode() == concurrency);
        CHECK(!full_window.empty());
        for (const int width : full_window) CHECK(width == concurrency);
        CHECK(manager.free_blocks() == block_count);
    }
}

// The B=1 side of the same seam, pinned by the group-call counters. A greedy
// single sequence now takes the device argmax tail on both driver settings --
// one ids-only decode per step, so the host never sees a logits row and never
// scans it -- while a sampled sequence keeps Session::decode_pending's serial
// path, whose logits the host sampler needs. Both produce the serial driver's
// stream, so only the counters and the argmax flag can tell the routes apart.
void check_single_sequence_paths(
    const instinct::models::qwen38::cuda::DeviceModel& model) {
    constexpr int kChunk = 4;
    constexpr int kBlockTokens = 16;
    constexpr int kNewTokens = 6;
    constexpr int kRounds = 200;
    const LayerSplit split = layer_split(model.config());
    std::string error;
    const std::vector<std::int32_t> prompt = {2100, 2110, 2120, 2130};
    const auto run_single = [&](const instinct::frontend::SamplingParams& sampling,
                                int max_batch, const char* label,
                                bool expect_tail) -> std::vector<std::int32_t> {
        instinct::frontend::GenerateRequest request{
            prompt.data(), static_cast<int>(prompt.size()), kNewTokens, -1,
            sampling};
        request.prefill_chunk = kChunk;
        std::vector<std::int32_t> expected;
        if (sampling.temperature == 0.0f) {
            // Every temperature-0 request is deterministic (penalties and the
            // logit bias are, and the seed is unused), so the serial driver is
            // a reference for the boundary cases too -- and it is the host
            // sampler the device tail must match.
            const auto serial = instinct::frontend::generate(model, request, &error);
            if (!serial) {
                throw std::runtime_error("single-sequence reference: " + error);
            }
            expected = serial->tokens;
        }
        GroupTrace trace;
        RecordingDeviceModel recording(model, &trace);
        instinct::scheduler::BlockManager manager(kBlockTokens, 8);
        instinct::scheduler::AdmissionLimits limits;
        limits.max_sequences = 1;
        limits.min_decode_headroom = kNewTokens + 1;
        instinct::scheduler::Scheduler scheduler(&manager, kChunk, limits);
        instinct::frontend::InterleavedSessions<RecordingDeviceModel> driver(
            recording, &scheduler, {}, {}, {}, max_batch);
        const auto id = driver.submit(request, &error);
        if (!id) throw std::runtime_error("single-sequence submit: " + error);
        std::vector<instinct::frontend::InterleavedResult> finished;
        for (int rounds = 0; driver.active() > 0 && rounds < kRounds; ++rounds) {
            const auto event = driver.run(&finished, &error);
            if (event == instinct::frontend::InterleavedEvent::Failed) {
                throw std::runtime_error("single-sequence run: " + error);
            }
            if (event == instinct::frontend::InterleavedEvent::Idle) break;
        }
        CHECK(driver.active() == 0);
        CHECK(finished.size() == 1);
        CHECK(finished.front().results.size() == 1);
        const std::vector<std::int32_t>& stream =
            finished.front().results.front().tokens;
        int group_steps = 0;
        int argmax_steps = 0;
        int logits_steps = 0;
        int serial_steps = 0;
        for (const GroupTrace::Step& step : trace.steps) {
            if (step.prefill) continue;
            if (!step.group) {
                ++serial_steps;
                continue;
            }
            ++group_steps;
            (step.argmax ? argmax_steps : logits_steps) += 1;
            CHECK(step.batch == 1);
            CHECK(step.gdn_calls == split.gdn);
            CHECK(step.attention_calls == split.attention);
        }
        if (expect_tail) {
            // The ids-only tail: every step is an argmax decode, nothing goes
            // through the host-logits entry or the serial decode.
            CHECK(group_steps > 0);
            CHECK(argmax_steps == group_steps);
            CHECK(logits_steps == 0);
            CHECK(serial_steps == 0);
        } else {
            // A sampled sequence needs its logits on the host: no group call.
            CHECK(serial_steps > 0);
            CHECK(group_steps == 0);
        }
        if (!expected.empty()) CHECK(stream == expected);
        std::printf(
            "single sequence %-24s: %zu tokens, %d argmax steps (batch 1, "
            "%d GDN + %d attention calls each), %d host-logits group steps, "
            "%d serial steps, %s\n",
            label, stream.size(), argmax_steps, split.gdn, split.attention,
            logits_steps, serial_steps,
            expected.empty() ? "sampled"
                             : (stream == expected ? "matches serial"
                                                   : "DIVERGED"));
            return stream;
    };
    const std::vector<std::int32_t> plain = run_single(
        instinct::frontend::kGreedySampling, 1, "greedy (max_batch 1)", true);
    CHECK(!plain.empty());
    run_single(instinct::frontend::kGreedySampling, 2, "greedy (max_batch 2)",
               true);
    run_single(instinct::frontend::SamplingParams{0.8f, 0, 1.0f, 7}, 1,
               "sampled (max_batch 1)", false);

    // The tail's exactness gate is Sampler::greedy(): temperature 0 with no
    // penalties and no logit bias. A temperature-0 request carrying either term
    // is NOT greedy -- it must take the host path, or the device argmax would
    // emit tokens the sampler would not have chosen, silently and
    // self-consistently (the route assertions below would also pass if the
    // sampler merely ignored the term, so each case proves the term binds).
    instinct::frontend::SamplingParams penalized;
    penalized.temperature = 0.0f;
    penalized.penalty_last_n = 8;
    penalized.penalty_repeat = 2.0f;
    const std::vector<std::int32_t> penalized_stream =
        run_single(penalized, 1, "temperature 0 + penalty", false);
    CHECK(plain.size() == penalized_stream.size());
    CHECK(penalized_stream != plain);

    instinct::frontend::SamplingParams biased;
    biased.temperature = 0.0f;
    biased.logit_bias.push_back({plain.front(), -1e4f});
    const std::vector<std::int32_t> biased_stream =
        run_single(biased, 1, "temperature 0 + logit bias", false);
    CHECK(biased_stream != plain);
    CHECK(biased_stream.front() != plain.front());
}

// Paged and contiguous KV agree bitwise with an f32 pool. An f16 pool rounds
// the keys and values attention reads, so its logits are only close.
using instinct::kernel::cuda::kPagedKvIsF32;

void check_parity(const std::vector<float>& contiguous,
                  const std::vector<float>& paged) {
    if constexpr (kPagedKvIsF32) {
        CHECK(contiguous == paged);
    } else {
        instinct::test::expect_close(paged, contiguous, "f16 paged parity", 0.3, 0.2);
    }
}

void check_paged_contiguous_parity(
    const instinct::models::qwen38::cuda::DeviceModel& device_model) {
    using instinct::models::qwen38::cuda::DeviceBatchState;
    using instinct::models::qwen38::cuda::DeviceModelState;
    using instinct::models::qwen38::cuda::DevicePagedKvPool;
    std::string error;
    const int vocab = static_cast<int>(device_model.config().vocab_size);
    const auto geometry =
        instinct::models::qwen38::attention_geometry(device_model.config());
    CHECK(geometry.has_value());
    const bool fa3 = instinct::kernel::cuda::attention_paged_fa3_supported(
        geometry->heads, geometry->kv_heads, geometry->key_length);
    auto pool =
        DevicePagedKvPool::allocate(device_model.config(), 128, 4, &error);
    if (!pool) throw std::runtime_error("parity pool: " + error);
    std::vector<float> contiguous_logits(static_cast<std::size_t>(vocab));
    std::vector<float> paged_logits(static_cast<std::size_t>(vocab));

    // Short prefill/decode: the prefill uses the wide span layout and decode
    // stays below the split-KV rung. Every step must be bitwise with contiguous.
    auto contiguous = device_model.new_state();
    auto paged = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&paged, &*pool, {0}));
    CHECK(paged.paged->decode_offset(0) == 0);
    CHECK(!paged.paged->decode_offset(-1));
    CHECK(!paged.paged->decode_offset(128));
    std::vector<std::int32_t> prompt(8);
    for (int i = 0; i < 8; ++i) prompt[i] = 200256 + i;
    CHECK(device_model.forward(prompt.data(), 8, &contiguous,
                               contiguous_logits.data(), &error));
    CHECK(device_model.forward(prompt.data(), 8, &paged, paged_logits.data(),
                               &error));
    check_parity(contiguous_logits, paged_logits);
    for (int step = 0; step < 7; ++step) {
        const std::int32_t token = instinct::test::argmax(contiguous_logits);
        CHECK(instinct::test::argmax(paged_logits) == token);
        CHECK(device_model.decode(token, &contiguous, contiguous_logits.data(),
                                  &error));
        CHECK(device_model.decode(token, &paged, paged_logits.data(), &error));
        check_parity(contiguous_logits, paged_logits);
    }

    auto deep_pool =
        DevicePagedKvPool::allocate(device_model.config(), 128, 17, &error);
    if (!deep_pool) throw std::runtime_error("parity deep pool: " + error);

    // Depth 97 decode takes the four-split rung (total 64..255).
    auto c96a = device_model.new_state();
    auto c96b = device_model.new_state();
    auto p96a = device_model.new_state();
    auto p96b = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&p96a, &*deep_pool, {8}));
    CHECK(device_model.bind_paged_kv(&p96b, &*deep_pool, {9}));
    CHECK(p96b.paged->decode_offset(7) ==
          static_cast<std::size_t>(9 * 128 + 7) * deep_pool->kv_dim);
    std::vector<std::int32_t> prompt96(96);
    for (int i = 0; i < 96; ++i) prompt96[i] = 7000 + i;
    CHECK(device_model.forward(prompt96.data(), 96, &c96a,
                               contiguous_logits.data(), &error));
    CHECK(device_model.forward(prompt96.data(), 96, &p96a, paged_logits.data(),
                               &error));
    check_parity(contiguous_logits, paged_logits);
    CHECK(device_model.forward(prompt96.data(), 96, &c96b, nullptr, &error));
    CHECK(device_model.forward(prompt96.data(), 96, &p96b, nullptr, &error));
    DeviceBatchState prompt96_scratch;
    DeviceModelState* c96_states[2] = {&c96a, &c96b};
    DeviceModelState* p96_states[2] = {&p96a, &p96b};
    const std::int32_t prompt96_tokens[2] = {11, 12};
    std::vector<float> c96_batch(2 * static_cast<std::size_t>(vocab));
    std::vector<float> p96_batch(2 * static_cast<std::size_t>(vocab));
    CHECK(device_model.decode_batch(prompt96_tokens, 2, c96_states,
                                    &prompt96_scratch, c96_batch.data(),
                                    &error));
    CHECK(device_model.decode_batch(prompt96_tokens, 2, p96_states,
                                    &prompt96_scratch, p96_batch.data(),
                                    &error));
    check_parity(c96_batch, p96_batch);
    CHECK(device_model.decode(13, &c96a, contiguous_logits.data(), &error));
    CHECK(device_model.decode(13, &p96a, paged_logits.data(), &error));
    check_parity(contiguous_logits, paged_logits);
    const auto& short_workspace = p96a.paged->attention_workspace.attention;
    CHECK(short_workspace.prefill_partials.size() == 0);
    CHECK((short_workspace.split_partials.size() == 0) == fa3);

    // Chunked 256-token prefill hits the prefill split rung on its second
    // chunk; serial and grouped decode at depth 257 hit the decode split rung.
    auto c0 = device_model.new_state();
    auto c1 = device_model.new_state();
    auto p0 = device_model.new_state();
    auto p1 = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&p0, &*deep_pool, {0, 1, 2}));
    CHECK(device_model.bind_paged_kv(&p1, &*deep_pool, {4, 5, 6}));
    std::vector<std::int32_t> long_prompt(256);
    for (int i = 0; i < 256; ++i) long_prompt[i] = 5000 + i;
    for (int i = 0; i < 2; ++i) {
        const std::int32_t* chunk = long_prompt.data() + i * 128;
        float* out = i == 1 ? contiguous_logits.data() : nullptr;
        CHECK(device_model.forward(chunk, 128, &c0, out, &error));
        CHECK(device_model.forward(chunk, 128, &p0,
                                   i == 1 ? paged_logits.data() : nullptr,
                                   &error));
        CHECK(device_model.forward(chunk, 128, &c1, nullptr, &error));
        CHECK(device_model.forward(chunk, 128, &p1, nullptr, &error));
    }
    check_parity(contiguous_logits, paged_logits);

    DeviceBatchState scratch;
    DeviceModelState* contiguous_states[2] = {&c0, &c1};
    DeviceModelState* paged_states[2] = {&p0, &p1};
    const std::int32_t batch_tokens[2] = {7, 8};
    std::vector<float> contiguous_batch(2 * static_cast<std::size_t>(vocab));
    std::vector<float> paged_batch(2 * static_cast<std::size_t>(vocab));
    CHECK(device_model.decode_batch(batch_tokens, 2, contiguous_states,
                                    &scratch, contiguous_batch.data(), &error));
    CHECK(device_model.decode_batch(batch_tokens, 2, paged_states, &scratch,
                                    paged_batch.data(), &error));
    check_parity(contiguous_batch, paged_batch);

    CHECK(device_model.decode(9, &c0, contiguous_logits.data(), &error));
    CHECK(device_model.decode(9, &p0, paged_logits.data(), &error));
    check_parity(contiguous_logits, paged_logits);

    DeviceModelState* contiguous_one[1] = {&c1};
    DeviceModelState* paged_one[1] = {&p1};
    const std::int32_t argmax_token = 10;
    std::int32_t contiguous_id = -1;
    std::int32_t paged_id = -1;
    CHECK(device_model.decode_batch_argmax(&argmax_token, 1, contiguous_one,
                                           &scratch, &contiguous_id, &error));
    DeviceBatchState paged_scratch;
    CHECK(device_model.decode_batch_argmax(&argmax_token, 1, paged_one,
                                           &paged_scratch, &paged_id, &error));
    // Close logits can still rank two near-equal tokens differently.
    // RoPE writes into an f32 pool directly; an f16 pool is filled from staging.
    if constexpr (kPagedKvIsF32) {
        CHECK(contiguous_id == paged_id);
        CHECK(paged_scratch.attention_k.size() == 0);
        CHECK(paged_scratch.attention_v.size() == 0);
    }
    // FA3 skips the legacy prefill split buffer, so the grouped path cannot
    // reuse it for decode and keeps its workspaces in batch scratch instead.
    const bool reuse_prefill =
        p1.paged->attention_workspace.attention.can_reuse_prefill_for_decode(
            *geometry);
    CHECK((paged_scratch.attention_workspace.qg.size() == 0) == reuse_prefill);
    CHECK(paged_scratch.attention_workspace.split_partials.size() == 0);
    CHECK((paged_scratch.gdn_workspace.qkv.size() == 0) == reuse_prefill);
    CHECK((paged_scratch.mlp_workspace.up.size() == 0) == reuse_prefill);

    // Depth 1025 batch decode takes the 64-split rung and exercises the gated
    // q8 combine for deeper splits, then serial decode at depth 1026 takes the
    // same rung through the single-sequence gated split; both must match
    // contiguous bitwise. The nine blocks are the ids left free in deep_pool
    // above.
    auto cdeep = device_model.new_state();
    auto pdeep = device_model.new_state();
    CHECK(device_model.bind_paged_kv(
        &pdeep, &*deep_pool, {3, 7, 10, 11, 12, 13, 14, 15, 16}));
    std::vector<std::int32_t> prompt1024(1024);
    for (int i = 0; i < 1024; ++i) prompt1024[i] = 9000 + i;
    for (int begin = 0; begin < 1024; begin += 128) {
        const std::int32_t* chunk = prompt1024.data() + begin;
        CHECK(device_model.forward(chunk, 128, &cdeep, nullptr, &error));
        CHECK(device_model.forward(chunk, 128, &pdeep, nullptr, &error));
    }
    DeviceModelState* cdeep_states[1] = {&cdeep};
    DeviceModelState* pdeep_states[1] = {&pdeep};
    const std::int32_t deep_token[1] = {42};
    CHECK(device_model.decode_batch(deep_token, 1, cdeep_states, &scratch,
                                    contiguous_logits.data(), &error));
    const auto& deep_workspace = pdeep.paged->attention_workspace.attention;
    const auto* prefill_partials = deep_workspace.prefill_partials.data();
    CHECK((prefill_partials == nullptr) == fa3);
    CHECK(device_model.decode_batch(deep_token, 1, pdeep_states, &paged_scratch,
                                    paged_logits.data(), &error));
    check_parity(contiguous_logits, paged_logits);
    CHECK(deep_workspace.prefill_partials.data() == prefill_partials);
    CHECK(paged_scratch.attention_workspace.split_partials.size() == 0);
    const std::int32_t deep_serial_token = 43;
    CHECK(device_model.decode(deep_serial_token, &cdeep,
                              contiguous_logits.data(), &error));
    CHECK(device_model.decode(deep_serial_token, &pdeep, paged_logits.data(),
                              &error));
    check_parity(contiguous_logits, paged_logits);
    CHECK(deep_workspace.prefill_partials.data() == prefill_partials);
    CHECK(deep_workspace.split_partials.size() == 0);

    constexpr int width = 4;
    DeviceModelState* mixed[width] = {&pdeep, &contiguous, &p96a, &c0};
    DeviceModelState* serial[width] = {&cdeep, &paged, &c96a, &p0};
    const LayerSplit split = layer_split(device_model.config());
    std::vector<float> mixed_logits(static_cast<std::size_t>(width) * vocab);
    std::int32_t mixed_ids[width];
    for (int step = 0; step < 3; ++step) {
        if (step == 2) {
            std::swap(mixed[0], mixed[3]);
            std::swap(serial[0], serial[3]);
        }
        const std::int32_t inputs[width] = {110 + step, 220 + step, 330 + step,
                                            440 + step};
        if (step == 1) {
            CHECK(device_model.decode_batch_argmax(
                inputs, width, mixed, &scratch, mixed_ids, &error));
        } else {
            CHECK(device_model.decode_batch(inputs, width, mixed, &scratch,
                                            mixed_logits.data(), &error));
        }
        CHECK(scratch.gdn_group_calls == split.gdn);
        CHECK(scratch.attention_group_calls == 2 * split.attention);
        for (int row = 0; row < width; ++row) {
            CHECK(device_model.decode(inputs[row], serial[row],
                                      contiguous_logits.data(), &error));
            CHECK(mixed[row]->length == serial[row]->length);
            if (step == 1) {
                if constexpr (kPagedKvIsF32) {
                    CHECK(mixed_ids[row] ==
                          instinct::test::argmax(contiguous_logits));
                }
            } else {
                const auto first = mixed_logits.begin() + row * vocab;
                check_parity(contiguous_logits, {first, first + vocab});
            }
        }
    }
    std::printf("real CUDA paged parity: %s with contiguous "
                "(short serial, split prefill, split serial/batch decode, "
                "deep gated split batch/serial decode, mixed KV batch)\n",
                kPagedKvIsF32 ? "bitwise" : "close");
}

// Async offload enqueues the device-to-host copies without draining the legacy
// stream. After one stream sync its host image must match the synchronous
// offload bit for bit.
void check_offload_async(const instinct::models::qwen38::cuda::DeviceModel& device_model) {
    using instinct::models::qwen38::cuda::DeviceHostImage;
    using instinct::models::qwen38::cuda::DeviceModel;
    std::string error;
    const int vocab = static_cast<int>(device_model.config().vocab_size);
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    auto state = device_model.new_state();
    std::vector<std::int32_t> prompt(96);
    for (int i = 0; i < 96; ++i) prompt[i] = 7000 + i;
    CHECK(device_model.forward(prompt.data(), 96, &state, logits.data(), &error));
    DeviceHostImage sync_image;
    DeviceHostImage async_image;
    CHECK(device_model.offload_state(state, &sync_image));
    CHECK(device_model.offload_state_async(state, &async_image));
    instinct::test::check_cuda(cudaStreamSynchronize(nullptr), "offload stream sync");
    std::ostringstream sync_bytes;
    std::ostringstream async_bytes;
    CHECK(DeviceModel::write_host_image(sync_bytes, sync_image));
    CHECK(DeviceModel::write_host_image(async_bytes, async_image));
    CHECK(sync_bytes.str() == async_bytes.str());
    std::printf("real CUDA offload async parity: bitwise with sync offload\n");
}

void check_paged_model(const instinct::models::qwen38::cuda::DeviceModel& device_model,
                       const std::vector<std::int32_t>& tokens,
                       const std::vector<float>& cpu_prefill_logits,
                       const std::vector<float>& cpu_decode_logits) {
    using instinct::models::qwen38::cuda::DeviceBatchState;
    using instinct::models::qwen38::cuda::DeviceHostImage;
    using instinct::models::qwen38::cuda::DeviceModelState;
    using instinct::models::qwen38::cuda::DevicePagedKvPool;
    using instinct::models::qwen38::cuda::DeviceSnapshot;
    std::string error;
    const int vocab = static_cast<int>(device_model.config().vocab_size);
    auto pool = DevicePagedKvPool::allocate(device_model.config(), 4, 4, &error);
    if (!pool) throw std::runtime_error("paged pool allocate: " + error);
    CHECK(!DevicePagedKvPool::allocate(device_model.config(), 0, 4, &error));
    const std::vector<int> table = {2, 0, 3, 1};  // covers 16 tokens
    auto paged_state = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&paged_state, &*pool, table));
    auto bad_state = device_model.new_state();
    CHECK(!device_model.bind_paged_kv(&bad_state, nullptr, table));
    CHECK(!device_model.bind_paged_kv(&bad_state, &*pool, {}));
    CHECK(!device_model.bind_paged_kv(&bad_state, &*pool, {99}));
    CHECK(!device_model.bind_paged_kv(&bad_state, &*pool, {2, 2}));
    CHECK(!device_model.bind_paged_kv(nullptr, &*pool, table));

    std::vector<float> logits(static_cast<std::size_t>(vocab));
    const int seq = static_cast<int>(tokens.size());
    // Chunked paged prefill: 4 tokens then 5, crossing block boundaries.
    CHECK(device_model.forward(tokens.data(), 4, &paged_state, nullptr, &error));
    CHECK(device_model.forward(tokens.data() + 4, seq - 4, &paged_state,
                               logits.data(), &error));
    CHECK(paged_state.length == seq);
    const auto prefill_diff = logits_diff(logits, cpu_prefill_logits);
    std::printf("real CUDA paged model prefill: seq=%d max_abs=%.6g max_rel=%.6g\n",
                seq, prefill_diff.first, prefill_diff.second);
    instinct::test::expect_close(logits, cpu_prefill_logits,
                                 "cuda paged model prefill", 0.3, 0.2);

    const std::int32_t next = 1004;
    CHECK(device_model.decode(next, &paged_state, logits.data(), &error));
    CHECK(paged_state.length == seq + 1);
    const auto decode_diff = logits_diff(logits, cpu_decode_logits);
    std::printf("real CUDA paged model decode: max_abs=%.6g max_rel=%.6g\n",
                decode_diff.first, decode_diff.second);
    instinct::test::expect_close(logits, cpu_decode_logits,
                                 "cuda paged model decode", 0.15, 0.1);

    // MTP draft, snapshot/restore, clone, offload/reload and speculative
    // decode are supported for paged states.
    DeviceBatchState batch_scratch;
    std::vector<float> mtp_logits(static_cast<std::size_t>(vocab));
    CHECK(device_model.mtp_decode(next, &paged_state, mtp_logits.data(),
                                  &error));
    CHECK(paged_state.mtp_length == 1);
    DeviceSnapshot snapshot;
    CHECK(device_model.save_state(paged_state, &snapshot));
    std::vector<float> replay_first(static_cast<std::size_t>(vocab));
    std::vector<float> replay_second(static_cast<std::size_t>(vocab));
    CHECK(device_model.decode(7, &paged_state, replay_first.data(), &error));
    CHECK(device_model.restore_state(&paged_state, snapshot));
    CHECK(device_model.decode(7, &paged_state, replay_second.data(), &error));
    CHECK(replay_first == replay_second);
    auto contiguous_snapshot_state = device_model.new_state();
    CHECK(!device_model.restore_state(&contiguous_snapshot_state, snapshot));

    auto contiguous_state = device_model.new_state();
    CHECK(device_model.forward(tokens.data(), seq, &contiguous_state, nullptr,
                               &error));
    DeviceSnapshot contiguous_snapshot;
    CHECK(device_model.save_state(contiguous_state, &contiguous_snapshot));
    CHECK(!device_model.restore_state(&paged_state, contiguous_snapshot));
    auto contiguous_clone = device_model.new_state();
    CHECK(device_model.clone_state(paged_state, &contiguous_clone));
    CHECK(!contiguous_clone.paged);
    CHECK(contiguous_clone.length == paged_state.length);
    CHECK(contiguous_clone.mtp_length == paged_state.mtp_length);

    auto clone_pool =
        DevicePagedKvPool::allocate(device_model.config(), 4, 8, &error);
    if (!clone_pool) throw std::runtime_error("clone paged pool: " + error);
    auto round_trip = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&round_trip, &*clone_pool, {6}));
    auto empty_clone = device_model.new_state();
    CHECK(device_model.clone_state(round_trip, &empty_clone));
    CHECK(empty_clone.length == 0 && !empty_clone.paged);
    CHECK(device_model.clone_state(empty_clone, &round_trip));
    CHECK(round_trip.length == 0 && round_trip.paged);
    auto missing_kv = device_model.new_state();
    missing_kv.length = 1;
    CHECK(!device_model.clone_state(missing_kv, &round_trip));
    CHECK(!device_model.clone_state(contiguous_clone, &round_trip));
    CHECK(round_trip.length == 0 && !round_trip.failed);
    CHECK(device_model.update_paged_kv_table(&round_trip, {6, 4, 7, 5}));
    CHECK(device_model.clone_state(contiguous_clone, &round_trip));
    CHECK(round_trip.length == paged_state.length);
    CHECK(round_trip.mtp_length == paged_state.mtp_length);
    for (const auto& layer : round_trip.layers) {
        CHECK(layer.attention.k.size() == 0 && layer.attention.v.size() == 0);
    }
    auto clone_destination = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&clone_destination, &*clone_pool,
                                     {0, 2, 1, 3}));
    CHECK(device_model.clone_state(paged_state, &clone_destination));
    DeviceModelState* clones[] = {&clone_destination, &contiguous_clone,
                                  &round_trip};
    std::vector<float> source_next(static_cast<std::size_t>(vocab));
    std::vector<float> clone_next(static_cast<std::size_t>(vocab));
    // A contiguous clone appends f32 rows where an f16 pool appends f16.
    const auto check_clone = [&](const DeviceModelState& clone) {
        if (clone.paged) CHECK(source_next == clone_next);
        else check_parity(source_next, clone_next);
    };
    CHECK(device_model.mtp_decode(7, &paged_state, source_next.data(), &error));
    for (auto* clone : clones) {
        CHECK(device_model.mtp_decode(7, clone, clone_next.data(), &error));
        check_clone(*clone);
        check_gdn_sharing(device_model.config(), paged_state, *clone, true);
    }
    CHECK(device_model.decode(7, &paged_state, source_next.data(), &error));
    for (auto* clone : clones) {
        check_gdn_sharing(device_model.config(), paged_state, *clone, false);
        CHECK(device_model.decode(7, clone, clone_next.data(), &error));
        check_clone(*clone);
    }

    // A layer image holds f32 rows, so an f16 pool refuses one; the paged
    // wrapper parks by block (check_paged_wrapper).
    if constexpr (kPagedKvIsF32) {
        DeviceHostImage paged_image;
        CHECK(device_model.offload_state(paged_state, &paged_image));
        CHECK(paged_image.length == paged_state.length);
        auto reload_pool =
            DevicePagedKvPool::allocate(device_model.config(), 4, 4, &error);
        if (!reload_pool) throw std::runtime_error("reload paged pool: " + error);
        auto reloaded_state = device_model.new_state();
        CHECK(device_model.bind_paged_kv(&reloaded_state, &*reload_pool,
                                         {1, 3, 0, 2}));
        CHECK(device_model.reload_state(paged_image, &reloaded_state));
        CHECK(reloaded_state.length == paged_state.length);
        CHECK(reloaded_state.mtp_length == paged_state.mtp_length);
        std::vector<float> source_after(static_cast<std::size_t>(vocab));
        std::vector<float> reloaded_after(static_cast<std::size_t>(vocab));
        CHECK(device_model.decode(8, &paged_state, source_after.data(), &error));
        CHECK(device_model.decode(8, &reloaded_state, reloaded_after.data(),
                                  &error));
        CHECK(source_after == reloaded_after);
        std::vector<float> source_mtp(static_cast<std::size_t>(vocab));
        std::vector<float> reloaded_mtp(static_cast<std::size_t>(vocab));
        CHECK(device_model.mtp_decode(9, &paged_state, source_mtp.data(), &error));
        CHECK(device_model.mtp_decode(9, &reloaded_state, reloaded_mtp.data(),
                                      &error));
        CHECK(source_mtp == reloaded_mtp);

        // Host images are representation-agnostic: a contiguous image reloads into
        // a bound paged destination through its block table.
        DeviceHostImage contiguous_image;
        CHECK(device_model.offload_state(contiguous_state, &contiguous_image));
        auto cross_pool =
            DevicePagedKvPool::allocate(device_model.config(), 4, 3, &error);
        if (!cross_pool) throw std::runtime_error("cross paged pool: " + error);
        auto cross_state = device_model.new_state();
        CHECK(device_model.bind_paged_kv(&cross_state, &*cross_pool, {0, 1, 2}));
        CHECK(device_model.reload_state(contiguous_image, &cross_state));
        std::vector<float> cross_logits(static_cast<std::size_t>(vocab));
        CHECK(device_model.decode(next, &cross_state, cross_logits.data(), &error));
        instinct::test::expect_close(cross_logits, cpu_decode_logits,
                                     "cuda paged reload contiguous image", 0.15,
                                     0.1);
    } else {
        DeviceHostImage refused;
        CHECK(!device_model.offload_state(paged_state, &refused));
    }

    auto short_state = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&short_state, &*pool, {2}));
    CHECK(!device_model.forward(tokens.data(), 5, &short_state, nullptr,
                                &error));  // one 4-token block cannot cover 5
    CHECK(!short_state.failed);

    // Dynamic block-table update: grow tables across prompt chunks, reject
    // invalid updates without disturbing the state, and match a full-table
    // reference run.
    auto dyn_pool = DevicePagedKvPool::allocate(
        device_model.config(), 4, 4, &error);
    auto ref_pool = DevicePagedKvPool::allocate(
        device_model.config(), 4, 4, &error);
    if (!dyn_pool || !ref_pool) {
        throw std::runtime_error("dynamic paged pool: " + error);
    }
    auto dyn_state = device_model.new_state();
    auto ref_state = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&dyn_state, &*dyn_pool, {2}));
    CHECK(device_model.bind_paged_kv(&ref_state, &*ref_pool, {2, 0, 3, 1}));
    CHECK(device_model.forward(tokens.data(), 4, &dyn_state, nullptr, &error));
    CHECK(device_model.forward(tokens.data(), 4, &ref_state, nullptr, &error));
    CHECK(device_model.update_paged_kv_table(&dyn_state, {2, 0}));
    CHECK(device_model.forward(tokens.data() + 4, 4, &dyn_state, nullptr,
                               &error));
    CHECK(device_model.forward(tokens.data() + 4, 4, &ref_state, nullptr,
                               &error));
    CHECK(device_model.update_paged_kv_table(&dyn_state, {2, 0, 3}));
    std::vector<float> dyn_logits(static_cast<std::size_t>(vocab));
    std::vector<float> ref_logits(static_cast<std::size_t>(vocab));
    CHECK(device_model.forward(tokens.data() + 8, 1, &dyn_state,
                               dyn_logits.data(), &error));
    CHECK(device_model.forward(tokens.data() + 8, 1, &ref_state,
                               ref_logits.data(), &error));
    instinct::test::expect_close(dyn_logits, ref_logits,
                                 "cuda paged dynamic table update", 1e-4,
                                 1e-4);
    CHECK(!device_model.update_paged_kv_table(&dyn_state, {2, 0}));
    CHECK(!device_model.update_paged_kv_table(&dyn_state, {0, 2, 3}));
    CHECK(!device_model.update_paged_kv_table(&dyn_state, {2, 2, 0}));
    CHECK(!device_model.update_paged_kv_table(&dyn_state, {2, 0, 99}));
    CHECK(!device_model.update_paged_kv_table(nullptr, {2, 0, 3}));
    auto non_paged = device_model.new_state();
    CHECK(!device_model.update_paged_kv_table(&non_paged, {0}));
    std::vector<float> dyn_next(static_cast<std::size_t>(vocab));
    std::vector<float> ref_next(static_cast<std::size_t>(vocab));
    CHECK(device_model.decode(7, &dyn_state, dyn_next.data(), &error));
    CHECK(device_model.decode(7, &ref_state, ref_next.data(), &error));
    instinct::test::expect_close(dyn_next, ref_next,
                                 "cuda paged dynamic table decode", 1e-4,
                                 1e-4);

    // bind_paged_kv preallocates table capacity for min(context, pool) blocks,
    // so appends keep the device table pointer stable (no realloc/D2D copy).
    auto cap_pool = DevicePagedKvPool::allocate(
        device_model.config(), 4, 4, &error);
    if (!cap_pool) throw std::runtime_error("capacity paged pool: " + error);
    auto cap_state = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&cap_state, &*cap_pool, {2}));
    const int* cap_table = cap_state.paged->table();
    CHECK(device_model.update_paged_kv_table(&cap_state, {2, 0}));
    CHECK(cap_state.paged->table() == cap_table);
    CHECK(device_model.update_paged_kv_table(&cap_state, {2, 0, 3}));
    CHECK(cap_state.paged->table() == cap_table);

    // Paged grouped decode: two sequences share a physical prefix block while
    // their tails occupy different physical blocks of one pool. The batch rows
    // must match the paged serial/CPU references.
    auto batch_pool = DevicePagedKvPool::allocate(
        device_model.config(), 4, 8, &error);
    if (!batch_pool) throw std::runtime_error("batch paged pool: " + error);
    const std::vector<int> table_a = {2, 0, 3};
    const std::vector<int> table_b = {2, 4, 5};
    std::vector<std::int32_t> prompt_b = tokens;
    for (std::size_t i = 4; i < prompt_b.size(); ++i) {
        prompt_b[i] = static_cast<std::int32_t>(1100 + i * 7);
    }
    auto state_a = device_model.new_state();
    auto state_b = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&state_a, &*batch_pool, table_a));
    CHECK(device_model.bind_paged_kv(&state_b, &*batch_pool, table_b));
    CHECK(device_model.forward(tokens.data(), seq, &state_a, nullptr, &error));
    CHECK(device_model.forward(prompt_b.data(), seq, &state_b, nullptr, &error));
    std::vector<float> serial_b(static_cast<std::size_t>(vocab));
    CHECK(device_model.decode(1204, &state_b, serial_b.data(), &error));

    auto state_b2 = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&state_b2, &*batch_pool, table_b));
    CHECK(device_model.forward(prompt_b.data(), seq, &state_b2, nullptr,
                               &error));
    DeviceModelState* batch_states[2] = {&state_a, &state_b2};
    const std::int32_t paged_batch_tokens[2] = {1004, 1204};
    std::vector<float> paged_batch_logits(static_cast<std::size_t>(2) * vocab);
    CHECK(device_model.decode_batch(paged_batch_tokens, 2, batch_states,
                                    &batch_scratch, paged_batch_logits.data(),
                                    &error));
    CHECK(state_a.length == seq + 1 && state_b2.length == seq + 1);
    const std::vector<float> row_a(
        paged_batch_logits.begin(), paged_batch_logits.begin() + vocab);
    const std::vector<float> row_b(
        paged_batch_logits.begin() + vocab, paged_batch_logits.end());
    instinct::test::expect_close(row_a, cpu_decode_logits,
                                 "cuda paged batch row A", 0.15, 0.1);
    instinct::test::expect_close(row_b, serial_b,
                                 "cuda paged batch row B", 1e-4, 1e-4);

    auto dense = device_model.new_state();
    DeviceModelState* distinct_pools[] = {&state_a, &dense, &short_state};
    const std::int32_t invalid_tokens[] = {1004, 1204, 1304};
    std::int32_t invalid_ids[3];
    CHECK(!device_model.decode_batch_argmax(
        invalid_tokens, 3, distinct_pools, &batch_scratch, invalid_ids, &error));
    CHECK(error.find("share one pool") != std::string::npos);
    CHECK(!state_a.failed && !dense.failed && !short_state.failed);
    CHECK(state_a.length == seq + 1);
    CHECK(dense.length == 0 && short_state.length == 0);

    CHECK(device_model.forward(tokens.data(), 4, &short_state, nullptr, &error));
    DeviceModelState* short_table[] = {&dense, &short_state};
    CHECK(!device_model.decode_batch(paged_batch_tokens, 2, short_table,
                                     &batch_scratch, paged_batch_logits.data(),
                                     &error));
    CHECK(error.find("does not cover batch index 1") != std::string::npos);
    CHECK(!dense.failed && !short_state.failed);
    CHECK(dense.length == 0 && short_state.length == 4);

    // Paged speculative decode: greedy draft/verify matches plain paged decode.
    auto spec_pool = DevicePagedKvPool::allocate(
        device_model.config(), 4, 6, &error);
    if (!spec_pool) throw std::runtime_error("spec paged pool: " + error);
    const std::vector<int> plain_table = {0, 1, 2};
    const std::vector<int> spec_table = {3, 4, 5};
    auto plain_state = device_model.new_state();
    auto spec_state = device_model.new_state();
    CHECK(device_model.bind_paged_kv(&plain_state, &*spec_pool, plain_table));
    CHECK(device_model.bind_paged_kv(&spec_state, &*spec_pool, spec_table));
    const std::int32_t spec_prompt[3] = {1000, 1001, 1002};
    std::vector<float> plain_logits(static_cast<std::size_t>(vocab));
    std::vector<float> spec_logits(static_cast<std::size_t>(vocab));
    CHECK(device_model.forward(spec_prompt, 3, &plain_state, plain_logits.data(),
                               &error));
    CHECK(device_model.forward(spec_prompt, 3, &spec_state, spec_logits.data(),
                               &error));
    std::vector<std::int32_t> plain_stream;
    for (int step = 0; step < 8; ++step) {
        const std::int32_t token = instinct::test::argmax(plain_logits);
        plain_stream.push_back(token);
        CHECK(device_model.decode(token, &plain_state, plain_logits.data(),
                                  &error));
    }
    std::vector<std::int32_t> spec_stream;
    int accepted_drafts = 0;
    for (int step = 0; step < 4; ++step) {
        std::int32_t pair[2];
        bool accepted = false;
        CHECK(device_model.speculative_step(
            spec_logits.data(), &spec_state, &snapshot, spec_logits.data(),
            pair, &accepted, &error));
        spec_stream.push_back(pair[0]);
        spec_stream.push_back(pair[1]);
        accepted_drafts += accepted;
    }
    CHECK(spec_stream == plain_stream);
    CHECK(accepted_drafts > 0);
    instinct::test::expect_close(spec_logits, plain_logits,
                                 "cuda paged speculative vs plain logits", 0.3,
                                 0.2);
    std::printf("real CUDA paged speculative: accepted %d/4 drafts\n",
                accepted_drafts);
}

void check_paged_wrapper(
    instinct::models::qwen38::cuda::DeviceModel model,
    const std::vector<std::int32_t>& tokens,
    const std::vector<float>& cpu_prefill_logits,
    const std::vector<float>& cpu_decode_logits) {
    using instinct::models::qwen38::cuda::PagedDeviceModel;
    std::string error;
    // The pool is capped at 32 tokens: the default reserve would only rule out a
    // shared card.
    auto paged = PagedDeviceModel::create(std::move(model), 4, 0, 2, &error, 32,
                                          std::size_t{1} << 30);
    if (!paged) throw std::runtime_error("PagedDeviceModel::create: " + error);
    const int vocab = static_cast<int>(paged->config().vocab_size);
    CHECK(paged->pool_blocks() == 8);
    CHECK(paged->free_blocks() == 8);
    const int seq = static_cast<int>(tokens.size());
    {
        auto state = paged->new_state();
        std::vector<float> logits(static_cast<std::size_t>(vocab));
        CHECK(paged->forward(tokens.data(), seq, &state, logits.data(), &error));
        instinct::test::expect_close(logits, cpu_prefill_logits,
                                     "cuda paged wrapper prefill", 0.3, 0.2);
        CHECK(paged->free_blocks() == 5);

        auto clone = paged->new_state();
        CHECK(paged->clone_state(state, &clone));
        CHECK(clone.device.length == seq);
        CHECK(paged->free_blocks() == 4);
        CHECK(state.device.paged.has_value() &&
              clone.device.paged.has_value());
        const auto& source_blocks = state.device.paged->blocks;
        const auto& clone_blocks = clone.device.paged->blocks;
        CHECK(source_blocks.size() == 3 && clone_blocks.size() == 3);
        CHECK(clone_blocks[0] == source_blocks[0]);
        CHECK(clone_blocks[1] == source_blocks[1]);
        CHECK(clone_blocks[2] != source_blocks[2]);
        std::vector<float> first(static_cast<std::size_t>(vocab));
        std::vector<float> second(static_cast<std::size_t>(vocab));
        CHECK(paged->decode(1004, &state, first.data(), &error));
        CHECK(paged->decode(1004, &clone, second.data(), &error));
        CHECK(first == second);
        instinct::test::expect_close(first, cpu_decode_logits,
                                     "cuda paged wrapper decode", 0.15, 0.1);

        instinct::models::qwen38::cuda::DeviceHostImage image;
        CHECK(paged->offload_state(state, &image));
        CHECK(image.blocks.size() == 3);
        // Parking an unchanged state again copies only its partial tail.
        instinct::models::qwen38::cuda::DeviceHostImage again;
        CHECK(paged->offload_state(state, &again));
        CHECK(again.blocks.size() == 3);
        CHECK(again.blocks[0] == image.blocks[0]);
        CHECK(again.blocks[1] == image.blocks[1]);
        CHECK(again.blocks[2] != image.blocks[2]);
        state = paged->new_state();
        CHECK(paged->free_blocks() == 5);
        // The two full blocks are still on the device, held by the clone.
        CHECK(paged->reload_state(image, &state));
        CHECK(paged->free_blocks() == 4);
        std::vector<float> from_clone(static_cast<std::size_t>(vocab));
        std::vector<float> from_reloaded(static_cast<std::size_t>(vocab));
        CHECK(paged->decode(7, &clone, from_clone.data(), &error));
        CHECK(paged->decode(7, &state, from_reloaded.data(), &error));
        CHECK(from_clone == from_reloaded);

        // A persisted image restores into blocks of its own.
        {
            std::stringstream stream;
            CHECK(PagedDeviceModel::write_host_image(stream, image));
            instinct::models::qwen38::cuda::DeviceHostImage loaded;
            CHECK(PagedDeviceModel::read_host_image(stream, &loaded));
            auto restored = paged->new_state();
            CHECK(paged->reload_state(loaded, &restored));
            std::vector<float> from_loaded(static_cast<std::size_t>(vocab));
            CHECK(paged->decode(7, &restored, from_loaded.data(), &error));
            CHECK(from_loaded == from_clone);
        }

        auto too_long = paged->new_state();
        std::vector<std::int32_t> long_tokens(33);
        for (int i = 0; i < 33; ++i) {
            long_tokens[static_cast<std::size_t>(i)] = i % vocab;
        }
        std::vector<float> out(static_cast<std::size_t>(vocab));
        CHECK(!paged->forward(long_tokens.data(), 33, &too_long, out.data(),
                              &error));
        CHECK(error.find("exhausted") != std::string::npos);
        CHECK(too_long.device.length == 0u);
    }
    CHECK(paged->free_blocks() == static_cast<std::size_t>(paged->pool_blocks()));

    // A block rewritten after a rewind loses its host copy.
    {
        auto state = paged->new_state();
        std::vector<float> logits(static_cast<std::size_t>(vocab));
        CHECK(paged->forward(tokens.data(), 7, &state, logits.data(), &error));
        instinct::models::qwen38::cuda::DeviceSnapshot snapshot;
        CHECK(paged->save_state(state, &snapshot));
        instinct::models::qwen38::cuda::DeviceHostImage before;
        instinct::models::qwen38::cuda::DeviceHostImage after;
        CHECK(paged->decode(7, &state, logits.data(), &error));
        CHECK(paged->offload_state(state, &before));
        CHECK(paged->restore_state(&state, snapshot));
        CHECK(paged->decode(11, &state, logits.data(), &error));
        CHECK(paged->offload_state(state, &after));
        CHECK(before.blocks.size() == 2 && after.blocks.size() == 2);
        CHECK(after.blocks[0] == before.blocks[0]);
        CHECK(after.blocks[1] != before.blocks[1]);
    }
    CHECK(paged->free_blocks() == static_cast<std::size_t>(paged->pool_blocks()));

    // Block-aligned clone shares every full block with no copy and no new
    // allocation; the source can be dropped before the clone appends, which
    // allocates a fresh block and still matches an independent prefill.
    {
        std::vector<std::int32_t> first8(tokens.begin(), tokens.begin() + 8);
        auto source = paged->new_state();
        std::vector<float> prefill(static_cast<std::size_t>(vocab));
        CHECK(paged->forward(first8.data(), 8, &source, prefill.data(),
                             &error));
        CHECK(paged->free_blocks() == 6);
        auto shared = paged->new_state();
        CHECK(paged->clone_state(source, &shared));
        CHECK(paged->free_blocks() == 6);
        CHECK(source.device.paged.has_value() &&
              shared.device.paged.has_value());
        CHECK(shared.device.paged->blocks == source.device.paged->blocks);
        CHECK(shared.device.paged->blocks.size() == 2);
        check_gdn_sharing(paged->config(), source.device, shared.device,
                          true);
        const auto* first_gdn = shared.device.layers.front().gdn();
        CHECK(first_gdn != nullptr);
        source = paged->new_state();
        CHECK(paged->free_blocks() == 6);
        std::vector<float> shared_next(static_cast<std::size_t>(vocab));
        CHECK(paged->decode(7, &shared, shared_next.data(), &error));
        CHECK(shared.device.layers.front().gdn() == first_gdn);
        CHECK(paged->free_blocks() == 5);

        auto reference = paged->new_state();
        std::vector<float> ref_prefill(static_cast<std::size_t>(vocab));
        CHECK(paged->forward(first8.data(), 8, &reference,
                             ref_prefill.data(), &error));
        std::vector<float> ref_next(static_cast<std::size_t>(vocab));
        CHECK(paged->decode(7, &reference, ref_next.data(), &error));
        CHECK(shared_next == ref_next);
    }
    CHECK(paged->free_blocks() == static_cast<std::size_t>(paged->pool_blocks()));
}

void check_real_model() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    instinct::loader::GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path),
                                                   &gguf_error);
    if (!gguf) throw std::runtime_error("parse_gguf: " + gguf_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};

    std::string error;
    auto cpu_model = instinct::models::qwen38::Model::load(*gguf, file, &error);
    if (!cpu_model) throw std::runtime_error("CPU Model::load: " + error);
    auto device_model = instinct::models::qwen38::cuda::DeviceModel::load(
        *gguf, file, &error);
    if (!device_model) throw std::runtime_error("DeviceModel::load: " + error);
    CHECK(device_model->config().vocab_size == cpu_model->config().vocab_size);
    const int vocab = static_cast<int>(device_model->config().vocab_size);
#if defined(INSTINCT_WITH_CROQTILE)
    check_prefill_plan_routing(*gguf, *device_model);
#endif

    // Nine tokens: one full 8-token prefill tile plus a one-token tail.
    const std::vector<std::int32_t> tokens = {1000, 1001, 1002, 1003, 1004,
                                              1005, 1006, 1007, 1008};
    const int seq = static_cast<int>(tokens.size());
    auto cpu_state = cpu_model->new_state();
    auto device_state = device_model->new_state();
    std::vector<float> cpu_logits(vocab);
    std::vector<float> device_logits(vocab);
    if (!cpu_model->forward(tokens.data(), seq, &cpu_state, cpu_logits.data(),
                            &error)) {
        throw std::runtime_error("CPU forward: " + error);
    }
    if (!device_model->forward(tokens.data(), seq, &device_state,
                               device_logits.data(), &error)) {
        throw std::runtime_error("device forward: " + error);
    }
    const std::vector<float> cpu_prefill_logits = cpu_logits;
    const auto prefill_diff = logits_diff(device_logits, cpu_logits);
    std::printf("real CUDA model prefill: seq=%d max_abs=%.6g max_rel=%.6g\n", seq,
                prefill_diff.first, prefill_diff.second);
    // Prefill runs the Q4_0 tiles through int8 dp4a (quantized activations), so
    // the comparison is a tolerance against the exact-f32 CPU path rather than
    // bitwise: measured max_abs 0.084 and max_rel 0.073 at nine tokens.
    instinct::test::expect_close(device_logits, cpu_logits, "cuda real model prefill",
                                 0.3, 0.2);
    const std::int32_t expected_token = instinct::test::argmax(cpu_logits);

    const std::int32_t next = 1004;
    if (!cpu_model->decode(next, &cpu_state, cpu_logits.data(), &error)) {
        throw std::runtime_error("CPU decode: " + error);
    }
    if (!device_model->decode(next, &device_state, device_logits.data(), &error)) {
        throw std::runtime_error("device decode: " + error);
    }
    const auto decode_diff = logits_diff(device_logits, cpu_logits);
    std::printf("real CUDA model decode: max_abs=%.6g max_rel=%.6g\n",
                decode_diff.first, decode_diff.second);
    // The decode step now quantizes its Q4_0 activations too, and its state was
    // built by the dp4a prefill; measured max_abs ~0.09.
    instinct::test::expect_close(device_logits, cpu_logits, "cuda real model decode",
                                 0.15, 0.1);
    CHECK(device_state.length == seq + 1);
    CHECK(cpu_state.length == seq + 1);
    check_paged_contiguous_parity(*device_model);
    check_offload_async(*device_model);
    check_paged_model(*device_model, tokens, cpu_prefill_logits, cpu_logits);

    // MTP draft parity: both backends draft from the same h_nextn and token.
    const std::int32_t draft_input = instinct::test::argmax(cpu_logits);
    std::vector<float> cpu_mtp(vocab);
    std::vector<float> device_mtp(vocab);
    if (!cpu_model->mtp_decode(draft_input, &cpu_state, cpu_mtp.data(), &error)) {
        throw std::runtime_error("CPU mtp_decode: " + error);
    }
    if (!device_model->mtp_decode(draft_input, &device_state, device_mtp.data(),
                                  &error)) {
        throw std::runtime_error("device mtp_decode: " + error);
    }
    const auto mtp_diff = logits_diff(device_mtp, cpu_mtp);
    std::printf("real CUDA model MTP: max_abs=%.6g max_rel=%.6g\n", mtp_diff.first,
                mtp_diff.second);
    instinct::test::expect_close(device_mtp, cpu_mtp, "cuda real model MTP", 0.15, 0.1);
    CHECK(device_state.mtp_length == 1 && cpu_state.mtp_length == 1);

    // Device snapshot/restore replay must be bitwise exact.
    instinct::models::qwen38::cuda::DeviceSnapshot snapshot;
    CHECK(device_model->save_state(device_state, &snapshot));
    std::vector<float> replayed(vocab);
    const std::int32_t replay_token = instinct::test::argmax(device_logits);
    CHECK(device_model->decode(replay_token, &device_state, replayed.data(), &error));
    CHECK(device_model->restore_state(&device_state, snapshot));
    std::vector<float> replayed_again(vocab);
    CHECK(device_model->decode(replay_token, &device_state, replayed_again.data(),
                               &error));
    CHECK(replayed_again == replayed);
    snapshot.length = device_state.length + 1;
    CHECK(!device_model->restore_state(&device_state, snapshot));
    instinct::models::qwen38::cuda::DeviceSnapshot wrong_layers;
    CHECK(!device_model->restore_state(&device_state, wrong_layers));

    // The draft cache and h_nextn are part of the snapshot too.
    instinct::models::qwen38::cuda::DeviceSnapshot mtp_snapshot;
    CHECK(device_model->save_state(device_state, &mtp_snapshot));
    std::vector<float> mtp_first(vocab);
    std::vector<float> mtp_again(vocab);
    CHECK(device_model->mtp_decode(draft_input, &device_state, mtp_first.data(),
                                   &error));
    CHECK(device_model->restore_state(&device_state, mtp_snapshot));
    CHECK(device_model->mtp_decode(draft_input, &device_state, mtp_again.data(),
                                   &error));
    CHECK(mtp_again == mtp_first);

    // Greedy speculative decoding must match plain greedy on the device too.
    {
        const std::int32_t spec_prompt[3] = {1000, 1001, 1002};
        constexpr int kTokens = 8;
        auto plain_state = device_model->new_state();
        std::vector<float> plain_logits(vocab);
        CHECK(device_model->forward(spec_prompt, 3, &plain_state, plain_logits.data(),
                                    &error));
        std::vector<std::int32_t> plain;
        for (int i = 0; i < kTokens; ++i) {
            const std::int32_t token = instinct::test::argmax(plain_logits);
            plain.push_back(token);
            CHECK(device_model->decode(token, &plain_state, plain_logits.data(),
                                       &error));
        }
        auto spec_state = device_model->new_state();
        instinct::models::qwen38::cuda::DeviceSnapshot spec_scratch;
        std::vector<float> spec_logits(vocab);
        CHECK(device_model->forward(spec_prompt, 3, &spec_state, spec_logits.data(),
                                    &error));
        std::vector<std::int32_t> spec;
        int accepted = 0;
        for (int step = 0; step < kTokens / 2; ++step) {
            std::int32_t pair[2];
            bool hit = false;
            CHECK(device_model->speculative_step(
                spec_logits.data(), &spec_state, &spec_scratch, spec_logits.data(),
                pair, &hit, &error));
            spec.push_back(pair[0]);
            spec.push_back(pair[1]);
            accepted += hit;
        }
        CHECK(spec == plain);
        // Both paths quantize their activations now, but the 2-token verify and
        // two single-token decodes still round the surrounding attention/GDN
        // state differently; a hidden state that lands on the other side of a
        // q8 block scale changes the logits by up to the quantization error
        // (measured ~0.17 absolute). Greedy token equality above is the parity
        // contract; the logits use the same tolerance as prefill.
        const auto spec_diff = logits_diff(spec_logits, plain_logits);
        std::printf("spec vs plain final logits max_abs=%.9g max_rel=%.9g\n",
                    spec_diff.first, spec_diff.second);
        instinct::test::expect_close(spec_logits, plain_logits,
                                     "cuda speculative vs plain logits", 0.3, 0.2);
        std::printf("real CUDA speculative step: accepted %d/%d drafts\n", accepted,
                    kTokens / 2);
        CHECK(accepted > 0);
    }

    // clone_state into a fresh state must decode bitwise-identically.
    {
        const std::int32_t clone_prompt[3] = {1000, 1001, 1002};
        auto clone_source = device_model->new_state();
        std::vector<float> clone_logits(vocab);
        CHECK(device_model->forward(clone_prompt, 3, &clone_source,
                                    clone_logits.data(), &error));
        auto clone_destination = device_model->new_state();
        CHECK(device_model->clone_state(clone_source, &clone_destination));
        CHECK(clone_destination.length == clone_source.length);
        check_gdn_sharing(device_model->config(), clone_source,
                          clone_destination, true);
        instinct::models::qwen38::cuda::DeviceSnapshot prefix;
        CHECK(device_model->save_state(clone_source, &prefix));
        std::vector<float> source_logits(vocab);
        std::vector<float> destination_logits(vocab);
        const std::int32_t token = instinct::test::argmax(clone_logits);
        CHECK(device_model->decode(token, &clone_source, source_logits.data(),
                                   &error));
        CHECK(device_model->decode(token, &clone_destination,
                                   destination_logits.data(), &error));
        CHECK(source_logits == destination_logits);
        auto peer = device_model->new_state();
        CHECK(device_model->clone_state(clone_source, &peer));
        CHECK(device_model->restore_state(&clone_source, prefix));
        check_gdn_sharing(device_model->config(), clone_source, peer, false);
        CHECK(device_model->decode(token, &clone_source, source_logits.data(),
                                   &error));
        CHECK(source_logits == destination_logits);

        auto sibling = device_model->new_state();
        CHECK(device_model->clone_state(peer, &sibling));
        instinct::models::qwen38::cuda::DeviceModelState* branches[] = {
            &peer, &sibling};
        const std::int32_t branch_tokens[] = {88, 99};
        instinct::models::qwen38::cuda::DeviceBatchState branch_scratch;
        std::vector<float> branch_logits(2 * vocab);
        CHECK(device_model->decode_batch(branch_tokens, 2, branches,
                                         &branch_scratch, branch_logits.data(),
                                         &error));
        check_gdn_sharing(device_model->config(), peer, sibling, false);
        std::vector<float> reference_logits(vocab);
        for (int row = 0; row < 2; ++row) {
            auto reference = device_model->new_state();
            CHECK(device_model->clone_state(clone_destination, &reference));
            CHECK(device_model->decode(branch_tokens[row], &reference,
                                       reference_logits.data(), &error));
            CHECK(std::equal(reference_logits.begin(), reference_logits.end(),
                             branch_logits.begin() + row * vocab));
        }
        // mtp_decode lazily allocates its staging buffers, so a cloned state
        // can enter speculative decoding without a prior forward.
        instinct::models::qwen38::cuda::DeviceSnapshot clone_scratch;
        std::vector<float> clone_spec_logits(vocab);
        std::int32_t clone_pair[2];
        bool clone_accepted = false;
        CHECK(device_model->speculative_step(
            clone_logits.data(), &clone_destination, &clone_scratch,
            clone_spec_logits.data(), clone_pair, &clone_accepted, &error));
        std::printf("real CUDA clone_state: speculative step ok\n");
    }

    // Batched decode: every row must reproduce the single-sequence logits
    // bitwise. The cases cover the group cores below split depth, a mixed group
    // crossing it, and the full 8-wide decode tile.
    const LayerSplit split = layer_split(device_model->config());
    const auto check_batch_decode =
        [&](const std::vector<std::vector<std::int32_t>>& prompts,
            const char* label) {
            using instinct::models::qwen38::cuda::DeviceBatchState;
            using instinct::models::qwen38::cuda::DeviceModelState;
            const int count = static_cast<int>(prompts.size());
            std::vector<DeviceModelState> batch_states;
            std::vector<DeviceModelState> ref_states;
            std::vector<DeviceModelState> argmax_states;
            batch_states.reserve(static_cast<std::size_t>(count));
            ref_states.reserve(static_cast<std::size_t>(count));
            argmax_states.reserve(static_cast<std::size_t>(count));
            for (int index = 0; index < count; ++index) {
                DeviceModelState state = device_model->new_state();
                CHECK(device_model->forward(
                    prompts[static_cast<std::size_t>(index)].data(),
                    static_cast<int>(prompts[static_cast<std::size_t>(index)].size()),
                    &state, nullptr, &error));
                batch_states.push_back(std::move(state));
                ref_states.push_back(device_model->new_state());
                CHECK(device_model->clone_state(
                    batch_states[static_cast<std::size_t>(index)],
                    &ref_states[static_cast<std::size_t>(index)]));
                argmax_states.push_back(device_model->new_state());
                CHECK(device_model->clone_state(
                    batch_states[static_cast<std::size_t>(index)],
                    &argmax_states[static_cast<std::size_t>(index)]));
            }
            std::vector<std::int32_t> batch_tokens(
                static_cast<std::size_t>(count));
            std::vector<std::vector<float>> ref_logits(
                static_cast<std::size_t>(count), std::vector<float>(vocab));
            for (int index = 0; index < count; ++index) {
                batch_tokens[static_cast<std::size_t>(index)] = 4000 + index;
                CHECK(device_model->decode(
                    batch_tokens[static_cast<std::size_t>(index)],
                    &ref_states[static_cast<std::size_t>(index)],
                    ref_logits[static_cast<std::size_t>(index)].data(), &error));
            }
            std::vector<DeviceModelState*> state_ptrs(
                static_cast<std::size_t>(count));
            for (int index = 0; index < count; ++index) {
                state_ptrs[static_cast<std::size_t>(index)] =
                    &batch_states[static_cast<std::size_t>(index)];
            }
            DeviceBatchState batch_scratch;
            std::vector<float> batch_logits(static_cast<std::size_t>(count) * vocab);
            CHECK(device_model->decode_batch(
                batch_tokens.data(), count, state_ptrs.data(), &batch_scratch,
                batch_logits.data(), &error));
            // The batch entry runs both group cores once per layer whatever the
            // width (batch 1 included), which is the other side of the B=1
            // invariant: the serial path must skip these calls entirely.
            CHECK(batch_scratch.gdn_group_calls == split.gdn);
            CHECK(batch_scratch.attention_group_calls == split.attention);
            for (int index = 0; index < count; ++index) {
                const auto begin = batch_logits.begin() + index * vocab;
                const std::vector<float> actual(begin, begin + vocab);
                const auto diff =
                    logits_diff(actual, ref_logits[static_cast<std::size_t>(index)]);
                std::printf("real CUDA batch decode (%s): row%d max_abs=%.6g "
                            "max_rel=%.6g\n",
                            label, index, diff.first, diff.second);
                // Every group core is bitwise with the serial path, so greedy
                // tokens cannot diverge between batch and single serving.
                CHECK(actual == ref_logits[static_cast<std::size_t>(index)]);
                CHECK(batch_states[static_cast<std::size_t>(index)].length ==
                      ref_states[static_cast<std::size_t>(index)].length);
            }

            // The device greedy tail must pick the same id the host sampler
            // would: the first maximum of the bitwise-equal logits. The states
            // were cloned before the batch decode advanced them.
            std::vector<DeviceModelState*> argmax_ptrs(
                static_cast<std::size_t>(count));
            for (int index = 0; index < count; ++index) {
                argmax_ptrs[static_cast<std::size_t>(index)] =
                    &argmax_states[static_cast<std::size_t>(index)];
            }
            std::vector<std::int32_t> argmax_ids(static_cast<std::size_t>(count));
            CHECK(device_model->decode_batch_argmax(
                batch_tokens.data(), count, argmax_ptrs.data(), &batch_scratch,
                argmax_ids.data(), &error));
            CHECK(batch_scratch.gdn_group_calls == split.gdn);
            CHECK(batch_scratch.attention_group_calls == split.attention);
            for (int index = 0; index < count; ++index) {
                const int first = instinct::test::argmax(
                    ref_logits[static_cast<std::size_t>(index)]);
                std::printf("real CUDA batch argmax (%s): row%d id=%d\n", label,
                            index, argmax_ids[static_cast<std::size_t>(index)]);
                CHECK(argmax_ids[static_cast<std::size_t>(index)] == first);
            }
        };
    const auto make_prompt = [](int length, int seed, int step) {
        std::vector<std::int32_t> prompt;
        prompt.reserve(static_cast<std::size_t>(length));
        for (int i = 0; i < length; ++i) {
            prompt.push_back(seed + (i * step) % 20000);
        }
        return prompt;
    };
    const std::vector<std::int32_t> short_prompt = make_prompt(8, 2000, 1);
    check_batch_decode({short_prompt}, "single sequence");
    check_batch_decode({short_prompt, make_prompt(5, 3000, 1)}, "below split");
    const std::vector<std::int32_t> long_prompt = make_prompt(70, 1000, 37);
    check_batch_decode({long_prompt, make_prompt(5, 3000, 1)}, "split depth");
    check_batch_decode({long_prompt, make_prompt(255, 2000, 53)},
                       "4 vs 8 splits");
    // 2050 prompt tokens put the decode at total 2051, the 32-split rung.
    check_batch_decode({make_prompt(2050, 6000, 7), make_prompt(5, 3000, 1)},
                       "32 splits depth");
    std::vector<std::vector<std::int32_t>> wide_prompts;
    wide_prompts.push_back(long_prompt);
    for (int index = 0; index < 7; ++index) {
        wide_prompts.push_back(make_prompt(8, 3000 + index, 1));
    }
    check_batch_decode(wide_prompts, "8-wide mixed depth");
    std::vector<std::vector<std::int32_t>> mid_prompts;
    for (int index = 0; index < 5; ++index) {
        mid_prompts.push_back(make_prompt(5 + index, 4000 + index * 97, 53));
    }
    check_batch_decode(mid_prompts, "5-wide tail tile");

    // Session<DeviceModel> integration: greedy sampling must match the CPU argmax.
    const instinct::frontend::GenerateRequest request{
        tokens.data(), seq, 1, -1, {0.0f, 0, 1.0f, 0}};
    const auto generated = instinct::frontend::generate(*device_model, request, &error);
    if (!generated) throw std::runtime_error("device generate: " + error);
    CHECK(generated->tokens.size() == 1);
    CHECK(generated->tokens[0] == expected_token);

    // The composed deployed path: the scheduler's interleaved sessions over the
    // group cores at c=2/4/8.
    check_interleaved_streams(*device_model);
    // The B=1 side: which entry a single sequence takes, pinned by the
    // group-call counters.
    check_single_sequence_paths(*device_model);
    check_paged_wrapper(std::move(*device_model), tokens, cpu_prefill_logits,
                        cpu_logits);
}
}  // namespace

int main() {
    if (std::getenv("INSTINCT_TEST_MODEL") == nullptr) {
        std::printf("real CUDA model skipped (set INSTINCT_TEST_MODEL)\n");
        return 77;
    }
    return instinct::test::run_cuda_test("CUDA real model", check_real_model);
}
