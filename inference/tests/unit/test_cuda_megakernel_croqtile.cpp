// Whole-model correctness of the CroqTile megakernel against the conventional
// decode path: same ragged histories, full-vocabulary logits within the fixed
// tolerance (atol 0.3, rtol 0.2) and identical top-1, for several batch sizes.
// Needs INSTINCT_TEST_MODEL; set INSTINCT_MEGAKERNEL_STEPS / _MAX_BATCH like the
// native megakernel test.
#include "cuda_fixture.h"

#include "kernel/cuda/batch_limits.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/cuda/model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <string>

namespace {
namespace kc = instinct::kernel::cuda;
namespace model = instinct::models::qwen38::cuda;

void require(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}
int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value ? std::atoi(value) : fallback;
}
// The fixed logit tolerance of the megakernel tests: |d| <= 0.3 + 0.2|ref|.
double tolerance(double ref) { return 0.3 + 0.2 * std::fabs(ref); }
// Teacher-forced token of batch row `row` at decode step `step` (three distinct ragged histories).
std::int32_t step_token(int row, int step) { return 1004 + row % 3 + step; }
// Three seed sequences prefilled by the conventional path: `context` (+row) tokens of a repeating
// 128-token pattern, or a short iota prompt when context is 0.
std::vector<model::DeviceModelState> make_seeds(const model::DeviceModel& m, int context) {
    std::vector<model::DeviceModelState> seeds;
    std::vector<float> ignored(m.config().vocab_size);
    std::string error;
    for (int row = 0; row < 3; ++row) {
        seeds.push_back(m.new_state());
        std::vector<std::int32_t> prompt(context > 0 ? context + row : 9 + row);
        for (int i = 0; i < static_cast<int>(prompt.size()); ++i)
            prompt[i] = 1000 + (context > 0 ? i % 128 : i);
        require(m.forward(prompt.data(), prompt.size(), &seeds.back(), ignored.data(), &error), error);
    }
    return seeds;
}
std::vector<model::DeviceModelState> clones(const model::DeviceModel& m,
                                          const std::vector<model::DeviceModelState>& seeds,
                                          int batch) {
    std::vector<model::DeviceModelState> out;
    out.reserve(batch);
    for (int i = 0; i < batch; ++i) {
        out.push_back(m.new_state());
        CHECK(m.clone_state(seeds[i % seeds.size()], &out.back()));
    }
    return out;
}
std::vector<model::DeviceModelState*> pointers(std::vector<model::DeviceModelState>& states) {
    std::vector<model::DeviceModelState*> result;
    for (auto& state : states) result.push_back(&state);
    return result;
}
int argmax(const float* row, int size) {
    return static_cast<int>(std::max_element(row, row + size) - row);
}
struct Comparison { double max_abs = 0; int matches = 0; };
// strict: any logit outside the fixed tolerance throws. Otherwise the worst |d| / tolerance ratio is
// reported (>1 is a violation): the int8 activation quantization chain gives any two implementations a
// logit noise floor of ~0.01-0.02 rms, so the fixed tolerance has almost no headroom over many steps.
Comparison compare_rows(const std::vector<float>& actual, const std::vector<float>& reference,
                        int batch, int vocab, bool strict = true, double* worst_ratio = nullptr) {
    Comparison result;
    for (int row = 0; row < batch; ++row) {
        const float* expected = reference.data() + (row % 3) * vocab;
        const float* output = actual.data() + static_cast<std::size_t>(row) * vocab;
        result.matches += argmax(output, vocab) == argmax(expected, vocab);
        for (int v = 0; v < vocab; ++v) {
            CHECK(std::isfinite(output[v]));
            const double diff = std::fabs(static_cast<double>(output[v]) - expected[v]);
            result.max_abs = std::max(result.max_abs, diff);
            if (worst_ratio) *worst_ratio = std::max(*worst_ratio, diff / tolerance(expected[v]));
            if (strict && diff > tolerance(expected[v]))
                throw std::runtime_error("croqtile logits mismatch: row=" + std::to_string(row) +
                    " index=" + std::to_string(v) + " actual=" + std::to_string(output[v]) +
                    " reference=" + std::to_string(expected[v]));
        }
    }
    return result;
}

void real_model_test(const char* path) {
    instinct::loader::GgufError load_error;
    auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path), &load_error);
    require(gguf.has_value(), load_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};
    std::string error;
    auto loaded = model::DeviceModel::load(*gguf, file, &error);
    require(loaded.has_value(), error);
    auto& m = *loaded;
    m.set_decode_dispatch(model::DecodeDispatch::Conventional);
    const int vocab = m.config().vocab_size;
    // INSTINCT_MEGAKERNEL_CONTEXT=N prefills N (+row) tokens per seed like the native performance
    // test, so decode runs over a long KV cache and many attention tiles; default is a short history.
    auto seeds = make_seeds(m, env_int("INSTINCT_MEGAKERNEL_CONTEXT", 0));
    const int max_batch = env_int("INSTINCT_MEGAKERNEL_MAX_BATCH", 4);
    const int steps = env_int("INSTINCT_MEGAKERNEL_STEPS", 3);
    CHECK(max_batch >= 1 && max_batch <= 64 && steps >= 1 && steps <= 32);

    // Conventional B3 is the same-history reference for every candidate batch.
    auto reference_states = clones(m, seeds, 3);
    auto reference_ptrs = pointers(reference_states);
    model::DeviceBatchState ref_scratch;
    std::vector<std::vector<float>> reference(steps, std::vector<float>(3 * vocab));
    for (int step = 0; step < steps; ++step) {
        std::int32_t tokens[3] = {step_token(0, step), step_token(1, step), step_token(2, step)};
        require(m.decode_batch(tokens, 3, reference_ptrs.data(), &ref_scratch, reference[step].data(), &error), error);
    }
    std::puts("mode,batch,step,wall_ms,instructions,launches,blocks,max_abs,top1_matches");
    for (int batch : {1, 2, 3, 4, 8, 16, 32, 64}) {
        if (batch > max_batch) break;
        std::vector<float> output(static_cast<std::size_t>(batch) * vocab);
        std::vector<std::int32_t> tokens(batch);
        {  // The stepping states are released before the argmax check clones two more sets.
        auto states = clones(m, seeds, batch);
        auto ptrs = pointers(states);
        model::DeviceBatchState scratch;
        for (int step = 0; step < steps; ++step) {
            for (int i = 0; i < batch; ++i) tokens[i] = step_token(i, step);
            m.set_decode_dispatch(model::DecodeDispatch::MegakernelCroqtile);
            const auto start = std::chrono::steady_clock::now();
            require(m.decode_batch(tokens.data(), batch, ptrs.data(), &scratch, output.data(), &error), error);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            const auto compared = compare_rows(output, reference[step], batch, vocab);
            const auto& info = scratch.mega_launch;
            CHECK(info.launches == 1 && info.instructions > 64);
            CHECK(scratch.gdn_group_calls == 48 && scratch.attention_group_calls == 16);
            std::printf("croqtile,%d,%d,%.3f,%d,%d,%d,%.8g,%d\n", batch, step, ms, info.instructions,
                        info.launches, info.blocks, compared.max_abs, compared.matches);
            std::fflush(stdout);
            CHECK(compared.matches == batch);
            for (int row = 0; row < batch; ++row)
                CHECK(ptrs[row]->length == seeds[row % 3].length + step + 1);
        }
        }
        // The argmax tail belongs to the same launch: ids must equal the logit argmax.
        auto logit_states = clones(m, seeds, batch), id_states = clones(m, seeds, batch);
        auto lp = pointers(logit_states), ip = pointers(id_states);
        model::DeviceBatchState logit_scratch, id_scratch;
        for (int i = 0; i < batch; ++i) tokens[i] = step_token(i, 0);
        std::vector<std::int32_t> ids(batch);
        require(m.decode_batch(tokens.data(), batch, lp.data(), &logit_scratch, output.data(), &error), error);
        require(m.decode_batch_argmax(tokens.data(), batch, ip.data(), &id_scratch, ids.data(), &error), error);
        for (int row = 0; row < batch; ++row)
            CHECK(ids[row] == argmax(output.data() + static_cast<std::size_t>(row) * vocab, vocab));
        CHECK(id_scratch.mega_launch.launches == 1);
    }
    std::puts("croqtile megakernel matches the conventional path");
}

// INSTINCT_MEGAKERNEL_PERF_MODES=a,b limits the timed modes of the performance test (default: all).
bool mode_enabled(const char* name) {
    const char* list = std::getenv("INSTINCT_MEGAKERNEL_PERF_MODES");
    return !list || (std::string(",") + list + ",").find(std::string(",") + name + ",") != std::string::npos;
}

// Same protocol as the native performance test (test_cuda_megakernel.cpp): ragged context+row
// histories, teacher-forced tokens, warmup + measured steps, repeats with the mode order reversed on
// alternate repetitions, every mode from identical state, wall = decode_batch API time (host plan,
// uploads, sync and logits download included; state reset outside the timer). One process measures
// conventional, the native megakernel (separate and reuse arenas) and the CroqTile megakernel, and
// every timed step is also checked against the conventional B3 oracle.
void performance_test(const char* path) {
    instinct::loader::GgufError load_error;
    auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path), &load_error);
    require(gguf.has_value(), load_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};
    std::string error;
    auto loaded = model::DeviceModel::load(*gguf, file, &error);
    require(loaded.has_value(), error);
    auto& m = *loaded;
    const int vocab = m.config().vocab_size;
    const int batch = env_int("INSTINCT_MEGAKERNEL_PERF_BATCH", 1);
    const int context = env_int("INSTINCT_MEGAKERNEL_PERF_CONTEXT", 128);
    const int warmup = env_int("INSTINCT_MEGAKERNEL_PERF_WARMUP", 10);
    const int steps = env_int("INSTINCT_MEGAKERNEL_PERF_STEPS", 50);
    const int repeats = env_int("INSTINCT_MEGAKERNEL_PERF_REPEATS", 3);
    m.set_decode_dispatch(model::DecodeDispatch::Conventional);
    auto seeds = make_seeds(m, context);
    std::vector<std::vector<float>> reference(warmup + steps, std::vector<float>(3 * vocab));
    {
        auto oracle_states = clones(m, seeds, 3);
        auto oracle_ptrs = pointers(oracle_states);
        model::DeviceBatchState oracle_scratch;
        for (int step = 0; step < warmup + steps; ++step) {
            std::int32_t tokens[3] = {step_token(0, step), step_token(1, step), step_token(2, step)};
            require(m.decode_batch(tokens, 3, oracle_ptrs.data(), &oracle_scratch,
                                   reference[step].data(), &error), error);
        }
    }
    const model::DecodeDispatch modes[] = {model::DecodeDispatch::Conventional,
        model::DecodeDispatch::Megakernel, model::DecodeDispatch::MegakernelReuse,
        model::DecodeDispatch::MegakernelCroqtile};
    const char* names[] = {"conventional", "megakernel", "megakernel-reuse", "megakernel-croqtile"};
    constexpr int kModes = 4;
    if (batch > kc::kBatchKernelMax)
        std::printf("perf_unsupported,conventional,%d,%d,%d\n", batch, context, kc::kBatchKernelMax);
    std::puts("perf,mode,batch,context,repeat,step,wall_ms,max_abs,top1_matches,tol_ratio");
    for (int rep = 0; rep < repeats; ++rep) {
        for (int turn = 0; turn < kModes; ++turn) {
            const int idx = rep % 2 == 0 ? turn : kModes - 1 - turn;
            if (idx == 0 && batch > kc::kBatchKernelMax) continue;
            if (!mode_enabled(names[idx])) continue;
            auto states = clones(m, seeds, batch);
            auto ptrs = pointers(states);
            model::DeviceBatchState scratch;
            std::vector<float> output(static_cast<std::size_t>(batch) * vocab);
            std::vector<std::int32_t> tokens(batch);
            m.set_decode_dispatch(modes[idx]);
            for (int step = 0; step < warmup + steps; ++step) {
                for (int row = 0; row < batch; ++row) tokens[row] = step_token(row, step);
                const auto start = std::chrono::steady_clock::now();
                require(m.decode_batch(tokens.data(), batch, ptrs.data(), &scratch, output.data(), &error), error);
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                double ratio = 0;
                const auto compared = compare_rows(output, reference[step], batch, vocab, false, &ratio);
                CHECK(compared.matches == batch);
                for (int row = 0; row < batch; ++row)
                    CHECK(states[row].length == seeds[row % 3].length + step + 1);
                if (idx != 0) CHECK(scratch.mega_launch.launches == 1);
                if (step >= warmup) {
                    std::printf("perf,%s,%d,%d,%d,%d,%.6f,%.8g,%d,%.4f\n", names[idx], batch, context, rep,
                                step - warmup, ms, compared.max_abs, compared.matches, ratio);
                    std::fflush(stdout);
                }
            }
        }
    }
}

// Segment timing (INSTINCT_MEGAKERNEL_PROFILE=1, mode from INSTINCT_MEGAKERNEL_PERF_MODES, cell from
// INSTINCT_MEGAKERNEL_PERF_BATCH/_CONTEXT): the decode program is launched with only its first N
// instructions for every N, and the best wall time of each prefix over several sweeps is printed. The harness takes
// differences of consecutive prefixes and groups them by op, which splits one single-kernel step into
// per-op time (each op's grid barrier wait is part of its segment) without touching the kernel. The
// sequence lengths are reset before every launch so every prefix sees the same attention history.
void profile_test(const char* path) {
    instinct::loader::GgufError load_error;
    auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path), &load_error);
    require(gguf.has_value(), load_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};
    std::string error;
    auto loaded = model::DeviceModel::load(*gguf, file, &error);
    require(loaded.has_value(), error);
    auto& m = *loaded;
    const int batch = env_int("INSTINCT_MEGAKERNEL_PERF_BATCH", 1);
    const int context = env_int("INSTINCT_MEGAKERNEL_PERF_CONTEXT", 128);
    // Sweeps over every prefix; the harness sets the level. The minimum per prefix is kept.
    const int reps = env_int("INSTINCT_MEGAKERNEL_PROFILE_REPS", 4);
    m.set_decode_dispatch(model::DecodeDispatch::Conventional);
    auto seeds = make_seeds(m, context);
    auto states = clones(m, seeds, batch);
    auto ptrs = pointers(states);
    std::vector<int> start(batch);
    for (int row = 0; row < batch; ++row) start[row] = states[row].length;
    m.set_decode_dispatch(mode_enabled("megakernel-croqtile") ? model::DecodeDispatch::MegakernelCroqtile
                                                              : model::DecodeDispatch::Megakernel);
    model::DeviceBatchState scratch;
    scratch.mega_record_ops = true;  // op codes are recorded only for this profile
    std::vector<float> output(static_cast<std::size_t>(batch) * m.config().vocab_size);
    std::vector<std::int32_t> tokens(batch);
    auto launch = [&](int limit) {
        for (int row = 0; row < batch; ++row) { ptrs[row]->length = start[row]; tokens[row] = step_token(row, 0); }
        scratch.mega_instruction_limit = limit;
        const auto begin = std::chrono::steady_clock::now();
        require(m.decode_batch(tokens.data(), batch, ptrs.data(), &scratch, output.data(), &error), error);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    };
    launch(0);  // warm up and learn the program
    const std::vector<int> ops = scratch.mega_op_codes;
    const int total = static_cast<int>(ops.size());
    for (int i = 0; i < 5; ++i) launch(0);
    // The program line lets the harness attribute a window of instructions to its ops.
    std::printf("program,%d,%d", batch, context);
    for (int op : ops) std::printf(",%d", op);
    std::puts("");
    std::puts("profile,batch,context,prefix,op,ms");
    // Interference on a shared GPU arrives in bursts that outlast a few back-to-back launches, so each
    // prefix is timed once per sweep over all prefixes and the minimum over the sweeps is kept (a burst
    // only ever makes a launch slower).
    std::vector<int> prefixes;
    for (int n = 1; n < total; ++n) prefixes.push_back(n);
    prefixes.push_back(total);
    std::vector<double> best(prefixes.size(), 1e30);
    for (int sweep = 0; sweep < reps; ++sweep)
        for (std::size_t i = 0; i < prefixes.size(); ++i) best[i] = std::min(best[i], launch(prefixes[i]));
    for (std::size_t i = 0; i < prefixes.size(); ++i)
        std::printf("profile,%d,%d,%d,%d,%.6f\n", batch, context, prefixes[i], ops[prefixes[i] - 1], best[i]);
}

// Numerical diagnostic (INSTINCT_MEGAKERNEL_DIAG=<steps>): conventional, the native megakernel and the
// CroqTile megakernel decode the same teacher-forced tokens from identical states, and every step prints
// how far each pair is apart over the whole logit rows: max |d|, rms, and the worst ratio of |d| to the
// fixed tolerance (0.3 + 0.2|ref|, ref = conventional or native). A ratio above 1 is a tolerance failure.
struct PairStats { double max_abs = 0, sum_sq = 0, worst_ratio = 0; std::size_t n = 0; };
void accumulate(PairStats& s, const std::vector<float>& a, const std::vector<float>& ref) {
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - ref[i]);
        s.max_abs = std::max(s.max_abs, d);
        s.sum_sq += d * d;
        s.worst_ratio = std::max(s.worst_ratio, d / tolerance(ref[i]));
        ++s.n;
    }
}
void diagnostic_test(const char* path, int steps) {
    instinct::loader::GgufError load_error;
    auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path), &load_error);
    require(gguf.has_value(), load_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};
    std::string error;
    auto loaded = model::DeviceModel::load(*gguf, file, &error);
    require(loaded.has_value(), error);
    auto& m = *loaded;
    const int vocab = m.config().vocab_size;
    m.set_decode_dispatch(model::DecodeDispatch::Conventional);
    auto seeds = make_seeds(m, env_int("INSTINCT_MEGAKERNEL_CONTEXT", 128));
    const model::DecodeDispatch modes[3] = {model::DecodeDispatch::Conventional,
        model::DecodeDispatch::Megakernel, model::DecodeDispatch::MegakernelCroqtile};
    std::vector<model::DeviceModelState> states[3];
    std::vector<model::DeviceModelState*> ptrs[3];
    model::DeviceBatchState scratch[3];
    for (int k = 0; k < 3; ++k) { states[k] = clones(m, seeds, 3); ptrs[k] = pointers(states[k]); }
    std::vector<float> out[3] = {std::vector<float>(3 * vocab), std::vector<float>(3 * vocab), std::vector<float>(3 * vocab)};
    PairStats total_native, total_croq, total_cn;
    std::puts("diag,step,native_vs_conv_max,native_vs_conv_rms,native_vs_conv_ratio,croq_vs_conv_max,croq_vs_conv_rms,croq_vs_conv_ratio,croq_vs_native_max,croq_vs_native_rms,croq_vs_native_ratio");
    for (int step = 0; step < steps; ++step) {
        std::int32_t tokens[3] = {step_token(0, step), step_token(1, step), step_token(2, step)};
        for (int k = 0; k < 3; ++k) {
            m.set_decode_dispatch(modes[k]);
            require(m.decode_batch(tokens, 3, ptrs[k].data(), &scratch[k], out[k].data(), &error), error);
        }
        if (const char* dump = std::getenv("INSTINCT_MEGAKERNEL_DUMP")) {
            std::FILE* f = std::fopen(dump, step == 0 ? "wb" : "ab");
            if (f) { std::fwrite(out[2].data(), sizeof(float), out[2].size(), f); std::fclose(f); }
        }
        PairStats nc, cc, cn;
        accumulate(nc, out[1], out[0]); accumulate(cc, out[2], out[0]); accumulate(cn, out[2], out[1]);
        std::printf("diag,%d,%.4f,%.5f,%.3f,%.4f,%.5f,%.3f,%.4f,%.5f,%.3f\n", step, nc.max_abs,
                    std::sqrt(nc.sum_sq / nc.n), nc.worst_ratio, cc.max_abs, std::sqrt(cc.sum_sq / cc.n),
                    cc.worst_ratio, cn.max_abs, std::sqrt(cn.sum_sq / cn.n), cn.worst_ratio);
        std::fflush(stdout);
        total_native.worst_ratio = std::max(total_native.worst_ratio, nc.worst_ratio);
        total_croq.worst_ratio = std::max(total_croq.worst_ratio, cc.worst_ratio);
        total_cn.worst_ratio = std::max(total_cn.worst_ratio, cn.worst_ratio);
    }
    std::printf("diag_worst,native_vs_conv=%.3f,croq_vs_conv=%.3f,croq_vs_native=%.3f\n",
                total_native.worst_ratio, total_croq.worst_ratio, total_cn.worst_ratio);
}


void test() {
    if (const char* path = std::getenv("INSTINCT_TEST_MODEL")) {
        if (const char* diag = std::getenv("INSTINCT_MEGAKERNEL_DIAG")) diagnostic_test(path, std::atoi(diag));
        else if (std::getenv("INSTINCT_MEGAKERNEL_PROFILE")) profile_test(path);
        else if (std::getenv("INSTINCT_MEGAKERNEL_PERF")) performance_test(path);
        else real_model_test(path);
    }
    else std::puts("real-weight croqtile megakernel checks skipped (set INSTINCT_TEST_MODEL)");
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA croqtile megakernel", test); }
