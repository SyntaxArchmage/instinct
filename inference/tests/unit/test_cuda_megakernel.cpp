#include "cuda_fixture.h"

#include "kernel/cuda/megakernel.h"
#include "kernel/cuda/batch_limits.h"
#include "kernel/quant.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/cuda/model.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>

namespace {
namespace kc = instinct::kernel::cuda;
namespace model = instinct::models::qwen38::cuda;
using instinct::test::DeviceBuffer;

void require(bool ok, const std::string& error) {
    if (!ok) throw std::runtime_error(error);
}
void primitive_test() {
    // Non-square matrix, a partial batch tile and a tail output warp. The CPU
    // oracle never calls the candidate executor or the conventional CUDA path.
    constexpr int batch = 3, in = 64, out = 37;
    auto x = instinct::test::pattern(batch * in);
    auto w = instinct::test::pattern(out * in, 11, 5);
    DeviceBuffer dx, dw, normed, dy, program;
    CHECK(dx.allocate(x.size() * sizeof(float)) && dx.upload(x.data(), dx.size()));
    CHECK(dw.allocate(w.size() * sizeof(float)) && dw.upload(w.data(), dw.size()));
    CHECK(normed.allocate(dx.size()) && dy.allocate(batch * out * sizeof(float)));
    kc::MegaInstruction ops[2]{};
    ops[0].op = kc::MegaOp::Norm; ops[0].tasks = batch;
    ops[0].norm = {static_cast<float*>(dx.data()), nullptr, nullptr,
                  static_cast<float*>(normed.data()), batch, in, in, in, 1e-6f, kc::MegaNorm::Rms, 0, 0, 0};
    ops[1].op = kc::MegaOp::Linear; ops[1].tasks = kc::mega_linear_tasks(batch, out);
    ops[1].linear = {dw.data(), static_cast<float*>(normed.data()), static_cast<float*>(dy.data()),
                    instinct::kernel::kTypeF32, batch, in, out, {}};
    CHECK(program.allocate(sizeof(ops)) && program.upload(ops, sizeof(ops)));
    std::vector<float> expected(batch * out), separate(expected.size()), reused(expected.size());
    for (int b = 0; b < batch; ++b) {
        double norm = 0;
        for (int k = 0; k < in; ++k) norm += x[b * in + k] * x[b * in + k];
        norm = 1.0 / std::sqrt(norm / in + 1e-6);
        for (int row = 0; row < out; ++row)
            for (int k = 0; k < in; ++k)
                expected[b * out + row] += static_cast<float>(w[row * in + k] * x[b * in + k] * norm);
    }
    kc::MegaLaunchInfo a, b;
    const auto* instructions = static_cast<const kc::MegaInstruction*>(program.data());
    CHECK(kc::launch_megakernel(instructions, 2, kc::MegaArena::Separate, &a) == kc::Status::Ok);
    CHECK(dy.download(separate.data(), dy.size()));
    CHECK(kc::launch_megakernel(instructions, 2, kc::MegaArena::Reuse, &b) == kc::Status::Ok);
    CHECK(dy.download(reused.data(), dy.size()));
    instinct::test::expect_close(separate, expected, "persistent norm/linear CPU oracle", 2e-5, 2e-5);
    CHECK(separate == reused);
    CHECK(a.launches == 1 && b.launches == 1 && b.shared_bytes < a.shared_bytes);
    std::printf("primitive oracle passed; separate=%zu reuse=%zu bytes, registers=%d\n",
                a.shared_bytes, b.shared_bytes, a.registers);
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
Comparison compare_rows(const std::vector<float>& actual, const std::vector<float>& reference,
                        int batch, int vocab) {
    Comparison result;
    for (int row = 0; row < batch; ++row) {
        const float* expected = reference.data() + (row % 3) * vocab;
        const float* output = actual.data() + static_cast<std::size_t>(row) * vocab;
        result.matches += argmax(output, vocab) == argmax(expected, vocab);
        for (int v = 0; v < vocab; ++v) {
            CHECK(std::isfinite(output[v]));
            const double diff = std::fabs(static_cast<double>(output[v]) - expected[v]);
            result.max_abs = std::max(result.max_abs, diff);
            if (diff > 0.3 + 0.2 * std::fabs(expected[v]))
                throw std::runtime_error("model logits mismatch: row=" + std::to_string(row) +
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
    std::vector<model::DeviceModelState> seeds;
    std::vector<float> ignored(vocab);
    for (int i = 0; i < 3; ++i) {
        seeds.push_back(m.new_state());
        std::vector<std::int32_t> prompt(9 + i);
        std::iota(prompt.begin(), prompt.end(), 1000);
        require(m.forward(prompt.data(), prompt.size(), &seeds.back(), ignored.data(), &error), error);
    }
    int max_batch = 16, steps = 3;
    if (const char* value = std::getenv("INSTINCT_MEGAKERNEL_MAX_BATCH")) max_batch = std::atoi(value);
    if (const char* value = std::getenv("INSTINCT_MEGAKERNEL_STEPS")) steps = std::atoi(value);
    CHECK(max_batch >= 1 && max_batch <= 64 && steps >= 1 && steps <= 32);

    // Conventional B3 is the same-history reference for large candidate batches.
    // Ragged seeds exercise different KV offsets and conv-ring positions.
    auto reference_states = clones(m, seeds, 3);
    auto reference_ptrs = pointers(reference_states);
    model::DeviceBatchState ref_scratch;
    std::vector<std::vector<float>> reference(steps, std::vector<float>(3 * vocab));
    for (int step = 0; step < steps; ++step) {
        std::int32_t tokens[3] = {1004 + step, 1005 + step, 1006 + step};
        require(m.decode_batch(tokens, 3, reference_ptrs.data(), &ref_scratch, reference[step].data(), &error), error);
    }
    std::puts("mode,batch,step,wall_ms,instructions,launches,blocks,registers,shared_bytes,resident_ctas,max_abs,top1_matches");
    for (int batch : {1, 2, 4, 8, 16, 32, 64}) {
        if (batch > max_batch) break;
        auto separate_states = clones(m, seeds, batch);
        auto reuse_states = clones(m, seeds, batch);
        auto conventional_states = batch <= 16 ? clones(m, seeds, batch) : std::vector<model::DeviceModelState>{};
        auto sp = pointers(separate_states), rp = pointers(reuse_states);
        auto cp = pointers(conventional_states);
        model::DeviceBatchState separate_scratch, reuse_scratch, conventional_scratch;
        std::vector<float> separate(static_cast<std::size_t>(batch) * vocab), reuse(separate.size());
        std::vector<std::int32_t> tokens(batch);
        for (int step = 0; step < steps; ++step) {
            for (int i = 0; i < batch; ++i) tokens[i] = 1004 + i % 3 + step;
            if (batch <= 16) {
                m.set_decode_dispatch(model::DecodeDispatch::Conventional);
                const auto start = std::chrono::steady_clock::now();
                require(m.decode_batch(tokens.data(), batch, cp.data(), &conventional_scratch, separate.data(), &error), error);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                const auto compared = compare_rows(separate, reference[step], batch, vocab);
                std::printf("conventional,%d,%d,%.6f,-1,-1,-1,-1,0,-1,%.8g,%d\n",
                            batch, step, ms, compared.max_abs, compared.matches);
            }
            // Alternate order; both modes advance independently from identical state.
            for (int turn = 0; turn < 2; ++turn) {
                const bool recycled = (turn + step) % 2 != 0;
                m.set_decode_dispatch(recycled ? model::DecodeDispatch::MegakernelReuse : model::DecodeDispatch::Megakernel);
                auto& scratch = recycled ? reuse_scratch : separate_scratch;
                auto& states = recycled ? rp : sp;
                auto& output = recycled ? reuse : separate;
                const auto start = std::chrono::steady_clock::now();
                require(m.decode_batch(tokens.data(), batch, states.data(), &scratch, output.data(), &error), error);
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                const auto compared = compare_rows(output, reference[step], batch, vocab);
                const auto& info = scratch.mega_launch;
                CHECK(info.launches == 1 && info.instructions > 64);
                CHECK(scratch.gdn_group_calls == 48 && scratch.attention_group_calls == 16);
                std::printf("%s,%d,%d,%.6f,%d,%d,%d,%d,%zu,%d,%.8g,%d\n",
                    recycled ? "reuse" : "separate", batch, step, ms, info.instructions, info.launches,
                    info.blocks, info.registers, info.shared_bytes, info.resident_blocks_per_sm,
                    compared.max_abs, compared.matches);
                std::fflush(stdout);
            }
            CHECK(separate == reuse);
            for (int row = 0; row < batch; ++row)
                CHECK(sp[row]->length == seeds[row % 3].length + step + 1);
        }
        // The argmax tail also belongs to the same persistent launch.
        m.set_decode_dispatch(model::DecodeDispatch::MegakernelReuse);
        std::vector<std::int32_t> ids(batch);
        std::vector<float> expected_ids(separate.size());
        require(m.decode_batch(tokens.data(), batch, sp.data(), &separate_scratch, expected_ids.data(), &error), error);
        require(m.decode_batch_argmax(tokens.data(), batch, rp.data(), &reuse_scratch, ids.data(), &error), error);
        for (int row = 0; row < batch; ++row)
            CHECK(ids[row] == argmax(expected_ids.data() + static_cast<std::size_t>(row) * vocab, vocab));
        CHECK(reuse_scratch.mega_launch.launches == 1);
    }
}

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
    auto option = [](const char* name, int fallback) {
        const char* value = std::getenv(name);
        return value ? std::stoi(value) : fallback;
    };
    const int batch = option("INSTINCT_MEGAKERNEL_PERF_BATCH", 1);
    const int context = option("INSTINCT_MEGAKERNEL_PERF_CONTEXT", 128);
    const int warmup = option("INSTINCT_MEGAKERNEL_PERF_WARMUP", 10);
    const int steps = option("INSTINCT_MEGAKERNEL_PERF_STEPS", 50);
    const int repeats = option("INSTINCT_MEGAKERNEL_PERF_REPEATS", 3);
    CHECK(batch >= 1 && batch <= 64 && context >= 1);
    CHECK(warmup >= 1 && steps >= 1 && repeats >= 1);
    CHECK(static_cast<std::int64_t>(context) + warmup + steps + 2 < m.config().context_length);
    m.set_decode_dispatch(model::DecodeDispatch::Conventional);
    std::vector<model::DeviceModelState> seeds;
    std::vector<float> ignored(vocab);
    for (int row = 0; row < 3; ++row) {
        seeds.push_back(m.new_state());
        std::vector<std::int32_t> prompt(context + row);
        for (int i = 0; i < context + row; ++i) prompt[i] = 1000 + i % 128;
        require(m.forward(prompt.data(), prompt.size(), &seeds.back(), ignored.data(), &error), error);
    }
    std::vector<std::vector<float>> reference(warmup + steps, std::vector<float>(3 * vocab));
    {
        auto oracle_states = clones(m, seeds, 3);
        auto oracle_ptrs = pointers(oracle_states);
        model::DeviceBatchState oracle_scratch;
        for (int step = 0; step < warmup + steps; ++step) {
            std::int32_t tokens[3] = {1004 + step, 1005 + step, 1006 + step};
            require(m.decode_batch(tokens, 3, oracle_ptrs.data(), &oracle_scratch,
                                   reference[step].data(), &error), error);
        }
    }
    const model::DecodeDispatch modes[] = {model::DecodeDispatch::Conventional,
        model::DecodeDispatch::Megakernel, model::DecodeDispatch::MegakernelReuse};
    const char* names[] = {"conventional", "megakernel", "megakernel-reuse"};
    // Large candidate batches use the same-history B3 oracle above, without
    // calling the conventional batch path beyond its supported limit.
    std::printf("perf_support,conventional,%d\n", kc::kBatchKernelMax);
    if (batch > kc::kBatchKernelMax)
        std::printf("perf_unsupported,conventional,%d,%d,%d\n", batch, context, kc::kBatchKernelMax);
    std::puts("perf,mode,batch,context,repeat,step,wall_ms,max_abs,top1_matches");
    for (int rep = 0; rep < repeats; ++rep) {
        std::vector<std::vector<float>> separate;
        for (int turn = 0; turn < 3; ++turn) {
            // Reverse the outer order on alternate repetitions. Every mode
            // starts at identical recurrent/KV state; reset is outside timing.
            const int idx = rep % 2 == 0 ? turn : 2 - turn;
            if (idx == 0 && batch > kc::kBatchKernelMax) continue;
            auto states = clones(m, seeds, batch);
            auto ptrs = pointers(states);
            model::DeviceBatchState scratch;
            std::vector<float> output(static_cast<std::size_t>(batch) * vocab);
            std::vector<std::int32_t> tokens(batch);
            m.set_decode_dispatch(modes[idx]);
            for (int step = 0; step < warmup + steps; ++step) {
                for (int row = 0; row < batch; ++row) tokens[row] = 1004 + row % 3 + step;
                const auto start = std::chrono::steady_clock::now();
                require(m.decode_batch(tokens.data(), batch, ptrs.data(), &scratch,
                                       output.data(), &error), error);
                const double ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                const auto compared = compare_rows(output, reference[step], batch, vocab);
                CHECK(compared.matches == batch);
                for (int row = 0; row < batch; ++row)
                    CHECK(states[row].length == seeds[row % 3].length + step + 1);
                if (idx != 0) {
                    if (separate.size() <= static_cast<std::size_t>(step)) separate.push_back(output);
                    else CHECK(output == separate[step]);
                    CHECK(scratch.mega_launch.launches == 1);
                }
                if (step >= warmup) {
                    std::printf("perf,%s,%d,%d,%d,%d,%.6f,%.8g,%d\n", names[idx],
                                batch, context, rep, step - warmup, ms, compared.max_abs, compared.matches);
                    std::fflush(stdout);
                }
            }
        }
    }
}

void test() {
    primitive_test();
    if (const char* path = std::getenv("INSTINCT_TEST_MODEL")) {
        if (std::getenv("INSTINCT_MEGAKERNEL_PERF")) performance_test(path);
        else real_model_test(path);
    }
    else std::puts("real-weight megakernel checks skipped (set INSTINCT_TEST_MODEL)");
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA megakernel", test); }
