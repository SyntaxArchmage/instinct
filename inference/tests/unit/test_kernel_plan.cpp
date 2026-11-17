#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/linear.h"
#include "kernel/plan.h"
#include "kernel/plan/plan_table.h"
#include "kernel/quant.h"

#include "cuda_fixture.h"
#include "gguf_fixture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {
using instinct::kernel::cuda::Epilogue;
using instinct::kernel::cuda::Status;
using instinct::kernel::kTypeQ4_0;
using instinct::kernel::plan::Arm;
using instinct::kernel::plan::Key;
using instinct::kernel::plan::Op;
using instinct::kernel::plan::Row;
using instinct::kernel::plan::kEpilogueNone;
using instinct::kernel::plan::kEpilogueResidual;
using instinct::kernel::plan::kEpilogueSiluMul;

#if defined(INSTINCT_WITH_CROQTILE)
constexpr Arm kRegisteredArm = Arm::CroqTileQ4Wgmma;
#else
constexpr Arm kRegisteredArm = Arm::Default;
#endif

// The same rows plan.cpp compiles; the lookup and timing checks below are
// derived from this list, so a new row gets coverage automatically.
constexpr Row kRows[] = {
#define PLAN_ROW(op, dtype, s0, s1, s2, flags, arm) \
    Row{{op, dtype, s0, s1, s2, flags}, arm},
#include "kernel/plan/plan_table.inc"
#undef PLAN_ROW
};

Key linear_key(std::int32_t dtype, int seq, int out_dim, int in_dim,
               int flags = 0) {
    return Key{Op::Linear, dtype, seq, out_dim, in_dim, flags};
}

void check_lookup() {
    using instinct::kernel::plan::lookup;
    for (const Row& row : kRows) {
        CHECK(row.key.op == Op::Linear);
        CHECK(lookup(row.key) == kRegisteredArm);
    }

    const Key miss_width = linear_key(kTypeQ4_0, 64, 17408, 5120);
    const Key miss_dtype = linear_key(instinct::kernel::kTypeQ4_1, 128, 17408, 5120);
    const Key miss_epilogue = linear_key(
        kTypeQ4_0, 128, 17408, 5120, static_cast<int>(Epilogue::Sigmoid));
    CHECK(lookup(miss_width) == Arm::Default);
    CHECK(lookup(miss_dtype) == Arm::Default);
    CHECK(lookup(miss_epilogue) == Arm::Default);
    CHECK(std::string(instinct::kernel::plan::arm_name(Arm::Default)) ==
          "cuda-default");

    // A forced arm wins over both a hit and a miss, including Default (the
    // benchmark needs the default arm even when a row exists); clearing
    // restores the table.
    const Key probe = kRows[0].key;
    instinct::kernel::plan::set_forced_arm(Arm::CroqTileQ4Wgmma);
    CHECK(lookup(probe) == Arm::CroqTileQ4Wgmma);
    CHECK(lookup(miss_width) == Arm::CroqTileQ4Wgmma);
    instinct::kernel::plan::set_forced_arm(Arm::Default);
    CHECK(lookup(probe) == Arm::Default);
    instinct::kernel::plan::clear_forced_arm();
    CHECK(lookup(probe) == kRegisteredArm);
}

void check_dispatch_counters() {
    using namespace instinct::kernel;
    constexpr int kOut = 64;
    constexpr int kIn = 64;
    constexpr int kSeq = 8;
    const auto weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kOut) * kIn);
    const auto x = instinct::test::pattern(static_cast<std::size_t>(kSeq) * kIn);
    instinct::test::DeviceBuffer dw;
    instinct::test::DeviceBuffer dx;
    instinct::test::DeviceBuffer dy;
    CHECK(dw.allocate(weight.size()));
    CHECK(dw.upload(weight.data(), weight.size()));
    CHECK(dx.allocate(x.size() * sizeof(float)));
    CHECK(dx.upload(x.data(), x.size() * sizeof(float)));
    CHECK(dy.allocate(static_cast<std::size_t>(kSeq) * kOut * sizeof(float)));

    const std::uint64_t before = plan::invocations(Arm::Default);
    CHECK(cuda::linear(dw.data(), kTypeQ4_0, static_cast<const float*>(dx.data()),
                       kSeq, kOut, kIn, static_cast<float*>(dy.data())) ==
          cuda::Status::Ok);
    CHECK(plan::invocations(Arm::Default) == before + 1);
}

#if defined(INSTINCT_WITH_CROQTILE)
Status call_case(Epilogue kind, int out_dim, int in_dim, int seq,
                 const void* weight, const float* x, const float* extra,
                 float* y) {
    using namespace instinct::kernel::cuda;
    switch (kind) {
        case Epilogue::None:
            return linear(weight, kTypeQ4_0, x, seq, out_dim, in_dim, y);
        case Epilogue::Residual:
            return linear_residual(weight, kTypeQ4_0, x, seq, out_dim, in_dim,
                                   extra, y);
        case Epilogue::SiluMul:
            return linear_silu_mul(weight, kTypeQ4_0, x, seq, out_dim, in_dim,
                                   extra, y);
        case Epilogue::Sigmoid:
            return linear_sigmoid(weight, kTypeQ4_0, x, seq, out_dim, in_dim, y);
        case Epilogue::SoftplusAffine:
            break;
    }
    return Status::Error;
}

template <typename Call>
double time_call(Call&& call, Arm arm) {
    using namespace instinct::kernel;
    plan::set_forced_arm(arm);
    // Warm up the arm's workspace and any lazy device state.
    CHECK(call() == cuda::Status::Ok);
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    instinct::test::check_cuda(cudaEventCreate(&start), "cudaEventCreate");
    instinct::test::check_cuda(cudaEventCreate(&stop), "cudaEventCreate");
    constexpr int kReps = 10;
    {
        // The public entries finish the launch per call; defer the stream sync
        // so the event window measures kernels, not host round trips.
        cuda::DeferSync defer;
        instinct::test::check_cuda(cudaEventRecord(start), "cudaEventRecord");
        for (int i = 0; i < kReps; ++i) {
            CHECK(call() == cuda::Status::Ok);
        }
        instinct::test::check_cuda(cudaEventRecord(stop), "cudaEventRecord");
        instinct::test::check_cuda(cudaEventSynchronize(stop),
                                   "cudaEventSynchronize");
    }
    float ms = 0.0f;
    instinct::test::check_cuda(cudaEventElapsedTime(&ms, start, stop),
                               "cudaEventElapsedTime");
    instinct::test::check_cuda(cudaEventDestroy(start), "cudaEventDestroy");
    instinct::test::check_cuda(cudaEventDestroy(stop), "cudaEventDestroy");
    plan::clear_forced_arm();
    return ms / kReps;
}

void run_row(const Row& row) {
    using namespace instinct::kernel;
    CHECK(row.key.op == Op::Linear);
    CHECK(row.key.dtype == kTypeQ4_0);
    const int seq = static_cast<int>(row.key.s0);
    const int out_dim = static_cast<int>(row.key.s1);
    const int in_dim = static_cast<int>(row.key.s2);
    const Epilogue kind = static_cast<Epilogue>(row.key.flags);

    const auto weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(out_dim) * in_dim);
    const auto x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    const auto extra =
        instinct::test::pattern(static_cast<std::size_t>(seq) * out_dim);
    instinct::test::DeviceBuffer dw;
    instinct::test::DeviceBuffer dx;
    instinct::test::DeviceBuffer dextra;
    instinct::test::DeviceBuffer dy_default;
    instinct::test::DeviceBuffer dy_arm;
    CHECK(dw.allocate(weight.size()));
    CHECK(dw.upload(weight.data(), weight.size()));
    CHECK(dx.allocate(x.size() * sizeof(float)));
    CHECK(dx.upload(x.data(), x.size() * sizeof(float)));
    CHECK(dextra.allocate(extra.size() * sizeof(float)));
    CHECK(dextra.upload(extra.data(), extra.size() * sizeof(float)));
    const std::size_t out_bytes =
        static_cast<std::size_t>(seq) * out_dim * sizeof(float);
    CHECK(dy_default.allocate(out_bytes));
    CHECK(dy_arm.allocate(out_bytes));

    auto call = [&](float* y) {
        return call_case(kind, out_dim, in_dim, seq, dw.data(),
                         static_cast<const float*>(dx.data()),
                         static_cast<const float*>(dextra.data()), y);
    };

    plan::set_forced_arm(Arm::Default);
    CHECK(call(static_cast<float*>(dy_default.data())) == cuda::Status::Ok);
    plan::set_forced_arm(Arm::CroqTileQ4Wgmma);
    const std::uint64_t arm_calls = plan::invocations(Arm::CroqTileQ4Wgmma);
    CHECK(call(static_cast<float*>(dy_arm.data())) == cuda::Status::Ok);
    plan::clear_forced_arm();
    CHECK(plan::invocations(Arm::CroqTileQ4Wgmma) == arm_calls + 1);

    std::vector<float> y_default(static_cast<std::size_t>(seq) * out_dim);
    std::vector<float> y_arm(y_default.size());
    CHECK(dy_default.download(y_default.data(), out_bytes));
    CHECK(dy_arm.download(y_arm.data(), out_bytes));
    const double diff = instinct::test::max_abs_diff(y_arm, y_default);
    const double scale = *std::max_element(
        y_default.begin(), y_default.end(),
        [](float a, float b) { return std::fabs(a) < std::fabs(b); });
    const double magnitude = std::fabs(scale);
    std::printf("plan %d/%d/%d/%d: max_abs_diff=%.6g max_abs=%.6g\n", seq,
                out_dim, in_dim, row.key.flags, diff, magnitude);
    CHECK(diff <= 5e-3 * std::max(magnitude, 1.0));

    const double arm_ms = time_call(
        [&] { return call(static_cast<float*>(dy_arm.data())); },
        Arm::CroqTileQ4Wgmma);
    const double default_ms = time_call(
        [&] { return call(static_cast<float*>(dy_default.data())); },
        Arm::Default);
    std::printf("plan %d/%d/%d/%d: default=%.3f ms croqtile=%.3f ms speedup=%.2fx\n",
                seq, out_dim, in_dim, row.key.flags, default_ms, arm_ms,
                default_ms / arm_ms);
    // The table row exists because this arm measured faster; a 2% band keeps
    // noise from failing the check without letting a regression through.
    CHECK(arm_ms <= default_ms * 1.02);

    // With no override, the exact key must route to the arm in a real call.
    const std::uint64_t routed = plan::invocations(Arm::CroqTileQ4Wgmma);
    CHECK(call(static_cast<float*>(dy_arm.data())) == cuda::Status::Ok);
    CHECK(plan::invocations(Arm::CroqTileQ4Wgmma) == routed + 1);
}
#endif

}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA kernel plan", [] {
        check_lookup();
        check_dispatch_counters();
#if defined(INSTINCT_WITH_CROQTILE)
        for (const Row& row : kRows) run_row(row);
#endif
    });
}
