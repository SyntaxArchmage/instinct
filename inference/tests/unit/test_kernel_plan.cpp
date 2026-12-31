#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/rms_norm.h"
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
using instinct::kernel::kTypeQ4_1;
using instinct::kernel::kTypeQ5_K;
using instinct::kernel::plan::Arm;
using instinct::kernel::plan::Key;
using instinct::kernel::plan::Op;
using instinct::kernel::plan::Row;
using instinct::kernel::plan::kEpilogueNone;
using instinct::kernel::plan::kEpilogueResidual;
using instinct::kernel::plan::kEpilogueSiluMul;

constexpr Arm kMmaArm = Arm::MmaSyncQ4Sm86;

// The same rows plan.cpp compiles; the lookup and timing checks below are
// derived from this list, so a new row gets coverage automatically.
constexpr Row kRows[] = {
#define PLAN_ROW(op, dtype, s0, s0_hi, s1, s2, flags, arm) \
    Row{{op, dtype, s0, s1, s2, flags}, s0_hi, arm},
#include "kernel/plan/plan_table.inc"
#undef PLAN_ROW
};

// Whether an arm can run on the current device: `lookup` returns the row's
// arm in every CUDA build (plan.cpp marks each registered arm available at
// compile time), and the arm itself declines at runtime with Unsupported on a
// device it does not cover (CroqTile needs sm_90, the mma arm sm_86), so the
// timing/parity loop runs only where the arm actually executes.
bool arm_runs_here(Arm arm) {
    if (arm == Arm::Default) return true;
    int device = 0;
    int major = 0;
    int minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                               device) != cudaSuccess) {
        return false;
    }
    if (arm == Arm::CroqTileQ4Wgmma) {
#if defined(INSTINCT_WITH_CROQTILE)
        return major == 9 && minor == 0;
#else
        return false;
#endif
    }
    if (arm == kMmaArm) return major == 8 && minor == 6;
    return false;
}

// What `lookup` returns for a row's key: an arm not compiled into this build
// is unavailable in plan.cpp and falls back to Default; the mma.sync arm is
// built into every CUDA build and declines per device inside the arm.
Arm expected_arm(const Row& row) {
    if (row.arm == Arm::CroqTileQ4Wgmma) {
#if defined(INSTINCT_WITH_CROQTILE)
        return Arm::CroqTileQ4Wgmma;
#else
        return Arm::Default;
#endif
    }
    return row.arm;
}

Key linear_key(std::int32_t dtype, int seq, int out_dim, int in_dim,
               int flags = 0) {
    return Key{Op::Linear, dtype, seq, out_dim, in_dim, flags};
}

void check_lookup() {
    using instinct::kernel::plan::lookup;
    for (const Row& row : kRows) {
        CHECK(row.key.op == Op::Linear);
        CHECK(lookup(row.key) == expected_arm(row));
    }

    // One token below the widest row's interval, and a shape/dtype/epilogue
    // that no row lists.
    const Key miss_width = linear_key(kTypeQ4_0, 15, 17408, 5120);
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
    CHECK(lookup(probe) == expected_arm(kRows[0]));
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

Status call_case(Epilogue kind, std::int32_t dtype, int out_dim, int in_dim,
                 int seq, const void* weight, const float* x, const float* extra,
                 float* y) {
    using namespace instinct::kernel::cuda;
    switch (kind) {
        case Epilogue::None:
            return linear(weight, dtype, x, seq, out_dim, in_dim, y);
        case Epilogue::Residual:
            return linear_residual(weight, dtype, x, seq, out_dim, in_dim, extra,
                                   y);
        case Epilogue::SiluMul:
            return linear_silu_mul(weight, dtype, x, seq, out_dim, in_dim, extra,
                                   y);
        case Epilogue::Sigmoid:
            return linear_sigmoid(weight, dtype, x, seq, out_dim, in_dim, y);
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

// The wk/wv row is also the only key served through linear_pair. The fused
// dp4a launch, not the single-call default arm, is what the deployed pair
// competes against at this key, so time the pair entry too: once with the
// activation quantized inside each call and once with the rms_norm_q4-prepared
// handle the model actually passes.
bool is_pair_key(const Key& key) {
    return key.op == Op::Linear && key.dtype == kTypeQ4_0 && key.s1 == 1024 &&
           key.s2 == 5120 && key.flags == kEpilogueNone;
}

// One measurement of the wk/wv row at `seq`. The deployed pair receives the
// shared activation from rms_norm_q4, so both the fused dp4a launch and the two
// arm calls skip quantization inside the timed calls; the unprepared shape is
// timed too because it covers the pair's own dispatch fallback.
void run_pair_at(const Row& row, int seq, bool require_win = true) {
    using namespace instinct::kernel;
    if (expected_arm(row) == Arm::Default || !arm_runs_here(row.arm)) return;
    const int out_dim = static_cast<int>(row.key.s1);
    const int in_dim = static_cast<int>(row.key.s2);

    const auto weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(out_dim) * in_dim);
    const auto x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    instinct::test::DeviceBuffer dw0;
    instinct::test::DeviceBuffer dw1;
    instinct::test::DeviceBuffer dx;
    CHECK(dw0.allocate(weight.size()));
    CHECK(dw0.upload(weight.data(), weight.size()));
    CHECK(dw1.allocate(weight.size()));
    CHECK(dw1.upload(weight.data(), weight.size()));
    CHECK(dx.allocate(x.size() * sizeof(float)));
    CHECK(dx.upload(x.data(), x.size() * sizeof(float)));
    const std::size_t out_bytes =
        static_cast<std::size_t>(seq) * out_dim * sizeof(float);
    instinct::test::DeviceBuffer dy_default0;
    instinct::test::DeviceBuffer dy_default1;
    instinct::test::DeviceBuffer dy_arm0;
    instinct::test::DeviceBuffer dy_arm1;
    CHECK(dy_default0.allocate(out_bytes));
    CHECK(dy_default1.allocate(out_bytes));
    CHECK(dy_arm0.allocate(out_bytes));
    CHECK(dy_arm1.allocate(out_bytes));

    auto call = [&](float* y0, float* y1) {
        return cuda::linear_pair(dw0.data(), dw1.data(), kTypeQ4_0, kTypeQ4_0,
                                 static_cast<const float*>(dx.data()), seq,
                                 out_dim, in_dim, y0, y1);
    };

    plan::set_forced_arm(Arm::Default);
    CHECK(call(static_cast<float*>(dy_default0.data()),
               static_cast<float*>(dy_default1.data())) == cuda::Status::Ok);
    plan::set_forced_arm(row.arm);
    const std::uint64_t arm_calls = plan::invocations(row.arm);
    CHECK(call(static_cast<float*>(dy_arm0.data()),
               static_cast<float*>(dy_arm1.data())) == cuda::Status::Ok);
    plan::clear_forced_arm();
    // The pair entry issues one arm call per side.
    CHECK(plan::invocations(row.arm) == arm_calls + 2);

    std::vector<float> y_default0(static_cast<std::size_t>(seq) * out_dim);
    std::vector<float> y_default1(y_default0.size());
    std::vector<float> y_arm0(y_default0.size());
    std::vector<float> y_arm1(y_default0.size());
    CHECK(dy_default0.download(y_default0.data(), out_bytes));
    CHECK(dy_default1.download(y_default1.data(), out_bytes));
    CHECK(dy_arm0.download(y_arm0.data(), out_bytes));
    CHECK(dy_arm1.download(y_arm1.data(), out_bytes));
    const double diff =
        std::max(instinct::test::max_abs_diff(y_arm0, y_default0),
                 instinct::test::max_abs_diff(y_arm1, y_default1));
    const double scale = std::max(
        *std::max_element(y_default0.begin(), y_default0.end(),
                          [](float a, float b) { return std::fabs(a) < std::fabs(b); }),
        *std::max_element(y_default1.begin(), y_default1.end(),
                          [](float a, float b) { return std::fabs(a) < std::fabs(b); }));
    const double magnitude = std::fabs(scale);
    std::printf("plan pair %d/%d/%d/%d: max_abs_diff=%.6g max_abs=%.6g\n", seq,
                out_dim, in_dim, row.key.flags, diff, magnitude);
    CHECK(diff <= 5e-3 * std::max(magnitude, 1.0));

    const double arm_ms = time_call(
        [&] {
            return call(static_cast<float*>(dy_arm0.data()),
                        static_cast<float*>(dy_arm1.data()));
        },
        row.arm);
    const double default_ms = time_call(
        [&] {
            return call(static_cast<float*>(dy_default0.data()),
                        static_cast<float*>(dy_default1.data()));
        },
        Arm::Default);
    std::printf("plan pair %d/%d/%d/%d: default=%.3f ms %s=%.3f ms "
                "speedup=%.2fx\n",
                seq, out_dim, in_dim, row.key.flags, default_ms,
                plan::arm_name(row.arm), arm_ms, default_ms / arm_ms);
    if (require_win) CHECK(arm_ms <= default_ms * 1.02);

    // The deployed pair receives the shared activation from rms_norm_q4, so
    // neither side quantizes inside the timed calls.
    instinct::test::DeviceBuffer dnorm;
    instinct::test::DeviceBuffer dnormed;
    const auto norm = instinct::test::pattern(static_cast<std::size_t>(in_dim));
    CHECK(dnorm.allocate(norm.size() * sizeof(float)));
    CHECK(dnorm.upload(norm.data(), norm.size() * sizeof(float)));
    CHECK(dnormed.allocate(x.size() * sizeof(float)));
    instinct::kernel::cuda::Q4Activation prepared;
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              static_cast<const float*>(dx.data()),
              static_cast<const float*>(dnorm.data()), seq, in_dim, 1e-5f,
              static_cast<float*>(dnormed.data()), &prepared) == cuda::Status::Ok);
    auto call_prepared = [&](float* y0, float* y1) {
        return cuda::linear_pair(dw0.data(), dw1.data(), kTypeQ4_0, kTypeQ4_0,
                                 static_cast<const float*>(dnormed.data()), seq,
                                 out_dim, in_dim, y0, y1, &prepared);
    };
    const double prepared_arm_ms = time_call(
        [&] {
            return call_prepared(static_cast<float*>(dy_arm0.data()),
                                 static_cast<float*>(dy_arm1.data()));
        },
        row.arm);
    const double prepared_default_ms = time_call(
        [&] {
            return call_prepared(static_cast<float*>(dy_default0.data()),
                                 static_cast<float*>(dy_default1.data()));
        },
        Arm::Default);
    std::printf("plan pair prepared %d/%d/%d/%d: default=%.3f ms %s=%.3f "
                "ms speedup=%.2fx\n",
                seq, out_dim, in_dim, row.key.flags, prepared_default_ms,
                plan::arm_name(row.arm), prepared_arm_ms,
                prepared_default_ms / prepared_arm_ms);
    // The model's pair call gets the shared prepared activation, so this is the
    // comparison the row's registration rests on.
    if (require_win) CHECK(prepared_arm_ms <= prepared_default_ms * 1.02);
}

// The pair row is timed at both ends of its interval, and one seq below it must
// miss so the pair falls back to the fused dp4a launch.
void run_pair_row() {
    const Row* row = nullptr;
    for (const Row& candidate : kRows) {
        if (is_pair_key(candidate.key)) row = &candidate;
    }
    CHECK(row != nullptr);
    const int lo = static_cast<int>(row->key.s0);
    const int hi = static_cast<int>(row->s0_hi);
    CHECK(lo <= hi);
    run_pair_at(*row, lo);
    if (hi != lo) run_pair_at(*row, hi);
    if (lo > 1) {
        Key below = row->key;
        below.s0 = lo - 1;
        CHECK(instinct::kernel::plan::lookup(below) == Arm::Default);
    }
}

// One measurement of a row at `seq`: allocates the row's shape at that width,
// checks parity against the default arm and times both arms.
void run_case_at(const Row& row, int seq, bool require_win = true) {
    using namespace instinct::kernel;
    const Arm arm = expected_arm(row);
    if (arm == Arm::Default || !arm_runs_here(arm)) return;
    CHECK(row.key.op == Op::Linear);
    CHECK(row.key.dtype == kTypeQ4_0 || row.key.dtype == kTypeQ4_1 ||
          row.key.dtype == kTypeQ5_K);
    const int out_dim = static_cast<int>(row.key.s1);
    const int in_dim = static_cast<int>(row.key.s2);
    const Epilogue kind = static_cast<Epilogue>(row.key.flags);

    const std::size_t weight_elements =
        static_cast<std::size_t>(out_dim) * in_dim;
    const auto weight = [&] {
        if (row.key.dtype == kTypeQ4_0) {
            return instinct::test::q4_0_data(weight_elements);
        }
        if (row.key.dtype == kTypeQ4_1) {
            return instinct::test::q4_1_data(weight_elements);
        }
        return instinct::test::q5_k_data(weight_elements);
    }();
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
        return call_case(kind, row.key.dtype, out_dim, in_dim, seq, dw.data(),
                         static_cast<const float*>(dx.data()),
                         static_cast<const float*>(dextra.data()), y);
    };

    plan::set_forced_arm(Arm::Default);
    CHECK(call(static_cast<float*>(dy_default.data())) == cuda::Status::Ok);
    plan::set_forced_arm(arm);
    const std::uint64_t arm_calls = plan::invocations(arm);
    CHECK(call(static_cast<float*>(dy_arm.data())) == cuda::Status::Ok);
    plan::clear_forced_arm();
    CHECK(plan::invocations(arm) == arm_calls + 1);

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
        [&] { return call(static_cast<float*>(dy_arm.data())); }, arm);
    const double default_ms = time_call(
        [&] { return call(static_cast<float*>(dy_default.data())); },
        Arm::Default);
    std::printf("plan %d/%d/%d/%d: default=%.3f ms %s=%.3f ms speedup=%.2fx\n",
                seq, out_dim, in_dim, row.key.flags, default_ms,
                plan::arm_name(arm), arm_ms, default_ms / arm_ms);
    if (require_win) {
        // The row exists because the arm measured faster inside this interval;
        // a 2% band keeps noise from failing the check without letting a
        // regression through. With no override, this seq must also route to the
        // arm in a real call.
        CHECK(arm_ms <= default_ms * 1.02);
        const std::uint64_t routed = plan::invocations(arm);
        CHECK(call(static_cast<float*>(dy_arm.data())) == cuda::Status::Ok);
        CHECK(plan::invocations(arm) == routed + 1);
    }
}

// Every row is timed at both ends of its interval; the seq below the interval
// must miss so the dispatcher falls back to Default there.
void run_row(const Row& row) {
    const int lo = static_cast<int>(row.key.s0);
    const int hi = static_cast<int>(row.s0_hi);
    CHECK(lo <= hi);
    CHECK(lo >= 1);
    run_case_at(row, lo);
    if (hi != lo) run_case_at(row, hi);
    if (lo > 1) {
        Key below = row.key;
        below.s0 = lo - 1;
        CHECK(instinct::kernel::plan::lookup(below) == Arm::Default);
    }
}

}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA kernel plan", [] {
        check_lookup();
        check_dispatch_counters();
        for (const Row& row : kRows) run_row(row);
        run_pair_row();
    });
}
