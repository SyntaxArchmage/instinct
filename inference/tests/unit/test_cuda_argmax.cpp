#include "kernel/cuda/argmax.h"

#include "kernel/cuda/launch.cuh"

#include "cuda_fixture.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
void expect_ids(const std::vector<float>& logits, int rows, int vocab,
                const std::vector<std::int32_t>& expected, const char* name) {
    instinct::test::DeviceBuffer device_logits;
    instinct::test::DeviceBuffer device_ids;
    const std::size_t logit_bytes = logits.size() * sizeof(float);
    CHECK(device_logits.allocate(logit_bytes));
    CHECK(device_logits.upload(logits.data(), logit_bytes));
    CHECK(device_ids.allocate(expected.size() * sizeof(std::int32_t)));
    CHECK(instinct::kernel::cuda::argmax_rows(
              static_cast<const float*>(device_logits.data()), rows, vocab,
              static_cast<std::int32_t*>(device_ids.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<std::int32_t> actual(expected.size(), -7);
    CHECK(device_ids.download(actual.data(), actual.size() * sizeof(std::int32_t)));
    for (std::size_t row = 0; row < actual.size(); ++row) {
        std::printf("%s row%zu: id=%d expected=%d\n", name, row, actual[row],
                    expected[row]);
        CHECK(actual[row] == expected[row]);
    }
}

void check_argmax() {
    // Ties keep the first maximum; a negative maximum still wins normally.
    constexpr int vocab = 1000;
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    for (int i = 0; i < vocab; ++i) {
        logits[static_cast<std::size_t>(i)] =
            static_cast<float>((i * 37) % 509) / 509.0f - 1.0f;
    }
    logits[100] = 5.0f;
    logits[900] = 5.0f;
    expect_ids(logits, 1, vocab, {100}, "cuda argmax tie");

    std::vector<float> negative(static_cast<std::size_t>(vocab), -10.0f);
    negative[731] = -0.5f;
    negative[20] = -3.0f;
    expect_ids(negative, 1, vocab, {731}, "cuda argmax negative");

    // Two rows with independent maxima.
    // -0.0 and +0.0 compare equal in the sampler; the first one still wins.
    std::vector<float> zeros(static_cast<std::size_t>(vocab), -1.0f);
    zeros[100] = -0.0f;
    zeros[900] = 0.0f;
    expect_ids(zeros, 1, vocab, {100}, "cuda argmax signed zero");

    std::vector<float> rows_logits(2 * static_cast<std::size_t>(vocab), 0.0f);
    rows_logits[17] = 1.0f;
    rows_logits[vocab + 993] = 2.0f;
    expect_ids(rows_logits, 2, vocab, {17, 993}, "cuda argmax rows");

    // Any non-finite logit marks the row (-1) instead of winning the max.
    std::vector<float> bad = logits;
    bad[456] = std::numeric_limits<float>::infinity();
    expect_ids(bad, 1, vocab, {-1}, "cuda argmax inf");
    bad[456] = std::numeric_limits<float>::quiet_NaN();
    expect_ids(bad, 1, vocab, {-1}, "cuda argmax nan");

    using instinct::kernel::cuda::Status;
    CHECK(instinct::kernel::cuda::argmax_rows(nullptr, 1, 4, nullptr) ==
          Status::Error);
    float value = 0.0f;
    std::int32_t id = 0;
    CHECK(instinct::kernel::cuda::argmax_rows(&value, 0, 4, &id) == Status::Error);
    CHECK(instinct::kernel::cuda::argmax_rows(&value, 1, 0, &id) == Status::Error);
}

// Readout: the batch decode tail scans [rows, vocab] per step; track it across
// changes. rows=1 is the single-pending path, rows=8 the full decode group.
void time_argmax(int rows) {
    constexpr int vocab = 248320;
    const std::size_t count = static_cast<std::size_t>(rows) * vocab;
    std::vector<float> logits(count);
    for (std::size_t i = 0; i < count; ++i) {
        logits[i] = static_cast<float>((i * 37) % 1009) / 1009.0f;
    }
    instinct::test::DeviceBuffer device_logits;
    instinct::test::DeviceBuffer device_ids;
    CHECK(device_logits.allocate(count * sizeof(float)));
    CHECK(device_logits.upload(logits.data(), count * sizeof(float)));
    CHECK(device_ids.allocate(rows * sizeof(std::int32_t)));
    auto* ids = static_cast<std::int32_t*>(device_ids.data());
    const auto* src = static_cast<const float*>(device_logits.data());
    instinct::kernel::cuda::DeferSync defer;
    for (int warmup = 0; warmup < 2; ++warmup) {
        CHECK(instinct::kernel::cuda::argmax_rows(src, rows, vocab, ids) ==
              instinct::kernel::cuda::Status::Ok);
    }
    const auto start = std::chrono::steady_clock::now();
    constexpr int kReps = 10;
    for (int rep = 0; rep < kReps; ++rep) {
        CHECK(instinct::kernel::cuda::argmax_rows(src, rows, vocab, ids) ==
              instinct::kernel::cuda::Status::Ok);
    }
    CHECK(defer.finish(instinct::kernel::cuda::Status::Ok) ==
          instinct::kernel::cuda::Status::Ok);
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start);
    std::printf("argmax rows=%d vocab=%d: %.1f us/call\n", rows, vocab,
                elapsed.count() / 1000.0 / kReps);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA argmax", [] {
        check_argmax();
        time_argmax(8);
        time_argmax(1);
    });
}
