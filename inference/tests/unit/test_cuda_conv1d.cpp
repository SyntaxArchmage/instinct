#include "kernel/cuda/conv1d.h"

#include "cuda_fixture.h"
#include "kernel/cuda/batch_limits.h"
#include "kernel/cuda/l2_normalize.h"
#include "kernel/ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace {
void check_case(int tokens, int channels, int kernel_size, int past, bool silu,
                const char* name) {
    const std::vector<float> input = instinct::test::pattern(
        static_cast<std::size_t>(tokens) * channels, 3, 5, 17);
    std::vector<float> window = instinct::test::pattern(
        static_cast<std::size_t>(kernel_size) * channels, 7, 2, 19);
    const std::vector<float> kernel = instinct::test::pattern(
        static_cast<std::size_t>(channels) * kernel_size, 5, 9, 23);
    std::vector<float> expected_window = window;
    std::vector<float> expected(static_cast<std::size_t>(tokens) * channels);
    for (int t = 0; t < tokens; ++t) {
        const int row = (past + t) % kernel_size;
        std::copy_n(input.data() + static_cast<std::size_t>(t) * channels, channels,
                    expected_window.data() + static_cast<std::size_t>(row) * channels);
        instinct::kernel::conv1d(expected_window.data(), kernel.data(), channels,
                                 kernel_size, row,
                                 expected.data() + static_cast<std::size_t>(t) * channels);
        if (silu) {
            for (int c = 0; c < channels; ++c) {
                float& value = expected[static_cast<std::size_t>(t) * channels + c];
                value = instinct::kernel::silu(value);
            }
        }
    }

    instinct::test::DeviceBuffer device_input;
    instinct::test::DeviceBuffer device_window;
    instinct::test::DeviceBuffer device_kernel;
    instinct::test::DeviceBuffer device_out;
    const std::size_t input_bytes = input.size() * sizeof(float);
    const std::size_t window_bytes = window.size() * sizeof(float);
    const std::size_t kernel_bytes = kernel.size() * sizeof(float);
    const std::size_t out_bytes = expected.size() * sizeof(float);
    CHECK(device_input.allocate(input_bytes));
    CHECK(device_window.allocate(window_bytes));
    CHECK(device_kernel.allocate(kernel_bytes));
    CHECK(device_out.allocate(out_bytes));
    CHECK(device_input.upload(input.data(), input_bytes));
    CHECK(device_window.upload(window.data(), window_bytes));
    CHECK(device_kernel.upload(kernel.data(), kernel_bytes));
    const auto run = silu ? instinct::kernel::cuda::conv1d_silu
                              : instinct::kernel::cuda::conv1d;
    CHECK(run(static_cast<const float*>(device_input.data()),
              static_cast<float*>(device_window.data()),
              static_cast<const float*>(device_kernel.data()), tokens, channels,
              kernel_size, past, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);

    std::vector<float> actual(expected.size());
    std::vector<float> actual_window(window.size());
    CHECK(device_out.download(actual.data(), out_bytes));
    CHECK(device_window.download(actual_window.data(), window_bytes));
    instinct::test::expect_close(actual, expected, name, 1e-6, 1e-6);
    instinct::test::expect_close(actual_window, expected_window,
                                 (std::string(name) + " window").c_str(), 1e-6, 1e-6);
}

void expect_bitwise(const std::vector<float>& actual,
                    const std::vector<float>& expected, const char* name) {
    CHECK(actual.size() == expected.size());
    const double max_abs = instinct::test::max_abs_diff(actual, expected);
    std::printf("%s: %s max_abs=%.9g\n", name,
                max_abs == 0.0 ? "bitwise" : "DIFF", max_abs);
    CHECK(max_abs == 0.0);
}

// The fused decode entry must be the conv1d_silu + l2_normalize_heads pair's
// exact drop-in at the single-token shape: the conv is the quad stencil's
// leading-token walk and each head row runs one block_sum at the
// l2_normalize_heads width, so out and the ring window match bit for bit.
void check_fused_case(int channels, int kernel_size, int groups, int dim, int past,
                      const char* name) {
    constexpr float kEps = 1e-6f;
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_supported(channels, kernel_size,
                                                           groups, dim));
    const std::vector<float> input = instinct::test::pattern(
        static_cast<std::size_t>(channels), 3, 5, 17);
    const std::vector<float> window = instinct::test::pattern(
        static_cast<std::size_t>(kernel_size) * channels, 7, 2, 19);
    const std::vector<float> kernel = instinct::test::pattern(
        static_cast<std::size_t>(channels) * kernel_size, 5, 9, 23);
    const std::size_t value_bytes = input.size() * sizeof(float);
    const std::size_t window_bytes = window.size() * sizeof(float);
    const std::size_t kernel_bytes = kernel.size() * sizeof(float);

    instinct::test::DeviceBuffer device_input;
    instinct::test::DeviceBuffer device_kernel;
    instinct::test::DeviceBuffer pair_window;
    instinct::test::DeviceBuffer fused_window;
    instinct::test::DeviceBuffer pair_out;
    instinct::test::DeviceBuffer fused_out;
    CHECK(device_input.allocate(value_bytes));
    CHECK(device_kernel.allocate(kernel_bytes));
    CHECK(pair_window.allocate(window_bytes));
    CHECK(fused_window.allocate(window_bytes));
    CHECK(pair_out.allocate(value_bytes));
    CHECK(fused_out.allocate(value_bytes));
    CHECK(device_input.upload(input.data(), value_bytes));
    CHECK(device_kernel.upload(kernel.data(), kernel_bytes));
    CHECK(pair_window.upload(window.data(), window_bytes));
    CHECK(fused_window.upload(window.data(), window_bytes));
    const auto* input_ptr = static_cast<const float*>(device_input.data());
    const auto* kernel_ptr = static_cast<const float*>(device_kernel.data());
    float* pair_window_ptr = static_cast<float*>(pair_window.data());
    float* fused_window_ptr = static_cast<float*>(fused_window.data());
    float* pair_out_ptr = static_cast<float*>(pair_out.data());
    float* fused_out_ptr = static_cast<float*>(fused_out.data());
    using instinct::kernel::cuda::Status;
    // The pair the model ran before the fusion, then the fused entry.
    CHECK(instinct::kernel::cuda::conv1d_silu(input_ptr, pair_window_ptr, kernel_ptr,
                                              1, channels, kernel_size, past,
                                              pair_out_ptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::l2_normalize_heads(pair_out_ptr, 1, groups, dim,
                                                     channels, kEps) == Status::Ok);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2(
              input_ptr, fused_window_ptr, kernel_ptr, channels, kernel_size, past,
              fused_out_ptr, groups, dim, kEps) == Status::Ok);

    std::vector<float> expected(input.size());
    std::vector<float> actual(input.size());
    std::vector<float> expected_window(window.size());
    std::vector<float> actual_window(window.size());
    CHECK(pair_out.download(expected.data(), value_bytes));
    CHECK(fused_out.download(actual.data(), value_bytes));
    CHECK(pair_window.download(expected_window.data(), window_bytes));
    CHECK(fused_window.download(actual_window.data(), window_bytes));
    expect_bitwise(actual, expected, name);
    expect_bitwise(actual_window, expected_window,
                   (std::string(name) + " window").c_str());
}

// Shapes the fused entry does not take keep the conv1d_silu + l2_normalize_heads
// pair; pin that pair against the CPU chain at those shapes.
void check_pair_case(int tokens, int channels, int kernel_size, int groups, int dim,
                     int past, const char* name) {
    constexpr float kEps = 1e-6f;
    const std::size_t value_count = static_cast<std::size_t>(tokens) * channels;
    const std::vector<float> input = instinct::test::pattern(value_count, 3, 5, 17);
    const std::vector<float> window = instinct::test::pattern(
        static_cast<std::size_t>(kernel_size) * channels, 7, 2, 19);
    const std::vector<float> kernel = instinct::test::pattern(
        static_cast<std::size_t>(channels) * kernel_size, 5, 9, 23);
    std::vector<float> expected_window = window;
    std::vector<float> expected(value_count);
    for (int t = 0; t < tokens; ++t) {
        const int row = (past + t) % kernel_size;
        std::copy_n(input.data() + static_cast<std::size_t>(t) * channels, channels,
                    expected_window.data() +
                        static_cast<std::size_t>(row) * channels);
        float* row_out = expected.data() + static_cast<std::size_t>(t) * channels;
        instinct::kernel::conv1d(expected_window.data(), kernel.data(), channels,
                                 kernel_size, row, row_out);
        for (int c = 0; c < channels; ++c) {
            row_out[c] = instinct::kernel::silu(row_out[c]);
        }
        instinct::kernel::l2_normalize_heads(row_out, groups, dim, kEps);
    }

    instinct::test::DeviceBuffer device_input;
    instinct::test::DeviceBuffer device_window;
    instinct::test::DeviceBuffer device_kernel;
    instinct::test::DeviceBuffer device_out;
    const std::size_t value_bytes = value_count * sizeof(float);
    const std::size_t window_bytes = window.size() * sizeof(float);
    const std::size_t kernel_bytes = kernel.size() * sizeof(float);
    CHECK(device_input.allocate(value_bytes));
    CHECK(device_window.allocate(window_bytes));
    CHECK(device_kernel.allocate(kernel_bytes));
    CHECK(device_out.allocate(value_bytes));
    CHECK(device_input.upload(input.data(), value_bytes));
    CHECK(device_window.upload(window.data(), window_bytes));
    CHECK(device_kernel.upload(kernel.data(), kernel_bytes));
    float* out = static_cast<float*>(device_out.data());
    CHECK(instinct::kernel::cuda::conv1d_silu(
              static_cast<const float*>(device_input.data()),
              static_cast<float*>(device_window.data()),
              static_cast<const float*>(device_kernel.data()), tokens, channels,
              kernel_size, past, out) == instinct::kernel::cuda::Status::Ok);
    CHECK(instinct::kernel::cuda::l2_normalize_heads(
              out, tokens, groups, dim, channels, kEps) ==
          instinct::kernel::cuda::Status::Ok);

    std::vector<float> actual(value_count);
    std::vector<float> actual_window(window.size());
    CHECK(device_out.download(actual.data(), value_bytes));
    CHECK(device_window.download(actual_window.data(), window_bytes));
    instinct::test::expect_close(actual, expected, name, 1e-6, 1e-6);
    instinct::test::expect_close(actual_window, expected_window,
                                 (std::string(name) + " window").c_str(), 1e-6, 1e-6);
}

void check_fused() {
    // Deployed GDN decode geometry: 10240 channels, 4 taps, 32 Q/K head rows of
    // 128 values (4096 normalized of 10240), at past 0 and a wrapped past.
    check_fused_case(10240, 4, 32, 128, 0, "cuda conv1d_silu_l2 deployed");
    check_fused_case(10240, 4, 32, 128, 3, "cuda conv1d_silu_l2 deployed wrapped");
    // The other quad stencils, a row whose heads are all normalized, and a head
    // boundary inside a block (three normalized heads of four).
    check_fused_case(512, 2, 4, 128, 1, "cuda conv1d_silu_l2 two taps");
    check_fused_case(1024, 3, 8, 128, 2, "cuda conv1d_silu_l2 all heads");
    check_fused_case(1024, 4, 3, 128, 0, "cuda conv1d_silu_l2 partial block");

    // The gate takes only the shapes the whole-block head rows admit.
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_supported(10240, 4, 32, 128));
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_supported(512, 3, 1, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_supported(10240, 4, 32, 64));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_supported(10240, 4, 32, 256));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_supported(10240, 5, 32, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_supported(10240, 1, 32, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_supported(1000, 4, 6, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_supported(10240, 4, 0, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_supported(10240, 4, 81, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_supported(0, 4, 32, 128));

    // A token width above one, narrower heads and a generic-walk shape keep the
    // pair; pin it against the CPU chain at those shapes.
    check_pair_case(2, 10240, 4, 32, 128, 1,
                    "cuda conv1d_silu + l2 two tokens");
    check_pair_case(1, 10240, 4, 20, 64, 0, "cuda conv1d_silu + l2 narrow heads");
    check_pair_case(2, 1000, 5, 6, 128, 3, "cuda conv1d_silu + l2 generic walk");

    // The fused entry rejects what the gate rejects and fails closed on bad
    // arguments.
    using instinct::kernel::cuda::Status;
    instinct::test::DeviceBuffer scratch;
    CHECK(scratch.allocate(10240 * sizeof(float)));
    const auto* ptr = static_cast<const float*>(scratch.data());
    float* out = static_cast<float*>(scratch.data());
    const auto expect_error = [&](const float* input, float* window,
                                  const float* kernel, int channels,
                                  int kernel_size, int past, float* result,
                                  int groups, int dim) {
        CHECK(instinct::kernel::cuda::conv1d_silu_l2(
                  input, window, kernel, channels, kernel_size, past, result,
                  groups, dim, 1e-6f) == Status::Error);
    };
    expect_error(nullptr, out, ptr, 10240, 4, 0, out, 32, 128);
    expect_error(ptr, nullptr, ptr, 10240, 4, 0, out, 32, 128);
    expect_error(ptr, out, nullptr, 10240, 4, 0, out, 32, 128);
    expect_error(ptr, out, ptr, 10240, 4, 0, nullptr, 32, 128);
    expect_error(ptr, out, ptr, 0, 4, 0, out, 32, 128);
    expect_error(ptr, out, ptr, 10240, 0, 0, out, 32, 128);
    expect_error(ptr, out, ptr, 10240, 4, -1, out, 32, 128);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2(ptr, out, ptr, 10240, 5, 0, out,
                                                 32, 128, 1e-6f) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2(ptr, out, ptr, 10240, 4, 0, out,
                                                 32, 64, 1e-6f) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2(ptr, out, ptr, 1000, 4, 0, out,
                                                 6, 128, 1e-6f) ==
          Status::Unsupported);
}

// The batched fused entry must be the conv1d_silu_batch + l2_normalize_heads
// pair's exact drop-in at one-token rows: each 32-thread block covers one
// 128-channel head, its warp normalizes that head with the 128-thread
// l2_normalize_heads reduction order, and the ring rows match bit for bit.
void check_fused_batch_case(int batch, int channels, int kernel_size, int groups,
                            int dim, const std::vector<int>& pasts,
                            const char* name) {
    constexpr float kEps = 1e-6f;
    CHECK(static_cast<int>(pasts.size()) == batch);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, channels, kernel_size, groups, dim));
    const std::size_t value_count =
        static_cast<std::size_t>(batch) * channels;
    const std::size_t window_count = static_cast<std::size_t>(batch) *
                                     kernel_size * channels;
    const std::size_t kernel_count =
        static_cast<std::size_t>(channels) * kernel_size;
    const std::vector<float> input =
        instinct::test::pattern(value_count, 3, 5, 17);
    const std::vector<float> window =
        instinct::test::pattern(window_count, 7, 2, 19);
    const std::vector<float> kernel =
        instinct::test::pattern(kernel_count, 5, 9, 23);

    instinct::test::DeviceBuffer device_input;
    instinct::test::DeviceBuffer device_kernel;
    instinct::test::DeviceBuffer pair_windows;
    instinct::test::DeviceBuffer fused_windows;
    instinct::test::DeviceBuffer pair_out;
    instinct::test::DeviceBuffer fused_out;
    const std::size_t value_bytes = value_count * sizeof(float);
    const std::size_t window_bytes = window_count * sizeof(float);
    CHECK(device_input.allocate(value_bytes));
    CHECK(device_kernel.allocate(kernel_count * sizeof(float)));
    CHECK(pair_windows.allocate(window_bytes));
    CHECK(fused_windows.allocate(window_bytes));
    CHECK(pair_out.allocate(value_bytes));
    CHECK(fused_out.allocate(value_bytes));
    CHECK(device_input.upload(input.data(), value_bytes));
    CHECK(device_kernel.upload(kernel.data(), kernel_count * sizeof(float)));
    CHECK(pair_windows.upload(window.data(), window_bytes));
    CHECK(fused_windows.upload(window.data(), window_bytes));
    const auto* input_ptr = static_cast<const float*>(device_input.data());
    const auto* kernel_ptr = static_cast<const float*>(device_kernel.data());
    float* pair_window_base = static_cast<float*>(pair_windows.data());
    float* fused_window_base = static_cast<float*>(fused_windows.data());
    float* pair_out_ptr = static_cast<float*>(pair_out.data());
    float* fused_out_ptr = static_cast<float*>(fused_out.data());
    const std::size_t per_window =
        static_cast<std::size_t>(kernel_size) * channels;
    std::vector<float*> pair_ptrs(batch);
    std::vector<float*> fused_ptrs(batch);
    for (int b = 0; b < batch; ++b) {
        pair_ptrs[b] = pair_window_base + b * per_window;
        fused_ptrs[b] = fused_window_base + b * per_window;
    }
    using instinct::kernel::cuda::Status;
    CHECK(instinct::kernel::cuda::conv1d_silu_batch(
              input_ptr, pair_ptrs.data(), kernel_ptr, 1, channels, kernel_size,
              pasts.data(), batch, pair_out_ptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::l2_normalize_heads(
              pair_out_ptr, batch, groups, dim, channels, kEps) == Status::Ok);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch(
              input_ptr, fused_ptrs.data(), kernel_ptr, 1, channels, kernel_size,
              pasts.data(), batch, fused_out_ptr, groups, dim, kEps) ==
          Status::Ok);

    std::vector<float> expected(value_count);
    std::vector<float> actual(value_count);
    std::vector<float> expected_window(window_count);
    std::vector<float> actual_window(window_count);
    CHECK(pair_out.download(expected.data(), value_bytes));
    CHECK(fused_out.download(actual.data(), value_bytes));
    CHECK(pair_windows.download(expected_window.data(), window_bytes));
    CHECK(fused_windows.download(actual_window.data(), window_bytes));
    expect_bitwise(actual, expected, name);
    expect_bitwise(actual_window, expected_window,
                   (std::string(name) + " window").c_str());
}

void check_fused_batch() {
    // Deployed batch-4 decode geometry: 10240 channels, 4 taps, 32 Q/K head
    // rows of 128 values, all four sequences with different (wrapped) pasts.
    check_fused_batch_case(4, 10240, 4, 32, 128, {0, 3, 1, 2},
                           "cuda conv1d_silu_l2_batch deployed");
    // The other tap counts, all-heads and partial normalized-head counts, and
    // batch sizes 1..3 pin the per-sequence ring and warp head mapping.
    check_fused_batch_case(1, 512, 2, 4, 128, {1},
                           "cuda conv1d_silu_l2_batch two taps");
    check_fused_batch_case(3, 1024, 3, 3, 128, {0, 2, 4},
                           "cuda conv1d_silu_l2_batch three taps partial");
    check_fused_batch_case(2, 1024, 4, 3, 128, {1, 5},
                           "cuda conv1d_silu_l2_batch four taps partial");
    check_fused_batch_case(2, 128, 4, 1, 128, {0, 2},
                           "cuda conv1d_silu_l2_batch one head");

    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 10240, 4, 32, 128));
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch_supported(1, 512, 2, 4,
                                                                 128));
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch_supported(1, 128, 4, 1,
                                                                 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        2, 10240, 4, 32, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 10240, 4, 32, 64));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 10240, 4, 32, 256));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 10240, 5, 32, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 10240, 1, 32, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 1000, 4, 6, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 10240, 4, 0, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 10240, 4, 81, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 0, 4, 32, 128));
    CHECK(!instinct::kernel::cuda::conv1d_silu_l2_batch_supported(
        1, 96, 4, 1, 128));

    using instinct::kernel::cuda::Status;
    instinct::test::DeviceBuffer scratch;
    CHECK(scratch.allocate(10240 * sizeof(float)));
    const auto* ptr = static_cast<const float*>(scratch.data());
    float* out = static_cast<float*>(scratch.data());
    float* windows[1] = {out};
    const int pasts[1] = {0};
    const auto expect_error = [&](const float* input, float* const* win,
                                  const float* kernel, int tokens, int channels,
                                  int kernel_size, const int* past, int batch,
                                  float* result, int groups, int dim) {
        CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch(
                  input, win, kernel, tokens, channels, kernel_size, past, batch,
                  result, groups, dim, 1e-6f) == Status::Error);
    };
    expect_error(nullptr, windows, ptr, 1, 10240, 4, pasts, 1, out, 32, 128);
    expect_error(ptr, nullptr, ptr, 1, 10240, 4, pasts, 1, out, 32, 128);
    expect_error(ptr, windows, nullptr, 1, 10240, 4, pasts, 1, out, 32, 128);
    expect_error(ptr, windows, ptr, 1, 10240, 4, nullptr, 1, out, 32, 128);
    expect_error(ptr, windows, ptr, 1, 10240, 4, pasts, 1, nullptr, 32, 128);
    expect_error(ptr, windows, ptr, 0, 10240, 4, pasts, 1, out, 32, 128);
    expect_error(ptr, windows, ptr, 1, 0, 4, pasts, 1, out, 32, 128);
    expect_error(ptr, windows, ptr, 1, 10240, 0, pasts, 1, out, 32, 128);
    expect_error(ptr, windows, ptr, 1, 10240, 4, pasts, 0, out, 32, 128);
    expect_error(ptr, windows, ptr, 1, 10240, 4, pasts,
                 instinct::kernel::cuda::kBatchKernelMax + 1, out, 32, 128);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch(
              ptr, windows, ptr, 2, 10240, 4, pasts, 1, out, 32, 128, 1e-6f) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch(
              ptr, windows, ptr, 1, 96, 4, pasts, 1, out, 1, 128, 1e-6f) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch(
              ptr, windows, ptr, 1, 10240, 5, pasts, 1, out, 32, 128, 1e-6f) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::conv1d_silu_l2_batch(
              ptr, windows, ptr, 1, 10240, 4, pasts, 1, out, 32, 64, 1e-6f) ==
          Status::Unsupported);
}

void check_conv1d() {
    check_case(3, 10, 4, 2, false, "cuda conv1d wrapped ring");
    check_case(3, 10, 4, 2, true, "cuda conv1d_silu wrapped ring");
    check_case(5, 1000, 3, 1, false, "cuda conv1d multi-block ring reuse");
    check_case(130, 200, 4, 3, true, "cuda conv1d token-parallel strides");
    check_case(1, 7, 2, 0, false, "cuda conv1d single row");
    check_fused();
    check_fused_batch();

    instinct::test::DeviceBuffer device;
    CHECK(device.allocate(64 * sizeof(float)));
    const float* input = static_cast<const float*>(device.data());
    float* window = static_cast<float*>(device.data());
    const float* kernel = static_cast<const float*>(device.data());
    float* out = static_cast<float*>(device.data());
    using instinct::kernel::cuda::Status;
    CHECK(instinct::kernel::cuda::conv1d(nullptr, window, kernel, 1, 8, 4, 0, out) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::conv1d(input, nullptr, kernel, 1, 8, 4, 0, out) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::conv1d(input, window, nullptr, 1, 8, 4, 0, out) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::conv1d(input, window, kernel, 1, 8, 4, 0, nullptr) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::conv1d(input, window, kernel, 0, 8, 4, 0, out) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::conv1d(input, window, kernel, 1, 0, 4, 0, out) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::conv1d(input, window, kernel, 1, 8, 0, 0, out) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::conv1d(input, window, kernel, 1, 8, 4, -1, out) ==
          Status::Error);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA conv1d", check_conv1d); }
