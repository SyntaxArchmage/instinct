#include "kernel/cuda/conv1d.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <algorithm>
#include <cstddef>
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

void check_conv1d() {
    check_case(3, 10, 4, 2, false, "cuda conv1d wrapped ring");
    check_case(3, 10, 4, 2, true, "cuda conv1d_silu wrapped ring");
    check_case(5, 1000, 3, 1, false, "cuda conv1d multi-block ring reuse");
    check_case(130, 200, 4, 3, true, "cuda conv1d token-parallel strides");
    check_case(1, 7, 2, 0, false, "cuda conv1d single row");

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
