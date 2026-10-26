#include "kernel/cuda/rms_norm.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <vector>

namespace {
void check_rms_norm() {
    constexpr int rows = 7;
    constexpr int size = 1000;
    constexpr float kEps = 1e-6f;
    const std::vector<float> x = instinct::test::pattern(
        static_cast<std::size_t>(rows) * size);
    std::vector<float> weight(size);
    for (int i = 0; i < size; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    std::vector<float> expected(x.size());
    for (int row = 0; row < rows; ++row) {
        instinct::kernel::rms_norm(
            x.data() + static_cast<std::size_t>(row) * size, weight.data(), size, kEps,
            expected.data() + static_cast<std::size_t>(row) * size);
    }

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = x.size() * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_weight.allocate(weight.size() * sizeof(float)));
    CHECK(device_out.allocate(bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(device_weight.upload(weight.data(), weight.size() * sizeof(float)));
    CHECK(instinct::kernel::cuda::rms_norm(
        static_cast<const float*>(device_x.data()),
        static_cast<const float*>(device_weight.data()), rows, size, kEps,
        static_cast<float*>(device_out.data())) == instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(x.size());
    CHECK(device_out.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, "cuda rms_norm");

    CHECK(instinct::kernel::cuda::rms_norm(
        nullptr, static_cast<const float*>(device_weight.data()), rows, size, kEps,
        static_cast<float*>(device_out.data())) == instinct::kernel::cuda::Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm(
        static_cast<const float*>(device_x.data()),
        static_cast<const float*>(device_weight.data()), 0, size, kEps,
        static_cast<float*>(device_out.data())) == instinct::kernel::cuda::Status::Error);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA rms_norm", check_rms_norm); }
