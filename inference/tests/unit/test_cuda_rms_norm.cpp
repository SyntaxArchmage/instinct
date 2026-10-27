#include "kernel/cuda/rms_norm.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <vector>

namespace {
void check_case(int rows, int size, int in_stride, const char* name) {
    constexpr float kEps = 1e-6f;
    const std::vector<float> x = instinct::test::pattern(
        static_cast<std::size_t>(rows) * in_stride);
    std::vector<float> weight(size);
    for (int i = 0; i < size; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    std::vector<float> expected(static_cast<std::size_t>(rows) * size);
    for (int row = 0; row < rows; ++row) {
        instinct::kernel::rms_norm(
            x.data() + static_cast<std::size_t>(row) * in_stride, weight.data(), size,
            kEps, expected.data() + static_cast<std::size_t>(row) * size);
    }

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_out;
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t out_bytes = expected.size() * sizeof(float);
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_weight.allocate(weight.size() * sizeof(float)));
    CHECK(device_out.allocate(out_bytes));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size() * sizeof(float)));
    CHECK(instinct::kernel::cuda::rms_norm_strided(
              static_cast<const float*>(device_x.data()),
              static_cast<const float*>(device_weight.data()), rows, size, in_stride,
              size, kEps, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(expected.size());
    CHECK(device_out.download(actual.data(), out_bytes));
    instinct::test::expect_close(actual, expected, name);

    if (in_stride == size) {
        CHECK(device_x.upload(x.data(), x_bytes));
        CHECK(instinct::kernel::cuda::rms_norm(
                  static_cast<const float*>(device_x.data()),
                  static_cast<const float*>(device_weight.data()), rows, size, kEps,
                  static_cast<float*>(device_x.data())) ==
              instinct::kernel::cuda::Status::Ok);
        CHECK(device_x.download(actual.data(), out_bytes));
        instinct::test::expect_close(actual, expected, name);
    }
}

void check_rms_norm() {
    check_case(7, 1000, 1000, "cuda rms_norm");
    check_case(3, 8, 16, "cuda rms_norm strided");
    check_case(3, 2048, 2048, "cuda rms_norm 2048");
    check_case(2, 5120, 5200, "cuda rms_norm 5120 strided");

    instinct::test::DeviceBuffer device;
    CHECK(device.allocate(64 * sizeof(float)));
    const float* pointer = static_cast<const float*>(device.data());
    float* out = static_cast<float*>(device.data());
    using instinct::kernel::cuda::Status;
    CHECK(instinct::kernel::cuda::rms_norm_strided(nullptr, pointer, 3, 8, 16, 8,
                                                   1e-6f, out) == Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_strided(pointer, nullptr, 3, 8, 16, 8,
                                                   1e-6f, out) == Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_strided(pointer, pointer, 3, 8, 16, 8,
                                                   1e-6f, nullptr) == Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_strided(pointer, pointer, 0, 8, 16, 8,
                                                   1e-6f, out) == Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_strided(pointer, pointer, 3, 0, 16, 8,
                                                   1e-6f, out) == Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_strided(pointer, pointer, 3, 8, 7, 8,
                                                   1e-6f, out) == Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_strided(pointer, pointer, 3, 8, 16, 7,
                                                   1e-6f, out) == Status::Error);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA rms_norm", check_rms_norm); }
