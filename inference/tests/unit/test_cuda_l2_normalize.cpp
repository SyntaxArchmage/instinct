#include "kernel/cuda/l2_normalize.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <vector>

namespace {
void check_case(int rows, int groups, int dim, int padding, const char* name) {
    const int stride = groups * dim + padding;
    std::vector<float> values = instinct::test::pattern(
        static_cast<std::size_t>(rows) * stride, 5, 7, 13);
    std::vector<float> expected = values;
    for (int row = 0; row < rows; ++row) {
        instinct::kernel::l2_normalize_heads(
            expected.data() + static_cast<std::size_t>(row) * stride, groups, dim,
            1e-6f);
    }

    instinct::test::DeviceBuffer device;
    const std::size_t bytes = values.size() * sizeof(float);
    CHECK(device.allocate(bytes));
    CHECK(device.upload(values.data(), bytes));
    CHECK(instinct::kernel::cuda::l2_normalize_heads(
              static_cast<float*>(device.data()), rows, groups, dim, stride, 1e-6f) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(values.size());
    CHECK(device.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name, 1e-6, 1e-6);
}

void check_l2_normalize() {
    check_case(3, 5, 128, 7, "cuda l2_normalize_heads padded rows");
    check_case(2, 3, 37, 0, "cuda l2_normalize_heads partial warp");
    check_case(2, 2, 300, 0, "cuda l2_normalize_heads strided row");

    instinct::test::DeviceBuffer device;
    CHECK(device.allocate(32 * sizeof(float)));
    float* values = static_cast<float*>(device.data());
    using instinct::kernel::cuda::Status;
    CHECK(instinct::kernel::cuda::l2_normalize_heads(nullptr, 1, 1, 32, 32, 1e-6f) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::l2_normalize_heads(values, 0, 1, 32, 32, 1e-6f) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::l2_normalize_heads(values, 1, 0, 32, 32, 1e-6f) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::l2_normalize_heads(values, 1, 1, 0, 32, 1e-6f) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::l2_normalize_heads(values, 1, 1, 32, 0, 1e-6f) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::l2_normalize_heads(values, 1, 2, 32, 63, 1e-6f) ==
          Status::Error);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA l2_normalize_heads", check_l2_normalize);
}
