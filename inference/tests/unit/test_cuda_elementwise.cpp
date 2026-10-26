#include "kernel/cuda/elementwise.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <vector>

namespace {
using CudaStatus = instinct::kernel::cuda::Status;
using UnaryFn = float (*)(float);
using CudaUnaryFn = CudaStatus (*)(const float*, int, float*);
using BinaryFn = void (*)(const float*, const float*, int, float*);
using CudaBinaryFn = CudaStatus (*)(const float*, const float*, int, float*);

constexpr int kSize = 1000;

void check_unary(const char* name, UnaryFn reference, CudaUnaryFn cuda_op) {
    std::vector<float> values = instinct::test::pattern(kSize, 5, 7, 13);
    const float extras[] = {-30.0f, -1.0f, 0.0f, 1.0f, 20.0f, 21.0f, 25.0f};
    values.insert(values.end(), extras, extras + sizeof(extras) / sizeof(extras[0]));
    const int size = static_cast<int>(values.size());
    std::vector<float> expected(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) expected[i] = reference(values[i]);

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = values.size() * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_x.upload(values.data(), bytes));
    const float* x = static_cast<const float*>(device_x.data());
    float* out = static_cast<float*>(device_out.data());
    CHECK(cuda_op(x, size, out) == CudaStatus::Ok);
    std::vector<float> actual(values.size());
    CHECK(device_out.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name, 1e-6, 1e-6);

    // In-place operation uses the untouched input buffer.
    CHECK(cuda_op(x, size, static_cast<float*>(device_x.data())) == CudaStatus::Ok);
    CHECK(device_x.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name, 1e-6, 1e-6);

    CHECK(cuda_op(nullptr, size, out) == CudaStatus::Error);
    CHECK(cuda_op(x, size, nullptr) == CudaStatus::Error);
    CHECK(cuda_op(x, 0, out) == CudaStatus::Error);
}

void check_binary(const char* name, BinaryFn reference, CudaBinaryFn cuda_op,
                  bool alias_second) {
    const std::vector<float> a = instinct::test::pattern(kSize, 3, 5, 17);
    const std::vector<float> b = instinct::test::pattern(kSize, 7, 2, 19);
    std::vector<float> expected(a.size());
    reference(a.data(), b.data(), kSize, expected.data());

    instinct::test::DeviceBuffer device_a;
    instinct::test::DeviceBuffer device_b;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = a.size() * sizeof(float);
    CHECK(device_a.allocate(bytes));
    CHECK(device_b.allocate(bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_a.upload(a.data(), bytes));
    CHECK(device_b.upload(b.data(), bytes));
    const float* a_ptr = static_cast<const float*>(device_a.data());
    const float* b_ptr = static_cast<const float*>(device_b.data());
    float* out = static_cast<float*>(device_out.data());
    CHECK(cuda_op(a_ptr, b_ptr, kSize, out) == CudaStatus::Ok);
    std::vector<float> actual(a.size());
    CHECK(device_out.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name, 1e-6, 1e-6);

    // `out` may alias either input.
    CHECK(cuda_op(a_ptr, b_ptr, kSize,
                  static_cast<float*>(alias_second ? device_b.data() : device_a.data())) ==
          CudaStatus::Ok);
    CHECK((alias_second ? device_b : device_a).download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name, 1e-6, 1e-6);

    CHECK(cuda_op(nullptr, b_ptr, kSize, out) == CudaStatus::Error);
    CHECK(cuda_op(a_ptr, nullptr, kSize, out) == CudaStatus::Error);
    CHECK(cuda_op(a_ptr, b_ptr, kSize, nullptr) == CudaStatus::Error);
    CHECK(cuda_op(a_ptr, b_ptr, 0, out) == CudaStatus::Error);
}

void check_elementwise() {
    check_unary("cuda sigmoid", instinct::kernel::sigmoid,
                instinct::kernel::cuda::sigmoid);
    check_unary("cuda silu", instinct::kernel::silu, instinct::kernel::cuda::silu);
    check_unary("cuda softplus", instinct::kernel::softplus,
                instinct::kernel::cuda::softplus);
    check_binary("cuda mul", instinct::kernel::mul, instinct::kernel::cuda::mul, true);
    check_binary("cuda residual_add", instinct::kernel::residual_add,
                 instinct::kernel::cuda::residual_add, false);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA elementwise", check_elementwise);
}
