#include "kernel/cuda/elementwise.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

void check_sigmoid_mul() {
    constexpr int rows = 5;
    constexpr int size = 1000;
    constexpr int gate_stride = 1013;
    const std::vector<float> value =
        instinct::test::pattern(rows * size, 3, 5, 17);
    const std::vector<float> gate =
        instinct::test::pattern(rows * gate_stride, 7, 2, 19);
    std::vector<float> expected(value.size());
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < size; ++i) {
            const int index = row * size + i;
            expected[index] =
                value[index] * instinct::kernel::sigmoid(gate[row * gate_stride + i]);
        }
    }

    instinct::test::DeviceBuffer device_value;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_out;
    const std::size_t value_bytes = value.size() * sizeof(float);
    const std::size_t gate_bytes = gate.size() * sizeof(float);
    CHECK(device_value.allocate(value_bytes));
    CHECK(device_gate.allocate(gate_bytes));
    CHECK(device_out.allocate(value_bytes));
    CHECK(device_value.upload(value.data(), value_bytes));
    CHECK(device_gate.upload(gate.data(), gate_bytes));
    const float* value_ptr = static_cast<const float*>(device_value.data());
    const float* gate_ptr = static_cast<const float*>(device_gate.data());
    float* out_ptr = static_cast<float*>(device_out.data());
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided(
              value_ptr, gate_ptr, rows, size, gate_stride, out_ptr) == CudaStatus::Ok);
    std::vector<float> actual(value.size());
    CHECK(device_out.download(actual.data(), value_bytes));
    instinct::test::expect_close(actual, expected, "cuda sigmoid_mul_strided", 1e-6,
                                 1e-6);

    CHECK(instinct::kernel::cuda::sigmoid_mul_strided(
              value_ptr, gate_ptr, rows, size, gate_stride,
              static_cast<float*>(device_value.data())) == CudaStatus::Ok);
    CHECK(device_value.download(actual.data(), value_bytes));
    instinct::test::expect_close(actual, expected, "cuda sigmoid_mul_strided alias",
                                 1e-6, 1e-6);

    CHECK(instinct::kernel::cuda::sigmoid_mul_strided(nullptr, gate_ptr, rows, size,
                                                      gate_stride, out_ptr) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided(value_ptr, nullptr, rows, size,
                                                      gate_stride, out_ptr) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided(value_ptr, gate_ptr, rows, size,
                                                      gate_stride, nullptr) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided(value_ptr, gate_ptr, 0, size,
                                                      gate_stride, out_ptr) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided(value_ptr, gate_ptr, rows, size,
                                                      size - 1, out_ptr) ==
          CudaStatus::Error);
}

// The decode-width gate (48 head rows of 128, the attention's deployed attn
// row) can also fill the q8 workspace. Its f32 rows must stay byte for byte the
// plain gate's output, whether or not out aliases value; only shapes where a
// warp is exactly one 32-value block are covered. The workspace itself is
// pinned against the q8 reference in the linear test, which owns that helper.
void check_sigmoid_mul_q8() {
    constexpr int rows = 48;
    constexpr int size = 128;
    constexpr int gate_stride = 2 * size;
    const std::vector<float> value =
        instinct::test::pattern(rows * size, 3, 5, 17);
    const std::vector<float> gate =
        instinct::test::pattern(rows * gate_stride, 7, 2, 19);
    instinct::test::DeviceBuffer device_value;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_plain;
    const std::size_t value_bytes = value.size() * sizeof(float);
    const std::size_t gate_bytes = gate.size() * sizeof(float);
    CHECK(device_value.allocate(value_bytes));
    CHECK(device_gate.allocate(gate_bytes));
    CHECK(device_plain.allocate(value_bytes));
    CHECK(device_value.upload(value.data(), value_bytes));
    CHECK(device_gate.upload(gate.data(), gate_bytes));
    const float* value_ptr = static_cast<const float*>(device_value.data());
    const float* gate_ptr = static_cast<const float*>(device_gate.data());
    float* plain_ptr = static_cast<float*>(device_plain.data());

    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8_supported(rows, size,
                                                                  gate_stride));
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided(
              value_ptr, gate_ptr, rows, size, gate_stride, plain_ptr) ==
          CudaStatus::Ok);
    // The production call aliases value and out (attn is gated in place).
    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              value_ptr, gate_ptr, rows, size, gate_stride,
              static_cast<float*>(device_value.data()), &generation) ==
          CudaStatus::Ok);
    CHECK(generation != 0);
    std::vector<float> plain(value.size());
    std::vector<float> fused(value.size());
    CHECK(device_plain.download(plain.data(), value_bytes));
    CHECK(device_value.download(fused.data(), value_bytes));
    const bool bitwise = std::memcmp(plain.data(), fused.data(), value_bytes) == 0;
    std::printf("sigmoid_mul_strided_q8 f32 rows (48x128): %s\n",
                bitwise ? "bitwise" : "DIFF");
    CHECK(bitwise);

    // Whole 32-value blocks and a full gate row are required.
    CHECK(!instinct::kernel::cuda::sigmoid_mul_strided_q8_supported(rows, 100, 100));
    CHECK(!instinct::kernel::cuda::sigmoid_mul_strided_q8_supported(0, size,
                                                                   gate_stride));
    CHECK(!instinct::kernel::cuda::sigmoid_mul_strided_q8_supported(rows, size,
                                                                   size - 1));
    std::uint64_t rejected = 0;
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              value_ptr, gate_ptr, rows, 100, 100, plain_ptr, &rejected) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              value_ptr, gate_ptr, rows, size, size - 1, plain_ptr, &rejected) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              value_ptr, gate_ptr, 0, size, gate_stride, plain_ptr, &rejected) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              nullptr, gate_ptr, rows, size, gate_stride, plain_ptr, &rejected) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              value_ptr, nullptr, rows, size, gate_stride, plain_ptr, &rejected) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              value_ptr, gate_ptr, rows, size, gate_stride, nullptr, &rejected) ==
          CudaStatus::Error);
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              value_ptr, gate_ptr, rows, size, gate_stride, plain_ptr, nullptr) ==
          CudaStatus::Error);
    CHECK(rejected == 0);
}

void check_softplus_affine() {
    constexpr int rows = 5;
    constexpr int cols = 7;
    const std::vector<float> x = instinct::test::pattern(rows * cols, 3, 5, 17);
    const std::vector<float> bias = instinct::test::pattern(cols, 7, 2, 19);
    const std::vector<float> scale = instinct::test::pattern(cols, 5, 1, 23);
    std::vector<float> expected(x.size());
    for (int row = 0; row < rows; ++row) {
        for (int col = 0; col < cols; ++col) {
            const int index = row * cols + col;
            expected[index] =
                instinct::kernel::softplus(x[index] + bias[col]) * scale[col];
        }
    }

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_bias;
    instinct::test::DeviceBuffer device_scale;
    instinct::test::DeviceBuffer device_out;
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t col_bytes = cols * sizeof(float);
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_bias.allocate(col_bytes));
    CHECK(device_scale.allocate(col_bytes));
    CHECK(device_out.allocate(x_bytes));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(device_bias.upload(bias.data(), col_bytes));
    CHECK(device_scale.upload(scale.data(), col_bytes));
    const float* x_ptr = static_cast<const float*>(device_x.data());
    const float* bias_ptr = static_cast<const float*>(device_bias.data());
    const float* scale_ptr = static_cast<const float*>(device_scale.data());
    float* out_ptr = static_cast<float*>(device_out.data());
    CHECK(instinct::kernel::cuda::softplus_affine(x_ptr, bias_ptr, scale_ptr, rows,
                                                  cols, out_ptr) == CudaStatus::Ok);
    std::vector<float> actual(x.size());
    CHECK(device_out.download(actual.data(), x_bytes));
    instinct::test::expect_close(actual, expected, "cuda softplus_affine", 1e-6, 1e-6);

    CHECK(instinct::kernel::cuda::softplus_affine(
              x_ptr, bias_ptr, scale_ptr, rows, cols,
              static_cast<float*>(device_x.data())) == CudaStatus::Ok);
    CHECK(device_x.download(actual.data(), x_bytes));
    instinct::test::expect_close(actual, expected, "cuda softplus_affine alias", 1e-6,
                                 1e-6);

    CHECK(instinct::kernel::cuda::softplus_affine(nullptr, bias_ptr, scale_ptr, rows,
                                                  cols, out_ptr) == CudaStatus::Error);
    CHECK(instinct::kernel::cuda::softplus_affine(x_ptr, nullptr, scale_ptr, rows, cols,
                                                  out_ptr) == CudaStatus::Error);
    CHECK(instinct::kernel::cuda::softplus_affine(x_ptr, bias_ptr, nullptr, rows, cols,
                                                  out_ptr) == CudaStatus::Error);
    CHECK(instinct::kernel::cuda::softplus_affine(x_ptr, bias_ptr, scale_ptr, 0, cols,
                                                  out_ptr) == CudaStatus::Error);
    CHECK(instinct::kernel::cuda::softplus_affine(x_ptr, bias_ptr, scale_ptr, rows, 0,
                                                  out_ptr) == CudaStatus::Error);
    CHECK(instinct::kernel::cuda::softplus_affine(x_ptr, bias_ptr, scale_ptr, rows,
                                                  cols, nullptr) == CudaStatus::Error);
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
    const auto silu_mul_reference = [](const float* value, const float* gate, int size,
                                       float* out) {
        for (int i = 0; i < size; ++i) {
            out[i] = value[i] * instinct::kernel::silu(gate[i]);
        }
    };
    check_binary("cuda silu_mul", silu_mul_reference,
                 instinct::kernel::cuda::silu_mul, false);
    check_binary("cuda silu_mul gate alias", silu_mul_reference,
                 instinct::kernel::cuda::silu_mul, true);
    check_sigmoid_mul();
    check_sigmoid_mul_q8();
    check_softplus_affine();
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA elementwise", check_elementwise);
}
