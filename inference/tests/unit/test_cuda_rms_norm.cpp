#include "kernel/cuda/rms_norm.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <cstdint>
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

void check_silu_case(int rows, int size, const char* name) {
    constexpr float kEps = 1e-6f;
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(rows) * size);
    const std::vector<float> gate =
        instinct::test::pattern(static_cast<std::size_t>(rows) * size, 3, 5, 17);
    std::vector<float> weight(size);
    for (int i = 0; i < size; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    std::vector<float> expected(x.size());
    std::vector<float> normalized(size);
    for (int row = 0; row < rows; ++row) {
        instinct::kernel::rms_norm(
            x.data() + static_cast<std::size_t>(row) * size, weight.data(), size,
            kEps, normalized.data());
        for (int i = 0; i < size; ++i) {
            const std::size_t index = static_cast<std::size_t>(row) * size + i;
            expected[index] =
                normalized[i] * instinct::kernel::silu(gate[index]);
        }
    }

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = x.size() * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_weight.allocate(weight.size() * sizeof(float)));
    CHECK(device_gate.allocate(bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(device_weight.upload(weight.data(), weight.size() * sizeof(float)));
    CHECK(device_gate.upload(gate.data(), bytes));
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul(
              static_cast<const float*>(device_x.data()),
              static_cast<const float*>(device_weight.data()),
              static_cast<const float*>(device_gate.data()), rows, size, kEps,
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(expected.size());
    CHECK(device_out.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name);

    // out may alias gate.
    CHECK(device_gate.upload(gate.data(), bytes));
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul(
              static_cast<const float*>(device_x.data()),
              static_cast<const float*>(device_weight.data()),
              static_cast<const float*>(device_gate.data()), rows, size, kEps,
              static_cast<float*>(device_gate.data())) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(device_gate.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name);
}

// The q8-filling variant must write the plain epilogue's f32 row bitwise: it
// is the same lane-path arithmetic with the fill riding on the value it just
// computed, so only the workspace output is new.
void check_silu_mul_q8_case(int rows, int size, const char* name) {
    constexpr float kEps = 1e-6f;
    const std::size_t elements = static_cast<std::size_t>(rows) * size;
    const std::vector<float> x = instinct::test::pattern(elements);
    const std::vector<float> gate = instinct::test::pattern(elements, 3, 5, 17);
    std::vector<float> weight(size);
    for (int i = 0; i < size; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_plain;
    instinct::test::DeviceBuffer device_fused;
    const std::size_t bytes = elements * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_weight.allocate(weight.size() * sizeof(float)));
    CHECK(device_gate.allocate(bytes));
    CHECK(device_plain.allocate(bytes));
    CHECK(device_fused.allocate(bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(device_weight.upload(weight.data(), weight.size() * sizeof(float)));
    CHECK(device_gate.upload(gate.data(), bytes));
    const float* x_ptr = static_cast<const float*>(device_x.data());
    const float* weight_ptr = static_cast<const float*>(device_weight.data());
    const float* gate_ptr = static_cast<const float*>(device_gate.data());
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul(
              x_ptr, weight_ptr, gate_ptr, rows, size, kEps,
              static_cast<float*>(device_plain.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, gate_ptr, rows, size, kEps,
              static_cast<float*>(device_fused.data()), &generation) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(generation != 0);
    std::vector<float> plain(elements);
    std::vector<float> fused(elements);
    CHECK(device_plain.download(plain.data(), bytes));
    CHECK(device_fused.download(fused.data(), bytes));
    std::printf("rms_norm_silu_mul_q8 (rows %d, size %d %s): f32 row=%s\n", rows,
                size, name, plain == fused ? "bitwise" : "DIFF");
    CHECK(plain == fused);

    // Only whole 32-value blocks within the one-value-per-lane launch are
    // covered; every other shape is rejected before a launch.
    std::uint64_t rejected = 0;
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, gate_ptr, rows, size + 4, kEps,
              static_cast<float*>(device_fused.data()), &rejected) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, gate_ptr, rows, 2048, kEps,
              static_cast<float*>(device_fused.data()), &rejected) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, gate_ptr, 0, size, kEps,
              static_cast<float*>(device_fused.data()), &rejected) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, gate_ptr, rows, size, kEps,
              static_cast<float*>(device_fused.data()), nullptr) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(rejected == 0);
}

void check_rms_norm() {
    check_case(7, 1000, 1000, "cuda rms_norm");
    check_case(3, 8, 16, "cuda rms_norm strided");
    check_case(3, 2048, 2048, "cuda rms_norm 2048");
    check_case(2, 5120, 5200, "cuda rms_norm 5120 strided");
    check_silu_case(3, 1000, "cuda rms_norm silu_mul");
    check_silu_case(2, 2048, "cuda rms_norm silu_mul wide");
    // The deployed GDN gate-norm shape (48 head rows of 128) and a second
    // supported width; both must keep the plain epilogue's f32 row.
    check_silu_mul_q8_case(48, 128, "deployed");
    check_silu_mul_q8_case(3, 256, "multi-row");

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
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul(pointer, pointer, nullptr, 3, 8,
                                                    1e-6f, out) == Status::Error);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA rms_norm", check_rms_norm); }
