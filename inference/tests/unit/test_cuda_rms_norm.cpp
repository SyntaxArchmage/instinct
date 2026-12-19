#include "kernel/cuda/rms_norm.h"

#include "cuda_fixture.h"
#include "kernel/cuda/q8_workspace.cuh"
#include "kernel/ops.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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

// The pre-norm's caller-owned f16 tile: the quantizing pass also writes the f16
// form of the values it quantizes, in canonical row-major order, and the tile
// must be bitwise with the q8 -> f16 staging the routed pair does from the q8
// workspace (`__float2half(scale * int8)` per value). The deployed prefill call
// drops the q8 fill (the pair was its only consumer) and requests only the
// tile; that mode must write the same bytes, and an all-NaN block must keep the
// quantizer's scale-0, all-zero result instead of a NaN scale.
void check_q4_tile_case(int rows, int size, bool nan_block, const char* name) {
    constexpr float kEps = 1e-5f;
    constexpr int kBlock = instinct::kernel::cuda::kQ8BlockValues;
    const std::size_t elements = static_cast<std::size_t>(rows) * size;
    const std::vector<float> x = instinct::test::pattern(elements, 9, 4, 17);
    std::vector<float> weight(size);
    for (int i = 0; i < size; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    const int nan_at = size / kBlock / 2;
    if (nan_block) {
        // NaN in the norm weight puts NaN in exactly one 32-value block of
        // every normalized row; the row scale itself stays finite.
        for (int i = 0; i < kBlock; ++i) {
            weight[nan_at * kBlock + i] =
                std::numeric_limits<float>::quiet_NaN();
        }
    }

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_out_fill;
    instinct::test::DeviceBuffer device_out_tile;
    instinct::test::DeviceBuffer device_tile_fill;
    instinct::test::DeviceBuffer device_tile_only;
    const std::size_t x_bytes = elements * sizeof(float);
    const std::size_t tile_bytes = elements * sizeof(std::uint16_t);
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_weight.allocate(weight.size() * sizeof(float)));
    CHECK(device_out_fill.allocate(x_bytes));
    CHECK(device_out_tile.allocate(x_bytes));
    CHECK(device_tile_fill.allocate(tile_bytes));
    CHECK(device_tile_only.allocate(tile_bytes));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size() * sizeof(float)));
    const float* x_ptr = static_cast<const float*>(device_x.data());
    const float* weight_ptr = static_cast<const float*>(device_weight.data());

    using instinct::kernel::cuda::F16Activation;
    using instinct::kernel::cuda::Q4Activation;
    using instinct::kernel::cuda::Status;
    Q4Activation activation;
    F16Activation tile_fill;
    tile_fill.data = device_tile_fill.data();
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              x_ptr, weight_ptr, rows, size, kEps,
              static_cast<float*>(device_out_fill.data()), &activation,
              &tile_fill) == Status::Ok);
    CHECK(tile_fill.seq == rows);
    CHECK(tile_fill.in_dim == size);
    CHECK(tile_fill.data == device_tile_fill.data());
    F16Activation tile_only;
    tile_only.data = device_tile_only.data();
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              x_ptr, weight_ptr, rows, size, kEps,
              static_cast<float*>(device_out_tile.data()), nullptr,
              &tile_only) == Status::Ok);
    CHECK(tile_only.seq == rows);
    CHECK(tile_only.in_dim == size);

    // The f32 row is the same pass either way.
    std::vector<float> out_fill(elements);
    std::vector<float> out_tile(elements);
    CHECK(device_out_fill.download(out_fill.data(), x_bytes));
    CHECK(device_out_tile.download(out_tile.data(), x_bytes));
    const bool row_bitwise = std::memcmp(out_fill.data(), out_tile.data(),
                                         x_bytes) == 0;

    // The q8 workspace the fill left behind is the staging reference: the pair
    // dequantizes each block with its scale and writes f16 in canonical order.
    const std::size_t blocks = elements / kBlock;
    std::vector<std::int8_t> q8(elements);
    std::vector<float> scales(blocks);
    instinct::test::check_cuda(
        cudaMemcpy(q8.data(), instinct::kernel::cuda::q8_workspace.values,
                   elements * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
        "cudaMemcpy q8 values");
    instinct::test::check_cuda(
        cudaMemcpy(scales.data(), instinct::kernel::cuda::q8_workspace.scales,
                   blocks * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy q8 scales");
    std::vector<std::uint16_t> expected(elements);
    for (std::size_t block = 0; block < blocks; ++block) {
        for (int j = 0; j < kBlock; ++j) {
            const int offset = instinct::kernel::cuda::q8_group_offset(j >> 2) +
                               (j & 3);
            const std::int8_t value = q8[block * kBlock + offset];
            const __half converted =
                __float2half(scales[block] * static_cast<float>(value));
            std::memcpy(&expected[block * kBlock + j], &converted,
                        sizeof(std::uint16_t));
        }
    }

    std::vector<std::uint16_t> filled(elements);
    std::vector<std::uint16_t> only(elements);
    CHECK(device_tile_fill.download(filled.data(), tile_bytes));
    CHECK(device_tile_only.download(only.data(), tile_bytes));
    const bool tile_bitwise = std::memcmp(filled.data(), expected.data(),
                                          tile_bytes) == 0;
    const bool tile_only_bitwise =
        std::memcmp(only.data(), expected.data(), tile_bytes) == 0;
    const bool tiles_match =
        std::memcmp(filled.data(), only.data(), tile_bytes) == 0;
    std::printf(
        "rms_norm_q4 tile %-12s rows %d size %d: f32 row=%s fill=%s "
        "tile-only=%s\n",
        name, rows, size, row_bitwise ? "bitwise" : "DIFF",
        tile_bitwise ? "bitwise" : "DIFF",
        tile_only_bitwise ? "bitwise" : "DIFF");
    CHECK(row_bitwise);
    CHECK(tile_bitwise);
    CHECK(tile_only_bitwise);
    CHECK(tiles_match);
    if (nan_block) {
        // The q8 fill already asserted the scale-0 contract; here the tile must
        // be the all-zero f16 block the pair would stage from it.
        bool zero_block = true;
        for (int j = 0; j < kBlock; ++j) {
            zero_block = zero_block && filled[nan_at * kBlock + j] == 0;
        }
        CHECK(scales[nan_at] == 0.0f);
        CHECK(zero_block);
        std::printf("rms_norm_q4 tile NaN block: scale 0, all-zero tile\n");
    }
}

// The prefill-width q8 fill splits each >1-row, 1024-multiple row across
// eight 512-thread blocks for rows <= 8 and two for wider rows. Either split's
// scale replay and part-unit split must write the same f32 row, q8 bytes,
// scales and f16 tile as the one-row split producer does row by row.
void check_q4_two_block_bitwise() {
    constexpr int kSize = 5120;
    constexpr float kEps = 1e-5f;
    constexpr int kBlock = instinct::kernel::cuda::kQ8BlockValues;
    for (const int kRows : {2, 3, 4, 8, 16, 32, 128}) {
    const std::size_t elements = static_cast<std::size_t>(kRows) * kSize;
    const std::size_t row_blocks = kSize / kBlock;
    const std::vector<float> x = instinct::test::pattern(elements, 9, 4, 17);
    std::vector<float> weight(kSize);
    for (int i = 0; i < kSize; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_out_full;
    instinct::test::DeviceBuffer device_out_row;
    instinct::test::DeviceBuffer device_tile_full;
    instinct::test::DeviceBuffer device_tile_row;
    const std::size_t x_bytes = elements * sizeof(float);
    const std::size_t tile_bytes = elements * sizeof(std::uint16_t);
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_weight.allocate(weight.size() * sizeof(float)));
    CHECK(device_out_full.allocate(x_bytes));
    CHECK(device_out_row.allocate(kSize * sizeof(float)));
    CHECK(device_tile_full.allocate(tile_bytes));
    CHECK(device_tile_row.allocate(kSize * sizeof(std::uint16_t)));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size() * sizeof(float)));
    const float* x_ptr = static_cast<const float*>(device_x.data());
    const float* weight_ptr = static_cast<const float*>(device_weight.data());
    using instinct::kernel::cuda::F16Activation;
    using instinct::kernel::cuda::Q4Activation;
    using instinct::kernel::cuda::Status;
    Q4Activation full_activation;
    F16Activation full_tile;
    full_tile.data = device_tile_full.data();
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              x_ptr, weight_ptr, kRows, kSize, kEps,
              static_cast<float*>(device_out_full.data()), &full_activation,
              &full_tile) == Status::Ok);
    std::vector<float> out_full(elements);
    std::vector<std::uint16_t> tile_full(elements);
    std::vector<std::int8_t> q8_full(elements);
    std::vector<float> scales_full(static_cast<std::size_t>(kRows) * row_blocks);
    CHECK(device_out_full.download(out_full.data(), x_bytes));
    CHECK(device_tile_full.download(tile_full.data(), tile_bytes));
    instinct::test::check_cuda(
        cudaMemcpy(q8_full.data(), instinct::kernel::cuda::q8_workspace.values,
                   elements * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
        "cudaMemcpy q8 full");
    instinct::test::check_cuda(
        cudaMemcpy(scales_full.data(), instinct::kernel::cuda::q8_workspace.scales,
                   scales_full.size() * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy scales full");
    bool row_ok = true;
    bool q8_ok = true;
    bool scales_ok = true;
    bool tile_ok = true;
    std::vector<float> out_row(kSize);
    std::vector<std::int8_t> q8_row(kSize);
    std::vector<float> scales_row(row_blocks);
    std::vector<std::uint16_t> tile_row(kSize);
    for (int row = 0; row < kRows; ++row) {
        Q4Activation row_activation;
        F16Activation row_tile;
        row_tile.data = device_tile_row.data();
        CHECK(instinct::kernel::cuda::rms_norm_q4(
                  x_ptr + static_cast<std::size_t>(row) * kSize, weight_ptr, 1,
                  kSize, kEps, static_cast<float*>(device_out_row.data()),
                  &row_activation, &row_tile) == Status::Ok);
        CHECK(device_out_row.download(out_row.data(), kSize * sizeof(float)));
        CHECK(device_tile_row.download(tile_row.data(), kSize * sizeof(std::uint16_t)));
        instinct::test::check_cuda(
            cudaMemcpy(q8_row.data(), instinct::kernel::cuda::q8_workspace.values,
                       kSize * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
            "cudaMemcpy q8 row");
        instinct::test::check_cuda(
            cudaMemcpy(scales_row.data(), instinct::kernel::cuda::q8_workspace.scales,
                       row_blocks * sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy scales row");
        row_ok = row_ok &&
                 std::memcmp(out_full.data() + static_cast<std::size_t>(row) * kSize,
                             out_row.data(), kSize * sizeof(float)) == 0;
        q8_ok = q8_ok &&
                std::memcmp(q8_full.data() + static_cast<std::size_t>(row) * kSize,
                            q8_row.data(), kSize * sizeof(std::int8_t)) == 0;
        scales_ok = scales_ok &&
                    std::memcmp(scales_full.data() + static_cast<std::size_t>(row) * row_blocks,
                                scales_row.data(), row_blocks * sizeof(float)) == 0;
        tile_ok = tile_ok &&
                  std::memcmp(tile_full.data() + static_cast<std::size_t>(row) * kSize,
                              tile_row.data(), kSize * sizeof(std::uint16_t)) == 0;
    }
    std::printf("rms_norm_q4 multi-block rows %d size %d: f32 row=%s q8=%s "
                "scales=%s tile=%s\n",
                kRows, kSize, row_ok ? "bitwise" : "DIFF",
                q8_ok ? "bitwise" : "DIFF",
                scales_ok ? "bitwise" : "DIFF", tile_ok ? "bitwise" : "DIFF");
    CHECK(row_ok);
    CHECK(q8_ok);
    CHECK(scales_ok);
    CHECK(tile_ok);
    }
}

// The fused producer's q8 workspace contract for the multi-row GDN ssm-norm
// shapes: the lane-major int8 words, per-block scales and min-term plane must
// match the plain epilogue + q8 quantization, and the f32 row stays bitwise.
struct Q8Reference {
    std::vector<std::int8_t> values;
    std::vector<float> scales;
    std::vector<int> sums;
};

Q8Reference q8_reference(const std::vector<float>& x) {
    Q8Reference reference;
    constexpr int kBlock = instinct::kernel::cuda::kQ8BlockValues;
    const std::size_t blocks = x.size() / kBlock;
    reference.values.resize(x.size());
    reference.scales.resize(blocks);
    reference.sums.resize(blocks);
    for (std::size_t block = 0; block < blocks; ++block) {
        const float* src = x.data() + block * kBlock;
        float max_abs = 0.0f;
        for (int i = 0; i < kBlock; ++i) {
            max_abs = std::max(max_abs, std::fabs(src[i]));
        }
        const float scale = instinct::kernel::cuda::q8_scale(max_abs);
        const float inv = instinct::kernel::cuda::q8_inv_scale(scale);
        reference.scales[block] = scale;
        std::int8_t* dst = reference.values.data() + block * kBlock;
        int sum = 0;
        for (int group = 0; group < kBlock / 4; ++group) {
            const int offset = instinct::kernel::cuda::q8_group_offset(group);
            for (int j = 0; j < 4; ++j) {
                const float value = src[group * 4 + j];
                const std::int8_t packed =
                    std::isnan(value) ? 0
                                      : instinct::kernel::cuda::q8_value(value, inv);
                dst[offset + j] = packed;
                sum += packed;
            }
        }
        reference.sums[block] = sum;
    }
    return reference;
}

void check_silu_mul_q8_workspace_case(int rows, int size, const char* name) {
    constexpr float kEps = 1e-5f;
    constexpr int kBlock = instinct::kernel::cuda::kQ8BlockValues;
    const std::size_t elements = static_cast<std::size_t>(rows) * size;
    const std::size_t blocks = elements / kBlock;
    const std::vector<float> x = instinct::test::pattern(elements, 9, 4, 17);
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
    const bool row_ok = std::memcmp(plain.data(), fused.data(), bytes) == 0;
    const Q8Reference reference = q8_reference(plain);
    std::vector<std::int8_t> values(elements);
    std::vector<float> scales(blocks);
    std::vector<float2> terms(blocks);
    instinct::test::check_cuda(
        cudaMemcpy(values.data(), instinct::kernel::cuda::q8_workspace.values,
                   elements * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
        "cudaMemcpy rms producer q8 values");
    instinct::test::check_cuda(
        cudaMemcpy(scales.data(), instinct::kernel::cuda::q8_workspace.scales,
                   blocks * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy rms producer q8 scales");
    instinct::test::check_cuda(
        cudaMemcpy(terms.data(), instinct::kernel::cuda::q8_workspace.min_terms,
                   blocks * sizeof(float2), cudaMemcpyDeviceToHost),
        "cudaMemcpy rms producer q8 min terms");
    bool terms_ok = true;
    for (std::size_t block = 0; block < blocks; ++block) {
        const float sum = static_cast<float>(reference.sums[block]);
        terms_ok = terms_ok &&
                   std::memcmp(&terms[block].x, &reference.scales[block],
                               sizeof(float)) == 0 &&
                   std::memcmp(&terms[block].y, &sum, sizeof(float)) == 0;
    }
    const bool values_ok =
        std::memcmp(values.data(), reference.values.data(), elements) == 0;
    const bool scales_ok =
        std::memcmp(scales.data(), reference.scales.data(),
                    blocks * sizeof(float)) == 0;
    std::printf("rms_norm_silu_mul_q8 workspace (rows %d, size %d %s): "
                "f32=%s q8=%s scales=%s terms=%s\n",
                rows, size, name, row_ok ? "bitwise" : "DIFF",
                values_ok ? "bitwise" : "DIFF", scales_ok ? "bitwise" : "DIFF",
                terms_ok ? "bitwise" : "DIFF");
    CHECK(row_ok);
    CHECK(values_ok);
    CHECK(scales_ok);
    CHECK(terms_ok);
}

// The packed prefill f16 producer (rows>=1024, size128) must keep the same
// f32 rows and f16 tile as the one-row q8 producer; it also hoists its weight
// load before the reduction barrier.
void check_silu_mul_f16_packed_case(int rows, int size, const char* name) {
    constexpr float kEps = 1e-5f;
    constexpr int kBlock = instinct::kernel::cuda::kQ8BlockValues;
    const std::size_t elements = static_cast<std::size_t>(rows) * size;
    const std::size_t blocks = elements / kBlock;
    const std::vector<float> x = instinct::test::pattern(elements, 9, 4, 17);
    const std::vector<float> gate = instinct::test::pattern(elements, 3, 5, 17);
    std::vector<float> weight(size);
    for (int i = 0; i < size; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_out_q8;
    instinct::test::DeviceBuffer device_out_f16;
    instinct::test::DeviceBuffer device_tile;
    const std::size_t bytes = elements * sizeof(float);
    const std::size_t tile_bytes = elements * sizeof(std::uint16_t);
    CHECK(device_x.allocate(bytes));
    CHECK(device_weight.allocate(weight.size() * sizeof(float)));
    CHECK(device_gate.allocate(bytes));
    CHECK(device_out_q8.allocate(bytes));
    CHECK(device_out_f16.allocate(bytes));
    CHECK(device_tile.allocate(tile_bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(device_weight.upload(weight.data(), weight.size() * sizeof(float)));
    CHECK(device_gate.upload(gate.data(), bytes));
    const float* x_ptr = static_cast<const float*>(device_x.data());
    const float* weight_ptr = static_cast<const float*>(device_weight.data());
    const float* gate_ptr = static_cast<const float*>(device_gate.data());
    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, gate_ptr, rows, size, kEps,
              static_cast<float*>(device_out_q8.data()), &generation) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(generation != 0);
    std::vector<std::int8_t> q8(elements);
    std::vector<float> scales(blocks);
    instinct::test::check_cuda(
        cudaMemcpy(q8.data(), instinct::kernel::cuda::q8_workspace.values,
                   elements * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
        "cudaMemcpy packed ref q8 values");
    instinct::test::check_cuda(
        cudaMemcpy(scales.data(), instinct::kernel::cuda::q8_workspace.scales,
                   blocks * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy packed ref q8 scales");
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_f16(
              x_ptr, weight_ptr, gate_ptr, rows, size, kEps,
              static_cast<float*>(device_out_f16.data()),
              device_tile.data()) == instinct::kernel::cuda::Status::Ok);
    std::vector<float> out_q8(elements);
    std::vector<float> out_f16(elements);
    std::vector<std::uint16_t> tile(elements);
    CHECK(device_out_q8.download(out_q8.data(), bytes));
    CHECK(device_out_f16.download(out_f16.data(), bytes));
    CHECK(device_tile.download(tile.data(), tile_bytes));
    const bool row_ok =
        std::memcmp(out_q8.data(), out_f16.data(), bytes) == 0;
    std::vector<std::uint16_t> expected(elements);
    for (std::size_t block = 0; block < blocks; ++block) {
        for (int j = 0; j < kBlock; ++j) {
            const int offset = instinct::kernel::cuda::q8_group_offset(j >> 2) +
                               (j & 3);
            const std::int8_t value = q8[block * kBlock + offset];
            const __half converted =
                __float2half(scales[block] * static_cast<float>(value));
            std::memcpy(&expected[block * kBlock + j], &converted,
                        sizeof(std::uint16_t));
        }
    }
    const bool tile_ok =
        std::memcmp(tile.data(), expected.data(), tile_bytes) == 0;
    std::printf("rms_norm_silu_mul_f16 packed (rows %d, size %d %s): f32=%s "
                "tile=%s\n",
                rows, size, name, row_ok ? "bitwise" : "DIFF",
                tile_ok ? "bitwise" : "DIFF");
    CHECK(row_ok);
    CHECK(tile_ok);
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
    // GDN ssm-norm multi-row producer shapes (decode batch and prefill rows)
    // must keep the q8/scales/terms plane bitwise with the plain path.
    check_silu_mul_q8_workspace_case(48, 128, "gdn decode row");
    check_silu_mul_q8_workspace_case(192, 128, "gdn batch rows");
    check_silu_mul_q8_workspace_case(1536, 128, "gdn prefill rows");
    check_silu_mul_f16_packed_case(1024, 128, "gdn prefill packed 1024");
    check_silu_mul_f16_packed_case(1536, 128, "gdn prefill packed 1536");
    // The deployed prefill tile (128 x 5120, the pair's activation), the decode
    // split producer (one row, five segments) and the all-NaN block.
    check_q4_tile_case(128, 5120, false, "prefill");
    check_q4_tile_case(1, 5120, false, "decode split");
    check_q4_tile_case(128, 5120, true, "NaN block");
    check_q4_two_block_bitwise();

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
