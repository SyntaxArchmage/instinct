#include "kernel/cuda/elementwise.h"
#include "kernel/cuda/linear.h"
#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/q8_workspace.cuh"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/quant_units.cuh"
#include "kernel/plan.h"

#include "cuda_fixture.h"
#include "gguf_fixture.h"
#include "kernel/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {
// Q4_0, Q4_1 and Q5_K quantize every activation row to int8 with one scale per
// 32-element block, so the CPU reference sees quantized rows while the device
// gets the raw input; the kernel's own quantizer is part of what the
// comparison checks.
constexpr int kQ8Block = static_cast<int>(instinct::kernel::kQ8_0BlockSize);
// The deployed prefill chunk: 128 tokens = 16 full-width tile launches.
constexpr int kPrefillChunk = 128;
// out_dim that meets full_tile_rows()'s 16-block threshold, so a linear call
// takes the Rows=4 full tile instead of the one-row fallback.
constexpr int kFullTileOutDim = 512;

// Rounds half to even, matching __float2int_rn in the kernel.
std::vector<float> effective_input(std::int32_t type,
                                   const std::vector<float>& raw) {
    std::vector<float> x = raw;
    if (!instinct::kernel::cuda::linear_quantizes_activation(type)) {
        return x;
    }
    for (std::size_t block = 0; block < x.size(); block += kQ8Block) {
        float max_abs = 0.0f;
        for (int i = 0; i < kQ8Block; ++i) {
            max_abs = std::max(max_abs, std::fabs(x[block + i]));
        }
        const float scale = max_abs / 127.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int i = 0; i < kQ8Block; ++i) {
            x[block + i] = std::nearbyint(x[block + i] * inv) * scale;
        }
    }
    return x;
}

// The q8 workspace the dp4a tiles read, rebuilt on the CPU: the lane-major int8
// words (q8_workspace.cuh), one block scale per 32 values, and the exact
// integer block sum the min-term plane carries.
struct Q8Reference {
    std::vector<std::int8_t> values;
    std::vector<float> scales;
    std::vector<int> sums;
};

Q8Reference q8_reference(const std::vector<float>& x) {
    Q8Reference reference;
    const std::size_t blocks = x.size() / kQ8Block;
    reference.values.resize(x.size());
    reference.scales.resize(blocks);
    reference.sums.resize(blocks);
    for (std::size_t block = 0; block < blocks; ++block) {
        const float* src = x.data() + block * kQ8Block;
        // Zero-seeded like both device quantizers: fmaxf (and std::max) keeps
        // the seed on a NaN, so an all-NaN block gets scale 0, not a NaN scale.
        float max_abs = 0.0f;
        for (int i = 0; i < kQ8Block; ++i) {
            max_abs = std::max(max_abs, std::fabs(src[i]));
        }
        const float scale = instinct::kernel::cuda::q8_scale(max_abs);
        const float inv = instinct::kernel::cuda::q8_inv_scale(scale);
        reference.scales[block] = scale;
        std::int8_t* dst = reference.values.data() + block * kQ8Block;
        int sum = 0;
        for (int group = 0; group < kQ8Block / 4; ++group) {
            // The lane-major word placement the quantizer stores.
            const int offset = instinct::kernel::cuda::q8_group_offset(group);
            for (int j = 0; j < 4; ++j) {
                // The device's float->int conversion maps NaN to 0.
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

void check_parity(const instinct::test::Bytes& weight, std::int32_t type, int out_dim,
                  int in_dim, int seq, const char* name,
                  bool report_max_abs = false, double atol = 1e-4,
                  double rtol = 1e-4) {
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    const std::vector<float> reference = effective_input(type, x);
    std::vector<float> expected(static_cast<std::size_t>(seq) * out_dim);
    CHECK(instinct::kernel::linear(weight.data(), type, reference.data(), seq, out_dim,
                                   in_dim, expected.data()));

    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_y;
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t y_bytes = expected.size() * sizeof(float);
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_y.allocate(y_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(instinct::kernel::cuda::linear(
              device_weight.data(), type, static_cast<const float*>(device_x.data()),
              seq, out_dim, in_dim, static_cast<float*>(device_y.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(expected.size());
    CHECK(device_y.download(actual.data(), y_bytes));
    if (report_max_abs) {
        std::printf("%s: max_abs=%.9g\n", name,
                    instinct::test::max_abs_diff(actual, expected));
    }
    instinct::test::expect_close(actual, expected, name, atol, rtol);
}

enum class EpilogueMode { Residual, SiluMul, Sigmoid, SoftplusAffine };

void check_epilogue(const instinct::test::Bytes& weight, std::int32_t type, int out_dim,
                    int in_dim, int seq, EpilogueMode mode, const char* name) {
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    const std::vector<float> reference = effective_input(type, x);
    const std::vector<float> extra =
        instinct::test::pattern(static_cast<std::size_t>(seq) * out_dim, 3, 5, 17);
    const std::vector<float> bias =
        instinct::test::pattern(static_cast<std::size_t>(out_dim), 2, 3, 7);
    const std::vector<float> scale =
        instinct::test::pattern(static_cast<std::size_t>(out_dim), 5, 2, 11);
    std::vector<float> expected(static_cast<std::size_t>(seq) * out_dim);
    CHECK(instinct::kernel::linear(weight.data(), type, reference.data(), seq, out_dim,
                                   in_dim, expected.data()));
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const std::size_t column = i % static_cast<std::size_t>(out_dim);
        switch (mode) {
            case EpilogueMode::Residual:
                expected[i] += extra[i];
                break;
            case EpilogueMode::SiluMul:
                expected[i] *= instinct::kernel::silu(extra[i]);
                break;
            case EpilogueMode::Sigmoid:
                expected[i] = instinct::kernel::sigmoid(expected[i]);
                break;
            case EpilogueMode::SoftplusAffine:
                expected[i] = instinct::kernel::softplus(expected[i] + bias[column]) *
                              scale[column];
                break;
        }
    }

    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_extra;
    instinct::test::DeviceBuffer device_y;
    instinct::test::DeviceBuffer device_bias;
    instinct::test::DeviceBuffer device_scale;
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t y_bytes = expected.size() * sizeof(float);
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_extra.allocate(y_bytes));
    CHECK(device_y.allocate(y_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_x.upload(x.data(), x_bytes));
    const float* device_x_pointer = static_cast<const float*>(device_x.data());
    const void* device_weight_pointer = device_weight.data();
    using instinct::kernel::cuda::Status;
    if (mode == EpilogueMode::SoftplusAffine) {
        CHECK(device_bias.allocate(bias.size() * sizeof(float)));
        CHECK(device_scale.allocate(scale.size() * sizeof(float)));
        CHECK(device_bias.upload(bias.data(), bias.size() * sizeof(float)));
        CHECK(device_scale.upload(scale.data(), scale.size() * sizeof(float)));
    }
    auto launch = [&](const float* extra_pointer, float* y) {
        switch (mode) {
            case EpilogueMode::Residual:
                return instinct::kernel::cuda::linear_residual(
                    device_weight_pointer, type, device_x_pointer, seq, out_dim, in_dim,
                    extra_pointer, y);
            case EpilogueMode::SiluMul:
                return instinct::kernel::cuda::linear_silu_mul(
                    device_weight_pointer, type, device_x_pointer, seq, out_dim, in_dim,
                    extra_pointer, y);
            case EpilogueMode::Sigmoid:
                return instinct::kernel::cuda::linear_sigmoid(
                    device_weight_pointer, type, device_x_pointer, seq, out_dim, in_dim,
                    y);
            case EpilogueMode::SoftplusAffine:
                return instinct::kernel::cuda::linear_softplus_affine(
                    device_weight_pointer, type, device_x_pointer, seq, out_dim, in_dim,
                    static_cast<const float*>(device_bias.data()),
                    static_cast<const float*>(device_scale.data()), y);
        }
        return Status::Error;
    };
    const bool aliases_input =
        mode == EpilogueMode::Residual || mode == EpilogueMode::SiluMul;
    CHECK(device_extra.upload(extra.data(), y_bytes));
    CHECK(launch(static_cast<const float*>(device_extra.data()),
                 static_cast<float*>(device_y.data())) == Status::Ok);
    std::vector<float> actual(expected.size());
    CHECK(device_y.download(actual.data(), y_bytes));
    instinct::test::expect_close(actual, expected, name);

    if (aliases_input) {
        CHECK(device_extra.upload(extra.data(), y_bytes));
        CHECK(launch(static_cast<const float*>(device_extra.data()),
                     static_cast<float*>(device_extra.data())) == Status::Ok);
        CHECK(device_extra.download(actual.data(), y_bytes));
        instinct::test::expect_close(actual, expected, name);
    }
}

void check_rms_norm_q4_rows(const instinct::test::Bytes& weight,
                            const std::vector<float>& norm_weight, int rows) {
    constexpr int size = 5120;
    constexpr int out_dim = kFullTileOutDim;
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(rows) * size);
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_norm;
    instinct::test::DeviceBuffer device_out1;
    instinct::test::DeviceBuffer device_out2;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_y1;
    instinct::test::DeviceBuffer device_y2;
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t n_bytes = norm_weight.size() * sizeof(float);
    const std::size_t y_bytes =
        static_cast<std::size_t>(rows) * out_dim * sizeof(float);
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_norm.allocate(n_bytes));
    CHECK(device_out1.allocate(x_bytes));
    CHECK(device_out2.allocate(x_bytes));
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_y1.allocate(y_bytes));
    CHECK(device_y2.allocate(y_bytes));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(device_norm.upload(norm_weight.data(), n_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    using instinct::kernel::cuda::Status;
    const float* device_x_pointer = static_cast<const float*>(device_x.data());
    const float* device_norm_pointer = static_cast<const float*>(device_norm.data());
    CHECK(instinct::kernel::cuda::rms_norm(device_x_pointer, device_norm_pointer, rows,
                                          size, 1e-5f,
                                          static_cast<float*>(device_out1.data())) ==
          Status::Ok);
    instinct::kernel::cuda::Q4Activation activation;
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              device_x_pointer, device_norm_pointer, rows, size, 1e-5f,
              static_cast<float*>(device_out2.data()), &activation) == Status::Ok);
    std::vector<float> normed(static_cast<std::size_t>(rows) * size);
    std::vector<float> fused(normed.size());
    CHECK(device_out1.download(normed.data(), x_bytes));
    CHECK(device_out2.download(fused.data(), x_bytes));
    CHECK(normed == fused);
    CHECK(instinct::kernel::cuda::linear(
              device_weight.data(), instinct::test::kQ4_0,
              static_cast<const float*>(device_out1.data()), rows, out_dim, size,
              static_cast<float*>(device_y1.data())) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              device_weight.data(), instinct::test::kQ4_0,
              static_cast<const float*>(device_out2.data()), rows, out_dim, size,
              static_cast<float*>(device_y2.data()), &activation) == Status::Ok);
    std::vector<float> inline_y(static_cast<std::size_t>(rows) * out_dim);
    std::vector<float> prepared_y(inline_y.size());
    CHECK(device_y1.download(inline_y.data(), y_bytes));
    CHECK(device_y2.download(prepared_y.data(), y_bytes));
    CHECK(inline_y == prepared_y);
    // A newer quantization invalidates the old handle.
    instinct::kernel::cuda::Q4Activation newer;
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              device_x_pointer, device_norm_pointer, rows, size, 1e-5f,
              static_cast<float*>(device_out2.data()), &newer) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              device_weight.data(), instinct::test::kQ4_0,
              static_cast<const float*>(device_out2.data()), rows, out_dim, size,
              static_cast<float*>(device_y2.data()), &activation) == Status::Error);
}

void check_rms_norm_q4() {
    constexpr int size = 5120;
    const auto weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kFullTileOutDim) * size);
    const auto norm_weight = instinct::test::pattern(
        static_cast<std::size_t>(size), 3, 1, 5);
    // The fused producer's row mapping at decode (the multi-block split
    // producer), a plain multi-row launch and the deployed prefill chunk;
    // rows=128 with out_dim 512 takes the Rows=4 full tile.
    check_rms_norm_q4_rows(weight, norm_weight, 1);
    check_rms_norm_q4_rows(weight, norm_weight, 2);
    check_rms_norm_q4_rows(weight, norm_weight, kPrefillChunk);
}

// The standalone quantizer stages every Q4_0/Q4_1/Q5_K linear, and its spread
// kernel must write the workspace exactly as the fused RMS producer does:
// lane-major int8 words, one scale per 32-value block, and the exact integer
// block sum in the min-term plane. Pin the workspace itself against the CPU
// reference, at the deploy widths for the decode width and the prefill chunk.
// A one-token Q5_K call is the production shape that asks the quantizer for the
// min-term plane, so that call pins all three planes at once. `nan_block`
// replaces one 32-value block with NaN: the real-model prefill hits such a
// block at width 6144 seq 8, and both quantizers must keep it at scale 0
// (values 0) instead of writing a NaN scale the dp4a dots would spread.
void check_q8_shape(int in_dim, int seq, bool nan_block = false) {
    const std::size_t elements = static_cast<std::size_t>(seq) * in_dim;
    const std::size_t blocks = elements / kQ8Block;
    std::vector<float> x = instinct::test::pattern(elements, 9, 4, 17);
    if (nan_block) {
        const std::size_t block = blocks / 2;
        for (int i = 0; i < kQ8Block; ++i) {
            x[block * kQ8Block + i] = std::numeric_limits<float>::quiet_NaN();
        }
    }
    const Q8Reference reference = q8_reference(x);
    instinct::test::DeviceBuffer device_x;
    CHECK(device_x.allocate(elements * sizeof(float)));
    CHECK(device_x.upload(x.data(), elements * sizeof(float)));
    const float* x_ptr = static_cast<const float*>(device_x.data());

    const bool with_terms = in_dim % 256 == 0 && seq == 1;
    if (with_terms) {
        const auto weight =
            instinct::test::q5_k_data(static_cast<std::size_t>(in_dim));
        instinct::test::DeviceBuffer device_weight;
        instinct::test::DeviceBuffer device_y;
        CHECK(device_weight.allocate(weight.size()));
        CHECK(device_y.allocate(sizeof(float)));
        CHECK(device_weight.upload(weight.data(), weight.size()));
        CHECK(instinct::kernel::cuda::linear(
                  device_weight.data(), instinct::kernel::kTypeQ5_K, x_ptr, 1, 1,
                  in_dim, static_cast<float*>(device_y.data())) ==
              instinct::kernel::cuda::Status::Ok);
    } else {
        CHECK(instinct::kernel::cuda::quantize_activation_q8(x_ptr, seq, in_dim));
    }

    std::vector<std::int8_t> values(elements);
    std::vector<float> scales(blocks);
    instinct::test::check_cuda(
        cudaMemcpy(values.data(), instinct::kernel::cuda::q8_workspace.values,
                   elements * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
        "cudaMemcpy q8 values");
    instinct::test::check_cuda(
        cudaMemcpy(scales.data(), instinct::kernel::cuda::q8_workspace.scales,
                   blocks * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy q8 scales");
    const bool values_ok =
        std::memcmp(values.data(), reference.values.data(), elements) == 0;
    const bool scales_ok = std::memcmp(scales.data(), reference.scales.data(),
                                       blocks * sizeof(float)) == 0;
    std::printf("q8 quantizer (width %d, seq %d%s): values=%s scales=%s\n", in_dim,
                seq, nan_block ? ", NaN block" : "",
                values_ok ? "bitwise" : "DIFF",
                scales_ok ? "bitwise" : "DIFF");
    CHECK(values_ok);
    CHECK(scales_ok);
    if (!with_terms) return;

    std::vector<float2> terms(blocks);
    instinct::test::check_cuda(
        cudaMemcpy(terms.data(), instinct::kernel::cuda::q8_workspace.min_terms,
                   blocks * sizeof(float2), cudaMemcpyDeviceToHost),
        "cudaMemcpy q8 min terms");
    bool terms_ok = true;
    for (std::size_t block = 0; block < blocks; ++block) {
        const float sum = static_cast<float>(reference.sums[block]);
        terms_ok = terms_ok &&
                   std::memcmp(&terms[block].x, &reference.scales[block],
                               sizeof(float)) == 0 &&
                   std::memcmp(&terms[block].y, &sum, sizeof(float)) == 0;
    }
    std::printf("q8 quantizer (width %d, seq %d): min terms=%s\n", in_dim, seq,
                terms_ok ? "bitwise" : "DIFF");
    CHECK(terms_ok);
}

// The GDN gate-norm epilogue at the deployed decode shape (48 head rows of
// 128, i.e. the 6144-value ssm_out row) also fills the q8 workspace. Its
// values, per-block scales and min-term plane must be byte for byte what the
// standalone quantizer writes for the f32 row it just produced: lane-major
// int8 words, one scale per 32-value block, and the exact integer block sum.
// A NaN gate value makes its whole block NaN on both sides, and the block must
// collapse to scale 0 (values 0) instead of a NaN scale the dp4a dots spread.
void check_silu_mul_q8_fill() {
    constexpr int rows = 48;
    constexpr int size = 128;
    const std::size_t elements = static_cast<std::size_t>(rows) * size;
    const std::vector<float> x = instinct::test::pattern(elements, 9, 4, 17);
    const std::vector<float> gate = instinct::test::pattern(elements, 3, 5, 17);
    std::vector<float> weight(size);
    for (int i = 0; i < size; ++i) {
        weight[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = elements * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_weight.allocate(weight.size() * sizeof(float)));
    CHECK(device_gate.allocate(bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(device_weight.upload(weight.data(), weight.size() * sizeof(float)));
    using instinct::kernel::cuda::Status;
    const float* x_ptr = static_cast<const float*>(device_x.data());
    const float* weight_ptr = static_cast<const float*>(device_weight.data());
    float* out_ptr = static_cast<float*>(device_out.data());
    for (const bool nan_block : {false, true}) {
        std::vector<float> row_gate = gate;
        if (nan_block) {
            for (int i = 0; i < kQ8Block; ++i) {
                row_gate[7 * kQ8Block + i] =
                    std::numeric_limits<float>::quiet_NaN();
            }
        }
        CHECK(device_gate.upload(row_gate.data(), bytes));
        std::uint64_t generation = 0;
        CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
                  x_ptr, weight_ptr, static_cast<const float*>(device_gate.data()),
                  rows, size, 1e-5f, out_ptr, &generation) == Status::Ok);
        CHECK(generation != 0);
        std::vector<float> wrote(elements);
        CHECK(device_out.download(wrote.data(), bytes));
        const Q8Reference reference = q8_reference(wrote);
        const std::size_t blocks = elements / kQ8Block;
        std::vector<std::int8_t> values(elements);
        std::vector<float> scales(blocks);
        std::vector<float2> terms(blocks);
        instinct::test::check_cuda(
            cudaMemcpy(values.data(), instinct::kernel::cuda::q8_workspace.values,
                       elements * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
            "cudaMemcpy producer q8 values");
        instinct::test::check_cuda(
            cudaMemcpy(scales.data(), instinct::kernel::cuda::q8_workspace.scales,
                       blocks * sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy producer q8 scales");
        instinct::test::check_cuda(
            cudaMemcpy(terms.data(), instinct::kernel::cuda::q8_workspace.min_terms,
                       blocks * sizeof(float2), cudaMemcpyDeviceToHost),
            "cudaMemcpy producer q8 min terms");
        bool terms_ok = true;
        for (std::size_t block = 0; block < blocks; ++block) {
            const float sum = static_cast<float>(reference.sums[block]);
            terms_ok = terms_ok &&
                       std::memcmp(&terms[block].x, &reference.scales[block],
                                   sizeof(float)) == 0 &&
                       std::memcmp(&terms[block].y, &sum, sizeof(float)) == 0;
        }
        std::printf("producer q8 fill (48x128%s): values=%s scales=%s terms=%s\n",
                    nan_block ? ", NaN block" : "",
                    std::memcmp(values.data(), reference.values.data(), elements) == 0
                        ? "bitwise"
                        : "DIFF",
                    std::memcmp(scales.data(), reference.scales.data(),
                                blocks * sizeof(float)) == 0
                        ? "bitwise"
                        : "DIFF",
                    terms_ok ? "bitwise" : "DIFF");
        CHECK(values == reference.values);
        CHECK(std::memcmp(scales.data(), reference.scales.data(),
                          blocks * sizeof(float)) == 0);
        CHECK(terms_ok);
        if (nan_block) {
            // The whole block is NaN, so both producers keep the zero seed.
            CHECK(reference.scales[7] == 0.0f);
        }
    }
    // Only the one-value-per-lane width is covered; a partial block or a width
    // past the single-block launch is rejected, as is a null generation.
    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, static_cast<const float*>(device_gate.data()), rows,
              100, 1e-5f, out_ptr, &generation) == Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, static_cast<const float*>(device_gate.data()), rows,
              2048, 1e-5f, out_ptr, &generation) == Status::Error);
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              x_ptr, weight_ptr, static_cast<const float*>(device_gate.data()), rows,
              size, 1e-5f, out_ptr, nullptr) == Status::Error);
    CHECK(generation == 0);
}

// The ssm_out projection (Q5_K, Residual) at the deployed decode shape consumes
// the epilogue's fill as a prepared activation: the one-token tile reads the
// values, scales and min-term plane instead of quantizing the row again, so the
// result must be bitwise with the same call that quantizes inline. A stale
// handle is rejected, and a values-only fill (rms_norm_q4 never builds the
// min-term plane) must fall back to the inline quantization rather than let the
// Q5_K tile read the plane left by a previous fill.
void check_gdn_ssm_out_handoff() {
    constexpr int rows = 48;
    constexpr int size = 128;
    constexpr int in_dim = rows * size;  // 6144, the deployed ssm_out width
    constexpr int out_dim = 5120;
    const std::size_t elements = static_cast<std::size_t>(in_dim);
    const std::vector<float> x = instinct::test::pattern(elements, 9, 4, 17);
    const std::vector<float> gate = instinct::test::pattern(elements, 3, 5, 17);
    // The norm weight is read at the call's width: the (a)/(b) fill runs 48
    // rows of `size`, and path (c) runs one row of `in_dim` (a values-only
    // fill), so the buffer carries `in_dim` entries whose first `size` are the
    // 128-wide pattern.
    std::vector<float> norm(in_dim);
    for (int i = 0; i < in_dim; ++i) {
        norm[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    const std::vector<float> residual =
        instinct::test::pattern(static_cast<std::size_t>(out_dim), 3, 5, 17);
    const auto weight =
        instinct::test::q5_k_data(static_cast<std::size_t>(out_dim) * in_dim);

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_norm;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_o;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_residual;
    instinct::test::DeviceBuffer device_y0;
    instinct::test::DeviceBuffer device_y1;
    const std::size_t x_bytes = elements * sizeof(float);
    const std::size_t y_bytes = static_cast<std::size_t>(out_dim) * sizeof(float);
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_gate.allocate(x_bytes));
    CHECK(device_o.allocate(x_bytes));
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_residual.allocate(y_bytes));
    CHECK(device_y0.allocate(y_bytes));
    CHECK(device_y1.allocate(y_bytes));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    CHECK(device_gate.upload(gate.data(), x_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_residual.upload(residual.data(), y_bytes));
    using instinct::kernel::cuda::Status;
    const float* o = static_cast<const float*>(device_o.data());
    const float* residual_ptr = static_cast<const float*>(device_residual.data());
    float* y0 = static_cast<float*>(device_y0.data());
    float* y1 = static_cast<float*>(device_y1.data());
    const void* device_weight_pointer = device_weight.data();
    const auto run = [&](const float* row,
                         const instinct::kernel::cuda::Q4Activation* handle,
                         float* y) {
        return instinct::kernel::cuda::linear_residual(
            device_weight_pointer, instinct::kernel::kTypeQ5_K, row, 1, out_dim,
            in_dim, residual_ptr, y, nullptr, handle);
    };

    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              static_cast<const float*>(device_x.data()),
              static_cast<const float*>(device_norm.data()),
              static_cast<const float*>(device_gate.data()), rows, size, 1e-5f,
              static_cast<float*>(device_o.data()), &generation) == Status::Ok);
    instinct::kernel::cuda::Q4Activation handle;
    handle.seq = 1;
    handle.in_dim = in_dim;
    handle.generation = generation;
    handle.with_terms = true;

    // (a) Prepared fill vs the in-call quantization: bitwise.
    CHECK(run(o, &handle, y0) == Status::Ok);
    CHECK(run(o, nullptr, y1) == Status::Ok);
    std::vector<float> prepared(y_bytes / sizeof(float));
    std::vector<float> inline_y(prepared.size());
    CHECK(device_y0.download(prepared.data(), y_bytes));
    CHECK(device_y1.download(inline_y.data(), y_bytes));
    CHECK(prepared == inline_y);

    // (b) A newer fill invalidates the handle.
    std::uint64_t newer = 0;
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              static_cast<const float*>(device_x.data()),
              static_cast<const float*>(device_norm.data()),
              static_cast<const float*>(device_gate.data()), rows, size, 1e-5f,
              static_cast<float*>(device_o.data()), &newer) == Status::Ok);
    CHECK(newer != generation);
    CHECK(run(o, &handle, y0) == Status::Error);

    // (c) A values-only fill of a different row leaves the previous min-term
    // plane in place; the Q5_K tile must not read it.
    const std::vector<float> other = instinct::test::pattern(elements, 7, 3, 11);
    instinct::test::DeviceBuffer device_other;
    instinct::test::DeviceBuffer device_other_out;
    CHECK(device_other.allocate(x_bytes));
    CHECK(device_other_out.allocate(x_bytes));
    CHECK(device_other.upload(other.data(), x_bytes));
    instinct::kernel::cuda::Q4Activation values_only;
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              static_cast<const float*>(device_other.data()),
              static_cast<const float*>(device_norm.data()), 1, in_dim, 1e-5f,
              static_cast<float*>(device_other_out.data()), &values_only) ==
          Status::Ok);
    CHECK(!values_only.with_terms);
    const float* other_row = static_cast<const float*>(device_other_out.data());
    CHECK(run(other_row, &values_only, y0) == Status::Ok);
    CHECK(run(other_row, nullptr, y1) == Status::Ok);
    CHECK(device_y0.download(prepared.data(), y_bytes));
    CHECK(device_y1.download(inline_y.data(), y_bytes));
    CHECK(prepared == inline_y);
}

// The attention gate at the deployed decode shape (48 head rows of 128, i.e.
// the 6144-value attn row) also fills the q8 workspace. Its values and
// per-block scales must be byte for byte what the standalone quantizer writes
// for the f32 row it just produced: lane-major int8 words and one scale per
// 32-value block. The fill writes no min-term plane, so a plane left by an
// earlier producer must survive untouched (the wo Q4_0 row reads only values
// and scales). A NaN gate value makes its whole block NaN on both sides, and
// the block must collapse to scale 0 (values 0).
void check_sigmoid_mul_q8_fill() {
    constexpr int rows = 48;
    constexpr int size = 128;
    constexpr int gate_stride = 2 * size;
    const std::size_t elements = static_cast<std::size_t>(rows) * size;
    const std::size_t blocks = elements / kQ8Block;
    const std::vector<float> value = instinct::test::pattern(elements, 3, 5, 17);
    const std::vector<float> gate =
        instinct::test::pattern(static_cast<std::size_t>(rows) * gate_stride, 7, 2,
                                19);
    std::vector<float> norm(size);
    for (int i = 0; i < size; ++i) {
        norm[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
    }
    instinct::test::DeviceBuffer device_value;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_out;
    instinct::test::DeviceBuffer device_norm;
    const std::size_t bytes = elements * sizeof(float);
    const std::size_t gate_bytes =
        static_cast<std::size_t>(rows) * gate_stride * sizeof(float);
    CHECK(device_value.allocate(bytes));
    CHECK(device_gate.allocate(gate_bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_norm.allocate(size * sizeof(float)));
    CHECK(device_value.upload(value.data(), bytes));
    CHECK(device_gate.upload(gate.data(), gate_bytes));
    CHECK(device_norm.upload(norm.data(), size * sizeof(float)));
    using instinct::kernel::cuda::Status;
    const float* value_ptr = static_cast<const float*>(device_value.data());
    const float* gate_ptr = static_cast<const float*>(device_gate.data());
    float* out_ptr = static_cast<float*>(device_out.data());

    // Prime the min-term plane with the producer that fills it; the gate must
    // leave those bytes alone.
    std::uint64_t primed = 0;
    CHECK(instinct::kernel::cuda::rms_norm_silu_mul_q8(
              value_ptr, static_cast<const float*>(device_norm.data()), gate_ptr,
              rows, size, 1e-5f, out_ptr, &primed) == Status::Ok);
    std::vector<float2> primed_terms(blocks);
    instinct::test::check_cuda(
        cudaMemcpy(primed_terms.data(), instinct::kernel::cuda::q8_workspace.min_terms,
                   blocks * sizeof(float2), cudaMemcpyDeviceToHost),
        "cudaMemcpy primed min terms");
    std::vector<float2> terms(blocks);
    for (const bool nan_block : {false, true}) {
        std::vector<float> row_gate = gate;
        if (nan_block) {
            // Result block 7 is the last block of row 1; NaN its gate values so
            // the whole block is NaN on both sides.
            const int first = 7 * kQ8Block;
            const int row = first / size;
            const int column = first % size;
            for (int i = 0; i < kQ8Block; ++i) {
                row_gate[row * gate_stride + column + i] =
                    std::numeric_limits<float>::quiet_NaN();
            }
        }
        CHECK(device_gate.upload(row_gate.data(), gate_bytes));
        std::uint64_t generation = 0;
        CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
                  value_ptr, gate_ptr, rows, size, gate_stride, out_ptr,
                  &generation) == Status::Ok);
        CHECK(generation != 0 && generation != primed);
        std::vector<float> wrote(elements);
        CHECK(device_out.download(wrote.data(), bytes));
        const Q8Reference reference = q8_reference(wrote);
        std::vector<std::int8_t> values(elements);
        std::vector<float> scales(blocks);
        instinct::test::check_cuda(
            cudaMemcpy(values.data(), instinct::kernel::cuda::q8_workspace.values,
                       elements * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
            "cudaMemcpy gate q8 values");
        instinct::test::check_cuda(
            cudaMemcpy(scales.data(), instinct::kernel::cuda::q8_workspace.scales,
                       blocks * sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy gate q8 scales");
        instinct::test::check_cuda(
            cudaMemcpy(terms.data(), instinct::kernel::cuda::q8_workspace.min_terms,
                       blocks * sizeof(float2), cudaMemcpyDeviceToHost),
            "cudaMemcpy gate q8 min terms");
        const bool values_ok =
            std::memcmp(values.data(), reference.values.data(), elements) == 0;
        const bool scales_ok = std::memcmp(scales.data(), reference.scales.data(),
                                           blocks * sizeof(float)) == 0;
        const bool terms_ok = std::memcmp(terms.data(), primed_terms.data(),
                                          blocks * sizeof(float2)) == 0;
        std::printf("attention gate q8 fill (48x128%s): values=%s scales=%s "
                    "terms-untouched=%s\n",
                    nan_block ? ", NaN block" : "",
                    values_ok ? "bitwise" : "DIFF",
                    scales_ok ? "bitwise" : "DIFF", terms_ok ? "bitwise" : "DIFF");
        CHECK(values_ok);
        CHECK(scales_ok);
        CHECK(terms_ok);
        if (nan_block) CHECK(reference.scales[7] == 0.0f);
    }
}

// The attention wo projection (Q4_0, Residual) at the deployed decode shape
// consumes the gate's fill as a prepared activation: the one-token dp4a tile
// reads the values and scales instead of quantizing the row again, so the
// result must be bitwise with the same call that quantizes inline. A newer
// fill invalidates the handle; the fill is values-only (no min-term plane),
// which is exactly what a Q4_0 row needs.
void check_wo_q8_handoff() {
    constexpr int rows = 48;
    constexpr int size = 128;
    constexpr int gate_stride = 2 * size;
    constexpr int in_dim = rows * size;  // 6144, the deployed wo input width
    constexpr int out_dim = 5120;
    const std::size_t elements = static_cast<std::size_t>(in_dim);
    const std::vector<float> value = instinct::test::pattern(elements, 3, 5, 17);
    const std::vector<float> gate =
        instinct::test::pattern(static_cast<std::size_t>(rows) * gate_stride, 7, 2,
                                19);
    const std::vector<float> residual =
        instinct::test::pattern(static_cast<std::size_t>(out_dim), 3, 5, 17);
    const auto weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(out_dim) * in_dim);

    instinct::test::DeviceBuffer device_value;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_residual;
    instinct::test::DeviceBuffer device_y0;
    instinct::test::DeviceBuffer device_y1;
    const std::size_t x_bytes = elements * sizeof(float);
    const std::size_t gate_bytes =
        static_cast<std::size_t>(rows) * gate_stride * sizeof(float);
    const std::size_t y_bytes = static_cast<std::size_t>(out_dim) * sizeof(float);
    CHECK(device_value.allocate(x_bytes));
    CHECK(device_gate.allocate(gate_bytes));
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_residual.allocate(y_bytes));
    CHECK(device_y0.allocate(y_bytes));
    CHECK(device_y1.allocate(y_bytes));
    CHECK(device_value.upload(value.data(), x_bytes));
    CHECK(device_gate.upload(gate.data(), gate_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_residual.upload(residual.data(), y_bytes));
    using instinct::kernel::cuda::Status;
    const float* attn = static_cast<const float*>(device_value.data());
    const float* gate_ptr = static_cast<const float*>(device_gate.data());
    const float* residual_ptr = static_cast<const float*>(device_residual.data());
    float* y0 = static_cast<float*>(device_y0.data());
    float* y1 = static_cast<float*>(device_y1.data());
    const auto run = [&](const instinct::kernel::cuda::Q4Activation* handle,
                         float* y) {
        return instinct::kernel::cuda::linear_residual(
            device_weight.data(), instinct::test::kQ4_0, attn, 1, out_dim, in_dim,
            residual_ptr, y, nullptr, handle);
    };

    // The attention gates attn in place, exactly as the model does.
    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              attn, gate_ptr, rows, size, gate_stride,
              static_cast<float*>(device_value.data()), &generation) == Status::Ok);
    instinct::kernel::cuda::Q4Activation handle;
    handle.seq = 1;
    handle.in_dim = in_dim;
    handle.generation = generation;
    CHECK(!handle.with_terms);

    CHECK(run(&handle, y0) == Status::Ok);
    CHECK(run(nullptr, y1) == Status::Ok);
    std::vector<float> prepared(y_bytes / sizeof(float));
    std::vector<float> inline_y(prepared.size());
    CHECK(device_y0.download(prepared.data(), y_bytes));
    CHECK(device_y1.download(inline_y.data(), y_bytes));
    CHECK(prepared == inline_y);

    // A newer fill invalidates the handle.
    std::uint64_t newer = 0;
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              attn, gate_ptr, rows, size, gate_stride,
              static_cast<float*>(device_value.data()), &newer) == Status::Ok);
    CHECK(newer != generation);
    CHECK(run(&handle, y0) == Status::Error);
}

// The block-output projections consume their epilogue's f16 tile at the
// prefill width: the attention gate (sigmoid_mul_strided) fills [seq, q_dim] for
// wo and the GDN gated RMS epilogue (rms_norm_silu_mul) fills [seq, d_inner] for
// ssm_out, both bitwise with the f32 -> f16 staging the routed row would run.
// wo (Q4_0) and ssm_out (Q5_K) must stay bitwise with the staged calls; a dead
// or shape-mismatched tile must fall back to the in-call staging, also bitwise.
void check_block_output_tile_handoff() {
    using instinct::kernel::cuda::Status;
    constexpr int seq = 128;              // the plan rows' exact prefill width
    constexpr int heads = 48;             // 48 head rows of 128 = 6144 values
    constexpr int size = 128;             // key/value length == head width
    constexpr int in_dim = heads * size;  // 6144: q_dim and d_inner
    constexpr int out_dim = 5120;         // hidden
    constexpr int gate_stride = 2 * size;
    const int rows = seq * heads;
    const std::size_t x_elements = static_cast<std::size_t>(seq) * in_dim;
    const std::size_t y_elements = static_cast<std::size_t>(seq) * out_dim;
    const std::size_t gate_elements =
        static_cast<std::size_t>(rows) * gate_stride;
    const std::size_t x_bytes = x_elements * sizeof(float);
    const std::size_t y_bytes = y_elements * sizeof(float);
    const std::size_t gate_bytes = gate_elements * sizeof(float);
    const std::size_t tile_bytes = x_elements * sizeof(std::uint16_t);
    const auto bitwise = [](instinct::test::DeviceBuffer& left,
                            instinct::test::DeviceBuffer& right,
                            std::size_t elements) {
        std::vector<float> a(elements);
        std::vector<float> b(elements);
        CHECK(left.download(a.data(), elements * sizeof(float)));
        CHECK(right.download(b.data(), elements * sizeof(float)));
        return std::memcmp(a.data(), b.data(), elements * sizeof(float)) == 0;
    };

    // (a) wo: the gate fills the tile over the same [seq, q_dim] f32 rows the
    // plain gate writes. The tile-driven row must be bitwise with the staged
    // call (the same f32 rows, staged in-call); a dead or mismatched tile must
    // reproduce that staged result, never consume a stale tile.
    {
        const std::vector<float> value = instinct::test::pattern(x_elements, 9, 4, 17);
        const std::vector<float> gate =
            instinct::test::pattern(gate_elements, 7, 2, 19);
        const std::vector<float> residual =
            instinct::test::pattern(y_elements, 3, 5, 17);
        const auto weight =
            instinct::test::q4_0_data(static_cast<std::size_t>(out_dim) * in_dim);
        instinct::test::DeviceBuffer device_plain;
        instinct::test::DeviceBuffer device_attn;
        instinct::test::DeviceBuffer device_gate;
        instinct::test::DeviceBuffer device_weight;
        instinct::test::DeviceBuffer device_residual;
        instinct::test::DeviceBuffer device_tile;
        instinct::test::DeviceBuffer device_staged;
        instinct::test::DeviceBuffer device_handoff;
        CHECK(device_plain.allocate(x_bytes));
        CHECK(device_attn.allocate(x_bytes));
        CHECK(device_gate.allocate(gate_bytes));
        CHECK(device_weight.allocate(weight.size()));
        CHECK(device_residual.allocate(y_bytes));
        CHECK(device_tile.allocate(tile_bytes));
        CHECK(device_staged.allocate(y_bytes));
        CHECK(device_handoff.allocate(y_bytes));
        CHECK(device_plain.upload(value.data(), x_bytes));
        CHECK(device_attn.upload(value.data(), x_bytes));
        CHECK(device_gate.upload(gate.data(), gate_bytes));
        CHECK(device_weight.upload(weight.data(), weight.size()));
        CHECK(device_residual.upload(residual.data(), y_bytes));
        const float* gate_ptr = static_cast<const float*>(device_gate.data());
        CHECK(instinct::kernel::cuda::sigmoid_mul_strided(
                  static_cast<const float*>(device_plain.data()), gate_ptr, rows,
                  size, gate_stride,
                  static_cast<float*>(device_plain.data())) == Status::Ok);
        CHECK(instinct::kernel::cuda::sigmoid_mul_strided_f16(
                  static_cast<const float*>(device_attn.data()), gate_ptr, rows,
                  size, gate_stride,
                  static_cast<float*>(device_attn.data()),
                  device_tile.data()) == Status::Ok);
        // The producer's f32 rows are the plain gate's rows; the tile is what
        // the routed row would stage from them.
        std::printf("block-output gate rows: f32=%s\n",
                    bitwise(device_attn, device_plain, x_elements) ? "bitwise"
                                                                   : "DIFF");
        CHECK(bitwise(device_attn, device_plain, x_elements));
        const float* attn = static_cast<const float*>(device_attn.data());
        const float* residual_ptr =
            static_cast<const float*>(device_residual.data());
        auto residual_with = [&](const float* input,
                                 const instinct::kernel::cuda::F16Activation* tile,
                                 float* y) {
            return instinct::kernel::cuda::linear_residual(
                device_weight.data(), instinct::test::kQ4_0, input, seq, out_dim,
                in_dim, residual_ptr, y, tile, nullptr);
        };
        float* staged = static_cast<float*>(device_staged.data());
        float* handoff = static_cast<float*>(device_handoff.data());
        CHECK(residual_with(attn, nullptr, staged) == Status::Ok);
        instinct::kernel::cuda::F16Activation wo_tile;
        wo_tile.seq = seq;
        wo_tile.in_dim = in_dim;
        wo_tile.data = device_tile.data();
        CHECK(residual_with(attn, &wo_tile, handoff) == Status::Ok);
        CHECK(bitwise(device_handoff, device_staged, y_elements));
        instinct::kernel::cuda::F16Activation dead;
        CHECK(residual_with(attn, &dead, handoff) == Status::Ok);
        CHECK(bitwise(device_handoff, device_staged, y_elements));
        instinct::kernel::cuda::F16Activation mismatched = wo_tile;
        mismatched.in_dim = in_dim / 2;
        CHECK(residual_with(attn, &mismatched, handoff) == Status::Ok);
        CHECK(bitwise(device_handoff, device_staged, y_elements));
#if defined(INSTINCT_WITH_CROQTILE)
        // Prove the routed row consumed the tile instead of staging: name a
        // different f32 buffer as x. Only a consumed tile can stay bitwise
        // with the staged reference.
        const std::vector<float> other =
            instinct::test::pattern(x_elements, 2, 1, 3);
        instinct::test::DeviceBuffer device_other;
        CHECK(device_other.allocate(x_bytes));
        CHECK(device_other.upload(other.data(), x_bytes));
        CHECK(residual_with(static_cast<const float*>(device_other.data()),
                            &wo_tile, handoff) == Status::Ok);
        CHECK(bitwise(device_handoff, device_staged, y_elements));
#endif
        std::printf(
            "block-output tile handoff (wo q4_0 128/5120/6144): bitwise with "
            "the staged call, dead/mismatched tiles fall back\n");
        // The tile producer covers only whole-32-value-block widths and needs
        // a destination buffer; anything else is rejected.
        CHECK(instinct::kernel::cuda::sigmoid_mul_strided_f16(
                  attn, gate_ptr, rows, 100, 2 * 100,
                  static_cast<float*>(device_attn.data()),
                  device_tile.data()) == Status::Error);
        CHECK(instinct::kernel::cuda::sigmoid_mul_strided_f16(
                  attn, gate_ptr, rows, size, gate_stride,
                  static_cast<float*>(device_attn.data()), nullptr) ==
              Status::Error);
    }

    // (b) ssm_out: the gated RMS epilogue fills the tile over the [seq, d_inner]
    // f32 rows it writes. Same contract on the Q5_K row, which until now staged
    // its activation unconditionally.
    {
        const std::vector<float> x =
            instinct::test::pattern(x_elements, 9, 4, 17);
        const std::vector<float> gate =
            instinct::test::pattern(x_elements, 3, 5, 17);
        std::vector<float> norm(size);
        for (int i = 0; i < size; ++i) {
            norm[i] = 0.5f + static_cast<float>(i % 5) * 0.25f;
        }
        const std::vector<float> residual =
            instinct::test::pattern(y_elements, 3, 5, 17);
        const auto weight =
            instinct::test::q5_k_data(static_cast<std::size_t>(out_dim) * in_dim);
        instinct::test::DeviceBuffer device_plain;
        instinct::test::DeviceBuffer device_o;
        instinct::test::DeviceBuffer device_norm;
        instinct::test::DeviceBuffer device_gate;
        instinct::test::DeviceBuffer device_weight;
        instinct::test::DeviceBuffer device_residual;
        instinct::test::DeviceBuffer device_tile;
        instinct::test::DeviceBuffer device_staged;
        instinct::test::DeviceBuffer device_handoff;
        CHECK(device_plain.allocate(x_bytes));
        CHECK(device_o.allocate(x_bytes));
        CHECK(device_norm.allocate(norm.size() * sizeof(float)));
        CHECK(device_gate.allocate(x_bytes));
        CHECK(device_weight.allocate(weight.size()));
        CHECK(device_residual.allocate(y_bytes));
        CHECK(device_tile.allocate(tile_bytes));
        CHECK(device_staged.allocate(y_bytes));
        CHECK(device_handoff.allocate(y_bytes));
        CHECK(device_plain.upload(x.data(), x_bytes));
        CHECK(device_o.upload(x.data(), x_bytes));
        CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
        // The gate covers one value per row, not the strided attention gate.
        CHECK(device_gate.upload(gate.data(), x_bytes));
        CHECK(device_weight.upload(weight.data(), weight.size()));
        CHECK(device_residual.upload(residual.data(), y_bytes));
        CHECK(instinct::kernel::cuda::rms_norm_silu_mul(
                  static_cast<const float*>(device_plain.data()),
                  static_cast<const float*>(device_norm.data()),
                  static_cast<const float*>(device_gate.data()), rows, size,
                  1e-5f, static_cast<float*>(device_plain.data())) == Status::Ok);
        CHECK(instinct::kernel::cuda::rms_norm_silu_mul_f16(
                  static_cast<const float*>(device_o.data()),
                  static_cast<const float*>(device_norm.data()),
                  static_cast<const float*>(device_gate.data()), rows, size,
                  1e-5f, static_cast<float*>(device_o.data()),
                  device_tile.data()) == Status::Ok);
        std::printf("block-output gate-norm rows: f32=%s\n",
                    bitwise(device_o, device_plain, x_elements) ? "bitwise"
                                                                 : "DIFF");
        CHECK(bitwise(device_o, device_plain, x_elements));
        const float* o = static_cast<const float*>(device_o.data());
        const float* residual_ptr =
            static_cast<const float*>(device_residual.data());
        auto residual_with = [&](const float* input,
                                 const instinct::kernel::cuda::F16Activation* tile,
                                 float* y) {
            return instinct::kernel::cuda::linear_residual(
                device_weight.data(), instinct::kernel::kTypeQ5_K, input, seq,
                out_dim, in_dim, residual_ptr, y, tile, nullptr);
        };
        float* staged = static_cast<float*>(device_staged.data());
        float* handoff = static_cast<float*>(device_handoff.data());
        CHECK(residual_with(o, nullptr, staged) == Status::Ok);
        instinct::kernel::cuda::F16Activation ssm_tile;
        ssm_tile.seq = seq;
        ssm_tile.in_dim = in_dim;
        ssm_tile.data = device_tile.data();
        CHECK(residual_with(o, &ssm_tile, handoff) == Status::Ok);
        CHECK(bitwise(device_handoff, device_staged, y_elements));
        instinct::kernel::cuda::F16Activation dead;
        CHECK(residual_with(o, &dead, handoff) == Status::Ok);
        CHECK(bitwise(device_handoff, device_staged, y_elements));
        instinct::kernel::cuda::F16Activation mismatched = ssm_tile;
        mismatched.in_dim = in_dim / 2;
        CHECK(residual_with(o, &mismatched, handoff) == Status::Ok);
        CHECK(bitwise(device_handoff, device_staged, y_elements));
#if defined(INSTINCT_WITH_CROQTILE)
        const std::vector<float> other =
            instinct::test::pattern(x_elements, 2, 1, 3);
        instinct::test::DeviceBuffer device_other;
        CHECK(device_other.allocate(x_bytes));
        CHECK(device_other.upload(other.data(), x_bytes));
        CHECK(residual_with(static_cast<const float*>(device_other.data()),
                            &ssm_tile, handoff) == Status::Ok);
        CHECK(bitwise(device_handoff, device_staged, y_elements));
#endif
        std::printf(
            "block-output tile handoff (ssm_out q5_k 128/5120/6144): bitwise "
            "with the staged call, dead/mismatched tiles fall back\n");
        // Same coverage contract as the q8 variant: one-value-per-lane whole
        // blocks, plus a required destination buffer.
        CHECK(instinct::kernel::cuda::rms_norm_silu_mul_f16(
                  o, static_cast<const float*>(device_norm.data()),
                  static_cast<const float*>(device_gate.data()), rows, 100, 1e-5f,
                  static_cast<float*>(device_o.data()), device_tile.data()) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::rms_norm_silu_mul_f16(
                  o, static_cast<const float*>(device_norm.data()),
                  static_cast<const float*>(device_gate.data()), rows, size,
                  1e-5f, static_cast<float*>(device_o.data()), nullptr) ==
              Status::Error);
    }
}

void check_q8_quantizer() {
    for (const int in_dim : {5120, 6144, 17408}) {
        check_q8_shape(in_dim, 1);
        check_q8_shape(in_dim, 128);
    }
    // Nine blocks do not fill whole eight-lane groups, so this width keeps the
    // one-thread fallback; its bytes must match the same reference.
    check_q8_shape(288, 1);
    // The pre-existing all-NaN block in the model's 6144-wide prefill row must
    // quantize to zeros under the spread kernel, as it does under the fallback.
    check_q8_shape(6144, 8, true);
}

// Shared timing harness for a batch-width sweep: one weight, 10 timed calls
// per width, reporting per-call time, effective weight bandwidth, and per-row
// time. `launch` receives the device weight and the batch's x/residual/y;
// with_extra=false skips the residual tensor for epilogue-free linears.
template <typename Launch>
void time_batches(const char* label, const instinct::test::Bytes& weight,
                  int out_dim, int in_dim, const std::vector<int>& batches,
                  bool with_extra, Launch launch) {
    instinct::test::DeviceBuffer device_weight;
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start) == cudaSuccess);
    CHECK(cudaEventCreate(&stop) == cudaSuccess);
    for (const int batch : batches) {
        const auto x = instinct::test::pattern(
            static_cast<std::size_t>(batch) * in_dim, 9, 4, 17);
        const std::vector<float> extra =
            with_extra
                ? instinct::test::pattern(
                      static_cast<std::size_t>(batch) * out_dim, 3, 5, 17)
                : std::vector<float>();
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer device_extra;
        instinct::test::DeviceBuffer device_y;
        CHECK(device_x.allocate(x.size() * sizeof(float)));
        if (with_extra) {
            CHECK(device_extra.allocate(extra.size() * sizeof(float)));
        }
        CHECK(device_y.allocate(static_cast<std::size_t>(batch) * out_dim *
                                sizeof(float)));
        CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
        if (with_extra) {
            CHECK(device_extra.upload(extra.data(), extra.size() * sizeof(float)));
        }
        const auto* x_ptr = static_cast<const float*>(device_x.data());
        const float* extra_ptr =
            with_extra ? static_cast<const float*>(device_extra.data()) : nullptr;
        auto* y_ptr = static_cast<float*>(device_y.data());
        for (int warmup = 0; warmup < 2; ++warmup) {
            CHECK(launch(device_weight.data(), x_ptr, batch, extra_ptr, y_ptr) ==
                  instinct::kernel::cuda::Status::Ok);
        }
        CHECK(cudaEventRecord(start) == cudaSuccess);
        constexpr int kReps = 10;
        for (int rep = 0; rep < kReps; ++rep) {
            CHECK(launch(device_weight.data(), x_ptr, batch, extra_ptr, y_ptr) ==
                  instinct::kernel::cuda::Status::Ok);
        }
        CHECK(cudaEventRecord(stop) == cudaSuccess);
        CHECK(cudaEventSynchronize(stop) == cudaSuccess);
        float elapsed_ms = 0.0f;
        CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop) == cudaSuccess);
        const double per_call_ms = elapsed_ms / kReps;
        const double bandwidth = weight.size() / (per_call_ms * 1e6);
        std::printf("%s batch=%d: %.3f ms/call, %.1f GB/s, %.3f ms/row\n", label,
                    batch, per_call_ms, bandwidth, per_call_ms / batch);
    }
    CHECK(cudaEventDestroy(start) == cudaSuccess);
    CHECK(cudaEventDestroy(stop) == cudaSuccess);
}

// Q5_K ssm_out [5120, 6144] decode scaling: the 27B ssm_out is Q5_K and now
// runs the same int8 dp4a tile for decode and prefill. Report per-call time
// and effective weight bandwidth for each decode group width.
void check_q5k_scaling() {
    constexpr int out_dim = 5120;
    constexpr int in_dim = 6144;
    const auto weight =
        instinct::test::q5_k_data(static_cast<std::size_t>(out_dim) * in_dim);
    time_batches("q5_k ssm_out", weight, out_dim, in_dim, {1, 2, 4, 8},
                 /*with_extra=*/true,
                 [&](const void* w, const float* x, int batch, const float* extra,
                     float* y) {
                     return instinct::kernel::cuda::linear_residual(
                         w, instinct::kernel::kTypeQ5_K, x, batch, out_dim,
                         in_dim, extra, y);
                 });
}

// The attention wq/wv shape [1024, 5120] is Q4_0 and the smallest wide shape
// in the 27B (32 row blocks), so it is the guard point that keeps the 4-row
// tile above the narrow threshold.
void check_q4_narrow_scaling() {
    constexpr int out_dim = 1024;
    constexpr int in_dim = 5120;
    const auto weight =
        instinct::test::q4_0_data(static_cast<std::size_t>(out_dim) * in_dim);
    time_batches("q4 narrow", weight, out_dim, in_dim, {8},
                 /*with_extra=*/false,
                 [&](const void* w, const float* x, int batch, const float*,
                     float* y) {
                     return instinct::kernel::cuda::linear(
                         w, instinct::test::kQ4_0, x, batch, out_dim, in_dim, y);
                 });
}

// The attention's wk/wv pair: two [1024, 5120] Q4_0 matrices over the same
// prepared activation, the shape where a single call is still 38x off the
// weight roof. Time the fused call beside the single-call row above, and pin
// that each arm is bitwise with its separate dispatch -- both with the
// prepared handle the attention passes and with the in-call quantization.
void check_q4_pair() {
    constexpr int out_dim = 1024;
    constexpr int in_dim = 5120;
    constexpr int kMaxBatch = 128;
    const auto weight =
        instinct::test::q4_0_data(static_cast<std::size_t>(out_dim) * in_dim);
    const auto norm = instinct::test::pattern(in_dim, 5, 2, 13);
    instinct::test::DeviceBuffer device_first;
    instinct::test::DeviceBuffer device_second;
    instinct::test::DeviceBuffer device_second_y;
    instinct::test::DeviceBuffer device_norm;
    CHECK(device_first.allocate(weight.size()));
    CHECK(device_first.upload(weight.data(), weight.size()));
    CHECK(device_second.allocate(weight.size()));
    CHECK(device_second.upload(weight.data(), weight.size()));
    CHECK(device_second_y.allocate(static_cast<std::size_t>(kMaxBatch) * out_dim *
                                   sizeof(float)));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    const auto* first = static_cast<const void*>(device_first.data());
    const auto* second = static_cast<const void*>(device_second.data());
    const auto* norm_ptr = static_cast<const float*>(device_norm.data());
    auto* second_y = static_cast<float*>(device_second_y.data());
    // Direct bitwise contract on the shape the attention issues. 128 is the
    // deployed prefill chunk (16 full-width tiles per arm); 9 and 7 run the
    // pair's single-token ladder against a single call that splits into a full
    // tile plus a tail (9) or one width-7 tail (7), so the tile split itself is
    // exercised rather than only the shared widths.
    for (const int kBatch : {128, 8, 4, 2, 9, 7, 1}) {
        const auto x = instinct::test::pattern(
            static_cast<std::size_t>(kBatch) * in_dim, 9, 4, 17);
        const std::size_t y_bytes =
            static_cast<std::size_t>(kBatch) * out_dim * sizeof(float);
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer device_normed;
        instinct::test::DeviceBuffer pair_first;
        instinct::test::DeviceBuffer pair_second;
        instinct::test::DeviceBuffer single_first;
        instinct::test::DeviceBuffer single_second;
        CHECK(device_x.allocate(x.size() * sizeof(float)));
        CHECK(device_normed.allocate(x.size() * sizeof(float)));
        CHECK(pair_first.allocate(y_bytes));
        CHECK(pair_second.allocate(y_bytes));
        CHECK(single_first.allocate(y_bytes));
        CHECK(single_second.allocate(y_bytes));
        CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
        const auto* x_ptr = static_cast<const float*>(device_x.data());
        for (const int prepared : {0, 1}) {
            instinct::kernel::cuda::Q4Activation handle;
            const instinct::kernel::cuda::Q4Activation* q4 = nullptr;
            if (prepared == 1) {
                CHECK(instinct::kernel::cuda::rms_norm_q4(
                          x_ptr, norm_ptr, kBatch, in_dim, 1e-5f,
                          static_cast<float*>(device_normed.data()),
                          &handle) == instinct::kernel::cuda::Status::Ok);
                q4 = &handle;
            }
            const auto* input =
                prepared == 1 ? static_cast<const float*>(device_normed.data())
                              : x_ptr;
            CHECK(instinct::kernel::cuda::linear_pair(
                      first, second, instinct::test::kQ4_0,
                      instinct::test::kQ4_0, input, kBatch, out_dim, in_dim,
                      static_cast<float*>(pair_first.data()),
                      static_cast<float*>(pair_second.data()), q4) ==
                  instinct::kernel::cuda::Status::Ok);
            CHECK(instinct::kernel::cuda::linear(
                      first, instinct::test::kQ4_0, input, kBatch, out_dim, in_dim,
                      static_cast<float*>(single_first.data()), q4) ==
                  instinct::kernel::cuda::Status::Ok);
            CHECK(instinct::kernel::cuda::linear(
                      second, instinct::test::kQ4_0, input, kBatch, out_dim, in_dim,
                      static_cast<float*>(single_second.data()), q4) ==
                  instinct::kernel::cuda::Status::Ok);
            std::vector<float> fused_first(kBatch * out_dim);
            std::vector<float> fused_second(kBatch * out_dim);
            std::vector<float> lone_first(kBatch * out_dim);
            std::vector<float> lone_second(kBatch * out_dim);
            CHECK(pair_first.download(fused_first.data(), y_bytes));
            CHECK(pair_second.download(fused_second.data(), y_bytes));
            CHECK(single_first.download(lone_first.data(), y_bytes));
            CHECK(single_second.download(lone_second.data(), y_bytes));
            const bool first_bitwise =
                std::memcmp(fused_first.data(), lone_first.data(), y_bytes) == 0;
            const bool second_bitwise =
                std::memcmp(fused_second.data(), lone_second.data(), y_bytes) == 0;
            std::printf(
                "fused q4 pair (batch %d, %s): arm0=%s arm1=%s\n", kBatch,
                prepared == 1 ? "prepared" : "quantized",
                first_bitwise ? "bitwise" : "DIFF",
                second_bitwise ? "bitwise" : "DIFF");
            CHECK(first_bitwise);
            CHECK(second_bitwise);
        }
    }
    time_batches("q4 narrow pair", weight, out_dim, in_dim, {8},
                 /*with_extra=*/false,
                 [&](const void* w, const float* x, int batch, const float*,
                     float* y) {
                     return instinct::kernel::cuda::linear_pair(
                         w, second, instinct::test::kQ4_0, instinct::test::kQ4_0,
                         x, batch, out_dim, in_dim, y, second_y);
                 });
}

// The pair fuses only while both arms are Q4_0 and the prepared handle carries
// the live workspace generation. Each exit has to behave exactly like the two
// separate dispatches -- or reject exactly as they do -- so a stale activation
// or a future dtype cannot slip through the fused launch. A stale handle is
// rejected rather than silently re-quantized: the fallback dispatches re-validate
// it, which is the same contract the F32 alpha/beta pair's guard round pinned.
void check_q4_pair_guard() {
    using instinct::kernel::cuda::Status;
    constexpr int out_dim = 1024;
    constexpr int in_dim = 5120;
    constexpr int kBatch = 8;
    const auto q4_weight =
        instinct::test::q4_0_data(static_cast<std::size_t>(out_dim) * in_dim);
    const auto q5_weight =
        instinct::test::q5_k_data(static_cast<std::size_t>(out_dim) * in_dim);
    const auto f32_weight =
        instinct::test::f32_data(static_cast<std::size_t>(out_dim) * in_dim, 7, 3);
    const auto x = instinct::test::pattern(static_cast<std::size_t>(kBatch) * in_dim,
                                           9, 4, 17);
    const auto norm = instinct::test::pattern(in_dim, 5, 2, 13);
    const std::size_t y_bytes =
        static_cast<std::size_t>(kBatch) * out_dim * sizeof(float);
    instinct::test::DeviceBuffer device_q4;
    instinct::test::DeviceBuffer device_q5;
    instinct::test::DeviceBuffer device_f32;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_norm;
    instinct::test::DeviceBuffer device_normed;
    instinct::test::DeviceBuffer pair_first;
    instinct::test::DeviceBuffer pair_second;
    instinct::test::DeviceBuffer single_first;
    instinct::test::DeviceBuffer single_second;
    CHECK(device_q4.allocate(q4_weight.size()));
    CHECK(device_q4.upload(q4_weight.data(), q4_weight.size()));
    CHECK(device_q5.allocate(q5_weight.size()));
    CHECK(device_q5.upload(q5_weight.data(), q5_weight.size()));
    CHECK(device_f32.allocate(f32_weight.size()));
    CHECK(device_f32.upload(f32_weight.data(), f32_weight.size()));
    CHECK(device_x.allocate(x.size() * sizeof(float)));
    CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    CHECK(device_normed.allocate(x.size() * sizeof(float)));
    CHECK(pair_first.allocate(y_bytes));
    CHECK(pair_second.allocate(y_bytes));
    CHECK(single_first.allocate(y_bytes));
    CHECK(single_second.allocate(y_bytes));
    const auto* q4 = static_cast<const void*>(device_q4.data());
    const auto* q5 = static_cast<const void*>(device_q5.data());
    const auto* f32 = static_cast<const void*>(device_f32.data());
    const auto* x_ptr = static_cast<const float*>(device_x.data());
    const auto* norm_ptr = static_cast<const float*>(device_norm.data());
    auto* normed = static_cast<float*>(device_normed.data());
    auto* fused_first = static_cast<float*>(pair_first.data());

    // (a) Stale prepared activation: a second quantize bumps the generation, so
    // the pair must reject the saved handle exactly as the single calls do.
    instinct::kernel::cuda::Q4Activation stale;
    instinct::kernel::cuda::Q4Activation fresh;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kBatch, in_dim,
                                              1e-5f, normed, &stale) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kBatch, in_dim,
                                              1e-5f, normed, &fresh) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_pair(
              q4, q4, instinct::test::kQ4_0, instinct::test::kQ4_0, normed, kBatch,
              out_dim, in_dim, fused_first,
              static_cast<float*>(pair_second.data()), &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear(
              q4, instinct::test::kQ4_0, normed, kBatch, out_dim, in_dim,
              static_cast<float*>(single_first.data()), &stale) == Status::Error);
    // The rejection must leave the live handle usable: the fresh pair still
    // fuses and stays bitwise with the fresh singles.
    CHECK(instinct::kernel::cuda::linear_pair(
              q4, q4, instinct::test::kQ4_0, instinct::test::kQ4_0, normed, kBatch,
              out_dim, in_dim, fused_first,
              static_cast<float*>(pair_second.data()), &fresh) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              q4, instinct::test::kQ4_0, normed, kBatch, out_dim, in_dim,
              static_cast<float*>(single_first.data()), &fresh) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              q4, instinct::test::kQ4_0, normed, kBatch, out_dim, in_dim,
              static_cast<float*>(single_second.data()), &fresh) == Status::Ok);
    {
        std::vector<float> a(kBatch * out_dim);
        std::vector<float> b(kBatch * out_dim);
        std::vector<float> c(kBatch * out_dim);
        std::vector<float> d(kBatch * out_dim);
        CHECK(pair_first.download(a.data(), y_bytes));
        CHECK(pair_second.download(b.data(), y_bytes));
        CHECK(single_first.download(c.data(), y_bytes));
        CHECK(single_second.download(d.data(), y_bytes));
        CHECK(std::memcmp(a.data(), c.data(), y_bytes) == 0);
        CHECK(std::memcmp(b.data(), d.data(), y_bytes) == 0);
    }
    std::printf("q4 pair guard exit %-16s rejected as the singles do\n", "stale handle");

    // (b) Differing weight types (Q4_0 + Q5_K, both dp4a) and (c) a non-Q4_0
    // type on both arms must leave the fused path; each reproduces the two
    // separate dispatches bitwise, with and without a prepared activation.
    for (const int prepared : {0, 1}) {
        instinct::kernel::cuda::Q4Activation handle;
        const instinct::kernel::cuda::Q4Activation* q4_handle = nullptr;
        const float* input = x_ptr;
        if (prepared == 1) {
            CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kBatch, in_dim,
                                                      1e-5f, normed,
                                                      &handle) == Status::Ok);
            q4_handle = &handle;
            input = normed;
        }
        for (const int mixed : {0, 1}) {
            const void* first = mixed == 1 ? q4 : f32;
            const void* second = mixed == 1 ? q5 : f32;
            const std::int32_t first_type =
                mixed == 1 ? instinct::test::kQ4_0 : instinct::kernel::kTypeF32;
            const std::int32_t second_type =
                mixed == 1 ? instinct::kernel::kTypeQ5_K
                           : instinct::kernel::kTypeF32;
            CHECK(instinct::kernel::cuda::linear_pair(
                      first, second, first_type, second_type, input, kBatch, out_dim,
                      in_dim, fused_first,
                      static_cast<float*>(pair_second.data()), q4_handle) ==
                  Status::Ok);
            CHECK(instinct::kernel::cuda::linear(
                      first, first_type, input, kBatch, out_dim, in_dim,
                      static_cast<float*>(single_first.data()), q4_handle) ==
                  Status::Ok);
            CHECK(instinct::kernel::cuda::linear(
                      second, second_type, input, kBatch, out_dim, in_dim,
                      static_cast<float*>(single_second.data()), q4_handle) ==
                  Status::Ok);
            std::vector<float> a(kBatch * out_dim);
            std::vector<float> b(kBatch * out_dim);
            std::vector<float> c(kBatch * out_dim);
            std::vector<float> d(kBatch * out_dim);
            CHECK(pair_first.download(a.data(), y_bytes));
            CHECK(pair_second.download(b.data(), y_bytes));
            CHECK(single_first.download(c.data(), y_bytes));
            CHECK(single_second.download(d.data(), y_bytes));
            const bool first_bitwise = std::memcmp(a.data(), c.data(), y_bytes) == 0;
            const bool second_bitwise = std::memcmp(b.data(), d.data(), y_bytes) == 0;
            std::printf("q4 pair guard exit %-16s arm0=%s arm1=%s\n",
                        mixed == 1 ? "mixed types" : "non-Q4_0 type",
                        first_bitwise ? "bitwise" : "DIFF",
                        second_bitwise ? "bitwise" : "DIFF");
            CHECK(first_bitwise);
            CHECK(second_bitwise);
        }
    }
}

// The MLP gate/up pair: [17408, 5120] Q4_0 matrices over one prepared
// activation at the plan's exact 128-token tile, where both rows run the
// bounded 2-way split. The fused entry must be bitwise with
// linear() + linear_silu_mul() on both outputs (prepared and in-call
// quantization), fall back bitwise for a partial chunk and a non-Q4_0 type
// pair, fuse the decode width (seq=1) into one dual-stream launch whose gate
// store is skipped when the call passes no gate buffer, and, with CroqTile
// compiled in, its fused pair row must stay >=2% below the two-call baseline
// (0.396 ms on the clean tree). At the prefill tile the two bounded b3 kernels
// are packed into one grid (grid.y selects the matrix), so the fused entry
// pays one launch and one half-empty tail instead of two.
void check_mlp_gate_up_pair() {
    using instinct::kernel::cuda::Status;
    constexpr int out_dim = 17408;  // Qwen3.8-27B feed_forward_length
    constexpr int in_dim = 5120;    // embedding_length
    constexpr int seq = 128;        // the plan rows' exact prefill width
    const auto gate_weight =
        instinct::test::q4_0_data(static_cast<std::size_t>(out_dim) * in_dim);
    const auto up_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(out_dim) * in_dim, 3);
    // The f16-partials route stores each K-split's sum in f16 (|sum| < 65504,
    // like every f16 accumulator); real 27B activations and weights put the
    // down row's split sums ~1e2-1e3, orders below that limit. Scale the
    // synthetic pattern into the deployment regime so the checks exercise the
    // route instead of f16 saturation.
    auto x = instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim, 9, 4,
                                     17);
    for (float& value : x) value *= 1e-4f;
    const auto norm = instinct::test::pattern(in_dim, 5, 2, 13);
    const std::size_t y_bytes =
        static_cast<std::size_t>(seq) * out_dim * sizeof(float);

    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_up;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_norm;
    instinct::test::DeviceBuffer device_normed;
    instinct::test::DeviceBuffer fused_gate;
    instinct::test::DeviceBuffer fused_up;
    instinct::test::DeviceBuffer ref_gate;
    instinct::test::DeviceBuffer ref_up;
    CHECK(device_gate.allocate(gate_weight.size()));
    CHECK(device_gate.upload(gate_weight.data(), gate_weight.size()));
    CHECK(device_up.allocate(up_weight.size()));
    CHECK(device_up.upload(up_weight.data(), up_weight.size()));
    CHECK(device_x.allocate(x.size() * sizeof(float)));
    CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    CHECK(device_normed.allocate(x.size() * sizeof(float)));
    CHECK(fused_gate.allocate(y_bytes));
    CHECK(fused_up.allocate(y_bytes));
    CHECK(ref_gate.allocate(y_bytes));
    CHECK(ref_up.allocate(y_bytes));
    const auto* gate_ptr = static_cast<const void*>(device_gate.data());
    const auto* up_ptr = static_cast<const void*>(device_up.data());
    const auto* x_ptr = static_cast<const float*>(device_x.data());
    const auto* norm_ptr = static_cast<const float*>(device_norm.data());
    auto* normed = static_cast<float*>(device_normed.data());
    auto* fused_gate_ptr = static_cast<float*>(fused_gate.data());
    auto* fused_up_ptr = static_cast<float*>(fused_up.data());
    auto* ref_gate_ptr = static_cast<float*>(ref_gate.data());
    auto* ref_up_ptr = static_cast<float*>(ref_up.data());

    // The two outputs land in the same buffers for every case, so the byte
    // count selects the rows each case wrote.
    auto compare = [&](const char* name, std::size_t bytes) {
        std::vector<float> fg(bytes / sizeof(float));
        std::vector<float> fu(bytes / sizeof(float));
        std::vector<float> rg(bytes / sizeof(float));
        std::vector<float> ru(bytes / sizeof(float));
        CHECK(fused_gate.download(fg.data(), bytes));
        CHECK(fused_up.download(fu.data(), bytes));
        CHECK(ref_gate.download(rg.data(), bytes));
        CHECK(ref_up.download(ru.data(), bytes));
        const bool gate_bitwise = std::memcmp(fg.data(), rg.data(), bytes) == 0;
        const bool up_bitwise = std::memcmp(fu.data(), ru.data(), bytes) == 0;
        std::printf("mlp gate/up pair %-16s gate=%s up=%s\n", name,
                    gate_bitwise ? "bitwise" : "DIFF",
                    up_bitwise ? "bitwise" : "DIFF");
        CHECK(gate_bitwise);
        CHECK(up_bitwise);
    };

    // (a) The deployed shape with the prepared activation the model passes:
    // both outputs bitwise with the two routed calls.
    instinct::kernel::cuda::Q4Activation handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, seq, in_dim, 1e-5f,
                                              normed, &handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              normed, seq, out_dim, in_dim, fused_gate_ptr, fused_up_ptr,
              &handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              gate_ptr, instinct::test::kQ4_0, normed, seq, out_dim, in_dim,
              ref_gate_ptr, &handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_silu_mul(
              up_ptr, instinct::test::kQ4_0, normed, seq, out_dim, in_dim,
              ref_gate_ptr, ref_up_ptr, &handle) == Status::Ok);
    compare("prepared", y_bytes);

    // (a.1) The pre-norm's producer tile: at the prefill tile the norm fills
    // the pair's f16 activation itself (bitwise with the q8 -> f16 staging) and
    // the routed pair consumes it instead of staging. The tile-driven pair must
    // stay bitwise with the two routed calls above, with and without a prepared
    // q8 handle; a dead or shape-mismatched tile must fall back to the pair's
    // own staging, also bitwise.
    instinct::test::DeviceBuffer device_tile;
    CHECK(device_tile.allocate(static_cast<std::size_t>(seq) * in_dim *
                               sizeof(std::uint16_t)));
    instinct::kernel::cuda::F16Activation produced;
    produced.data = device_tile.data();
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, seq, in_dim, 1e-5f,
                                              normed, nullptr,
                                              &produced) == Status::Ok);
    CHECK(produced.seq == seq);
    CHECK(produced.in_dim == in_dim);
    CHECK(produced.data == device_tile.data());
    auto pair_with = [&](const instinct::kernel::cuda::Q4Activation* prepared,
                         const instinct::kernel::cuda::F16Activation* tile) {
        return instinct::kernel::cuda::linear_gate_up(
            gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
            normed, seq, out_dim, in_dim, fused_gate_ptr, fused_up_ptr, prepared,
            /*swiglu=*/nullptr, /*down_type=*/-1, tile);
    };
    CHECK(pair_with(nullptr, &produced) == Status::Ok);
    compare("producer tile", y_bytes);
    CHECK(pair_with(&handle, &produced) == Status::Ok);
    compare("tile + q8", y_bytes);
    instinct::kernel::cuda::F16Activation dead;
    CHECK(pair_with(nullptr, &dead) == Status::Ok);
    compare("dead tile", y_bytes);
    instinct::kernel::cuda::F16Activation mismatched = produced;
    mismatched.in_dim = in_dim / 2;
    CHECK(pair_with(nullptr, &mismatched) == Status::Ok);
    compare("mismatched tile", y_bytes);
    std::printf("mlp gate/up pair producer tile consumed, dead/mismatched "
                "staged (bitwise)\n");
#if defined(INSTINCT_WITH_CROQTILE)
    // Prove the arm consumed the tile instead of staging: the call names a
    // different f32 buffer as x, so a fallback would quantize that buffer and
    // miss the q8-staged reference. Only the arm route can stay bitwise here.
    const std::size_t x_bytes = static_cast<std::size_t>(seq) * in_dim *
                                sizeof(float);
    const auto other = instinct::test::pattern(
        static_cast<std::size_t>(seq) * in_dim, 5, 1, 3);
    instinct::test::DeviceBuffer device_other;
    CHECK(device_other.allocate(x_bytes));
    CHECK(device_other.upload(other.data(), x_bytes));
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              static_cast<const float*>(device_other.data()), seq, out_dim,
              in_dim, fused_gate_ptr, fused_up_ptr, nullptr, /*swiglu=*/nullptr,
              /*down_type=*/-1, &produced) == Status::Ok);
    compare("tile over x", y_bytes);
    std::printf("mlp gate/up pair producer tile consumed over a different x\n");
#endif

    // (b) No prepared handle: the in-call quantization must match too.
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              x_ptr, seq, out_dim, in_dim, fused_gate_ptr, fused_up_ptr,
              nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              gate_ptr, instinct::test::kQ4_0, x_ptr, seq, out_dim, in_dim,
              ref_gate_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_silu_mul(
              up_ptr, instinct::test::kQ4_0, x_ptr, seq, out_dim, in_dim,
              ref_gate_ptr, ref_up_ptr, nullptr) == Status::Ok);
    compare("quantized", y_bytes);

    // (c) A partial chunk (60 tokens) is not a plan row, so both sides take the
    // generic dispatches; the pair entry must stay their drop-in.
    constexpr int kTail = 60;
    const auto tail = instinct::test::pattern(
        static_cast<std::size_t>(kTail) * in_dim, 7, 3, 11);
    instinct::test::DeviceBuffer device_tail;
    CHECK(device_tail.allocate(tail.size() * sizeof(float)));
    CHECK(device_tail.upload(tail.data(), tail.size() * sizeof(float)));
    const auto* tail_ptr = static_cast<const float*>(device_tail.data());
    instinct::kernel::cuda::Q4Activation tail_handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(tail_ptr, norm_ptr, kTail, in_dim,
                                              1e-5f, normed,
                                              &tail_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              normed, kTail, out_dim, in_dim, fused_gate_ptr, fused_up_ptr,
              &tail_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              gate_ptr, instinct::test::kQ4_0, normed, kTail, out_dim, in_dim,
              ref_gate_ptr, &tail_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_silu_mul(
              up_ptr, instinct::test::kQ4_0, normed, kTail, out_dim, in_dim,
              ref_gate_ptr, ref_up_ptr, &tail_handle) == Status::Ok);
    compare("partial chunk", static_cast<std::size_t>(kTail) * out_dim *
                                 sizeof(float));

    // (d) A non-Q4_0 type pair leaves the fused route; the two generic
    // dispatches are reproduced bitwise.
    constexpr int kSmallOut = 512;
    constexpr int kSmallIn = 512;
    constexpr int kSmallSeq = 8;
    const auto q5_weight = instinct::test::q5_k_data(
        static_cast<std::size_t>(kSmallOut) * kSmallIn);
    const auto small_x = instinct::test::pattern(
        static_cast<std::size_t>(kSmallSeq) * kSmallIn, 5, 2, 9);
    instinct::test::DeviceBuffer device_q5;
    instinct::test::DeviceBuffer device_small_x;
    CHECK(device_q5.allocate(q5_weight.size()));
    CHECK(device_q5.upload(q5_weight.data(), q5_weight.size()));
    CHECK(device_small_x.allocate(small_x.size() * sizeof(float)));
    CHECK(device_small_x.upload(small_x.data(), small_x.size() * sizeof(float)));
    const auto* q5_ptr = static_cast<const void*>(device_q5.data());
    const auto* small_x_ptr = static_cast<const float*>(device_small_x.data());
    CHECK(instinct::kernel::cuda::linear_gate_up(
              q5_ptr, q5_ptr, instinct::kernel::kTypeQ5_K,
              instinct::kernel::kTypeQ5_K, small_x_ptr, kSmallSeq, kSmallOut,
              kSmallIn, fused_gate_ptr, fused_up_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              q5_ptr, instinct::kernel::kTypeQ5_K, small_x_ptr, kSmallSeq,
              kSmallOut, kSmallIn, ref_gate_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_silu_mul(
              q5_ptr, instinct::kernel::kTypeQ5_K, small_x_ptr, kSmallSeq,
              kSmallOut, kSmallIn, ref_gate_ptr, ref_up_ptr, nullptr) ==
          Status::Ok);
    compare("non-Q4_0 pair", static_cast<std::size_t>(kSmallSeq) * kSmallOut *
                                sizeof(float));

    // (e) A stale prepared handle is rejected exactly as the single calls do.
    instinct::kernel::cuda::Q4Activation stale;
    instinct::kernel::cuda::Q4Activation fresh;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, seq, in_dim, 1e-5f,
                                              normed, &stale) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, seq, in_dim, 1e-5f,
                                              normed, &fresh) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              normed, seq, out_dim, in_dim, fused_gate_ptr, fused_up_ptr,
              &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear(
              gate_ptr, instinct::test::kQ4_0, normed, seq, out_dim, in_dim,
              ref_gate_ptr, &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear_silu_mul(
              up_ptr, instinct::test::kQ4_0, normed, seq, out_dim, in_dim,
              ref_gate_ptr, ref_up_ptr, &stale) == Status::Error);
    std::printf("mlp gate/up pair stale handle rejected as the singles do\n");

    // (k) The decode width (seq=1) has no plan row: the entry fuses the two
    // single-row dp4a tiles into one launch, where each warp reads the token
    // row's activation unit once for both matrices and silus the in-register
    // gate sum. Both outputs stay bitwise with the two calls, with and without
    // a prepared handle, and a null gate buffer leaves the gate store out.
    constexpr int kDecode = 1;
    const std::size_t decode_bytes =
        static_cast<std::size_t>(kDecode) * out_dim * sizeof(float);
    instinct::kernel::cuda::Q4Activation decode_handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kDecode, in_dim,
                                              1e-5f, normed,
                                              &decode_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              normed, kDecode, out_dim, in_dim, fused_gate_ptr, fused_up_ptr,
              &decode_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              gate_ptr, instinct::test::kQ4_0, normed, kDecode, out_dim, in_dim,
              ref_gate_ptr, &decode_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_silu_mul(
              up_ptr, instinct::test::kQ4_0, normed, kDecode, out_dim, in_dim,
              ref_gate_ptr, ref_up_ptr, &decode_handle) == Status::Ok);
    compare("decode prepared", decode_bytes);

    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              x_ptr, kDecode, out_dim, in_dim, fused_gate_ptr, fused_up_ptr,
              nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              gate_ptr, instinct::test::kQ4_0, x_ptr, kDecode, out_dim, in_dim,
              ref_gate_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_silu_mul(
              up_ptr, instinct::test::kQ4_0, x_ptr, kDecode, out_dim, in_dim,
              ref_gate_ptr, ref_up_ptr, nullptr) == Status::Ok);
    compare("decode quantized", decode_bytes);

    // The deployed decode call passes no gate buffer: the up output must still
    // be bitwise and the gate tensor must survive untouched.
    const auto gate_sentinel =
        instinct::test::pattern(static_cast<std::size_t>(out_dim), 11, 3, 5);
    CHECK(fused_gate.upload(gate_sentinel.data(), decode_bytes));
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              x_ptr, kDecode, out_dim, in_dim, nullptr, fused_up_ptr,
              nullptr) == Status::Ok);
    {
        std::vector<float> fused(static_cast<std::size_t>(out_dim));
        std::vector<float> gate_bytes(fused.size());
        std::vector<float> routed(fused.size());
        CHECK(fused_up.download(fused.data(), decode_bytes));
        CHECK(fused_gate.download(gate_bytes.data(), decode_bytes));
        CHECK(ref_up.download(routed.data(), decode_bytes));
        const bool up_bitwise =
            std::memcmp(fused.data(), routed.data(), decode_bytes) == 0;
        const bool gate_untouched =
            std::memcmp(gate_bytes.data(), gate_sentinel.data(), decode_bytes) == 0;
        std::printf("mlp gate/up pair %-16s up=%s gate_store=%s\n",
                    "decode null gate", up_bitwise ? "bitwise" : "DIFF",
                    gate_untouched ? "skipped" : "WROTE");
        CHECK(up_bitwise);
        CHECK(gate_untouched);
    }

    // (l) The multi-token decode widths (seq=2..4) run the dual-matrix Rows=4
    // tile: one warp covers gate and up rows over the shared activation tile,
    // applies the SiluMul link in register, and skips the gate store when no
    // gate buffer is passed. Both outputs must stay bitwise with the two
    // dispatches with and without a prepared handle.
    for (const int width : {2, 3, 4}) {
        const std::size_t width_bytes =
            static_cast<std::size_t>(width) * out_dim * sizeof(float);
        char label[32];
        instinct::kernel::cuda::Q4Activation width_handle;
        CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, width, in_dim,
                                                  1e-5f, normed,
                                                  &width_handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_gate_up(
                  gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
                  normed, width, out_dim, in_dim, fused_gate_ptr, fused_up_ptr,
                  &width_handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  gate_ptr, instinct::test::kQ4_0, normed, width, out_dim, in_dim,
                  ref_gate_ptr, &width_handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_silu_mul(
                  up_ptr, instinct::test::kQ4_0, normed, width, out_dim, in_dim,
                  ref_gate_ptr, ref_up_ptr, &width_handle) == Status::Ok);
        std::snprintf(label, sizeof(label), "width%d prepared", width);
        compare(label, width_bytes);

        CHECK(instinct::kernel::cuda::linear_gate_up(
                  gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
                  x_ptr, width, out_dim, in_dim, fused_gate_ptr, fused_up_ptr,
                  nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  gate_ptr, instinct::test::kQ4_0, x_ptr, width, out_dim, in_dim,
                  ref_gate_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_silu_mul(
                  up_ptr, instinct::test::kQ4_0, x_ptr, width, out_dim, in_dim,
                  ref_gate_ptr, ref_up_ptr, nullptr) == Status::Ok);
        std::snprintf(label, sizeof(label), "width%d quantized", width);
        compare(label, width_bytes);

        const auto width_sentinel = instinct::test::pattern(
            static_cast<std::size_t>(width) * out_dim, 11, 3, 5);
        CHECK(fused_gate.upload(width_sentinel.data(), width_bytes));
        CHECK(instinct::kernel::cuda::linear_gate_up(
                  gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
                  x_ptr, width, out_dim, in_dim, nullptr, fused_up_ptr,
                  nullptr) == Status::Ok);
        std::vector<float> fused(static_cast<std::size_t>(width) * out_dim);
        std::vector<float> gate_rows(fused.size());
        std::vector<float> routed(fused.size());
        CHECK(fused_up.download(fused.data(), width_bytes));
        CHECK(fused_gate.download(gate_rows.data(), width_bytes));
        CHECK(ref_up.download(routed.data(), width_bytes));
        const bool up_bitwise =
            std::memcmp(fused.data(), routed.data(), width_bytes) == 0;
        const bool gate_untouched =
            std::memcmp(gate_rows.data(), width_sentinel.data(), width_bytes) == 0;
        std::snprintf(label, sizeof(label), "width%d null gate", width);
        std::printf("mlp gate/up pair %-16s up=%s gate_store=%s\n", label,
                    up_bitwise ? "bitwise" : "DIFF",
                    gate_untouched ? "skipped" : "WROTE");
        CHECK(up_bitwise);
        CHECK(gate_untouched);
    }

#if defined(INSTINCT_WITH_CROQTILE)
    // Event timing for one call sequence: the public entries finish the launch
    // per call, so defer the stream sync and let the window measure kernels.
    auto time_calls = [&](auto&& run) {
        for (int warmup = 0; warmup < 2; ++warmup) CHECK(run() == Status::Ok);
        cudaEvent_t start;
        cudaEvent_t stop;
        CHECK(cudaEventCreate(&start) == cudaSuccess);
        CHECK(cudaEventCreate(&stop) == cudaSuccess);
        constexpr int kReps = 10;
        {
            instinct::kernel::cuda::DeferSync defer;
            CHECK(cudaEventRecord(start) == cudaSuccess);
            for (int rep = 0; rep < kReps; ++rep) CHECK(run() == Status::Ok);
            CHECK(cudaEventRecord(stop) == cudaSuccess);
            CHECK(cudaEventSynchronize(stop) == cudaSuccess);
        }
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop) == cudaSuccess);
        CHECK(cudaEventDestroy(start) == cudaSuccess);
        CHECK(cudaEventDestroy(stop) == cudaSuccess);
        return ms / kReps;
    };

    // (g) The deployed MLP chain: the pair runs with no gate buffer and fills
    // the f16 swiglu handoff, and the down row consumes it as its prepared
    // activation. The f32 up stays bitwise with the two routed calls; the down
    // row (f16 tiles instead of the q8 round trip) stays inside the 5e-3 band
    // of the Default dp4a path and prints its sentinel.
    constexpr int kDownOut = 5120;  // hidden
    const auto down_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kDownOut) * out_dim);
    const auto residual = instinct::test::pattern(
        static_cast<std::size_t>(seq) * kDownOut, 3, 5, 17);
    const std::size_t down_bytes =
        static_cast<std::size_t>(seq) * kDownOut * sizeof(float);
    instinct::test::DeviceBuffer device_down;
    instinct::test::DeviceBuffer device_residual;
    instinct::test::DeviceBuffer down_default;
    instinct::test::DeviceBuffer down_f16;
    instinct::test::DeviceBuffer down_staged;
    CHECK(device_down.allocate(down_weight.size()));
    CHECK(device_down.upload(down_weight.data(), down_weight.size()));
    CHECK(device_residual.allocate(residual.size() * sizeof(float)));
    CHECK(device_residual.upload(residual.data(),
                                 residual.size() * sizeof(float)));
    CHECK(down_default.allocate(down_bytes));
    CHECK(down_f16.allocate(down_bytes));
    CHECK(down_staged.allocate(down_bytes));
    const auto* down_ptr = static_cast<const void*>(device_down.data());
    const auto* residual_ptr = static_cast<const float*>(device_residual.data());
    auto* down_default_ptr = static_cast<float*>(down_default.data());
    auto* down_f16_ptr = static_cast<float*>(down_f16.data());
    auto* down_staged_ptr = static_cast<float*>(down_staged.data());

    instinct::kernel::cuda::F16Activation swiglu;
    instinct::kernel::cuda::Q4Activation live;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, seq, in_dim, 1e-5f,
                                              normed, &live) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              normed, seq, out_dim, in_dim, /*gate_y=*/nullptr, fused_up_ptr,
              &live, &swiglu) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              gate_ptr, instinct::test::kQ4_0, normed, seq, out_dim, in_dim,
              ref_gate_ptr, &live) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_silu_mul(
              up_ptr, instinct::test::kQ4_0, normed, seq, out_dim, in_dim,
              ref_gate_ptr, ref_up_ptr, &live) == Status::Ok);
    {
        std::vector<float> fused(static_cast<std::size_t>(seq) * out_dim);
        std::vector<float> routed(fused.size());
        CHECK(fused_up.download(fused.data(), y_bytes));
        CHECK(ref_up.download(routed.data(), y_bytes));
        const bool up_bitwise =
            std::memcmp(fused.data(), routed.data(), y_bytes) == 0;
        std::printf("mlp gate/up pair f16 handoff    up=%s\n",
                    up_bitwise ? "bitwise" : "DIFF");
        CHECK(up_bitwise);
    }
    CHECK(swiglu.seq == seq);
    CHECK(swiglu.in_dim == out_dim);
    CHECK(swiglu.generation != 0);

    // The Default dp4a down row is the band reference; the arm's f16 path
    // skips the q8 round trip the staged path pays. The no-handle call is the
    // staged arm path, so its result is the stale-handle contract's reference.
    instinct::kernel::plan::set_forced_arm(instinct::kernel::plan::Arm::Default);
    CHECK(instinct::kernel::cuda::linear_residual(
              down_ptr, instinct::test::kQ4_0, fused_up_ptr, seq, kDownOut,
              out_dim, residual_ptr, down_default_ptr) == Status::Ok);
    instinct::kernel::plan::clear_forced_arm();
    CHECK(instinct::kernel::cuda::linear_residual(
              down_ptr, instinct::test::kQ4_0, fused_up_ptr, seq, kDownOut,
              out_dim, residual_ptr, down_f16_ptr, &swiglu) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_residual(
              down_ptr, instinct::test::kQ4_0, fused_up_ptr, seq, kDownOut,
              out_dim, residual_ptr, down_staged_ptr, nullptr) == Status::Ok);
    {
        std::vector<float> reference(static_cast<std::size_t>(seq) * kDownOut);
        std::vector<float> f16(static_cast<std::size_t>(seq) * kDownOut);
        std::vector<float> staged(reference.size());
        CHECK(down_default.download(reference.data(), down_bytes));
        CHECK(down_f16.download(f16.data(), down_bytes));
        CHECK(down_staged.download(staged.data(), down_bytes));
        double max_abs = 0.0;
        for (float value : reference) {
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(value)));
        }
        const double diff = instinct::test::max_abs_diff(f16, reference);
        std::printf(
            "mlp down f16 handoff 128/5120/17408: max_abs_diff=%.6g "
            "max_abs=%.6g\n",
            diff, max_abs);
        CHECK(diff <= 5e-3 * std::max(max_abs, 1.0));

        // (h) A dead or shape-mismatched f16 handle is ignored: the row stages
        // from the f32 input bitwise like the no-handle call, so a stale tile
        // is never consumed.
        instinct::kernel::cuda::F16Activation wrong = swiglu;
        wrong.generation = 0;
        CHECK(instinct::kernel::cuda::linear_residual(
                  down_ptr, instinct::test::kQ4_0, fused_up_ptr, seq, kDownOut,
                  out_dim, residual_ptr, down_f16_ptr, &wrong) == Status::Ok);
        CHECK(down_f16.download(f16.data(), down_bytes));
        CHECK(std::memcmp(f16.data(), staged.data(), down_bytes) == 0);
        wrong = swiglu;
        wrong.seq = seq / 2;
        CHECK(instinct::kernel::cuda::linear_residual(
                  down_ptr, instinct::test::kQ4_0, fused_up_ptr, seq, kDownOut,
                  out_dim, residual_ptr, down_f16_ptr, &wrong) == Status::Ok);
        CHECK(down_f16.download(f16.data(), down_bytes));
        CHECK(std::memcmp(f16.data(), staged.data(), down_bytes) == 0);
        std::printf("mlp down f16 handoff stale handle ignored (staged, "
                    "bitwise)\n");
    }

    // The f16 handoff must remove the down row's staging pass: time the
    // consumed-handle row beside the staged (no-handle) row. The staged path
    // now pays one fused f32->f16 pass instead of the old quantize + stage
    // round trip, so the handoff skips one pass, not two; the bar is calibrated
    // to the measured 5-6% (0.165 vs 0.174 ms) with room for timing noise.
    auto run_down_staged = [&]() {
        return instinct::kernel::cuda::linear_residual(
            down_ptr, instinct::test::kQ4_0, fused_up_ptr, seq, kDownOut, out_dim,
            residual_ptr, down_staged_ptr, nullptr);
    };
    auto run_down_f16 = [&]() {
        return instinct::kernel::cuda::linear_residual(
            down_ptr, instinct::test::kQ4_0, fused_up_ptr, seq, kDownOut, out_dim,
            residual_ptr, down_f16_ptr, &swiglu);
    };
    const double down_staged_ms = time_calls(run_down_staged);
    const double down_f16_ms = time_calls(run_down_f16);
    std::printf("mlp down row 128/5120/17408: staged=%.3f ms f16_handoff=%.3f "
                "ms speedup=%.2fx\n",
                down_staged_ms, down_f16_ms, down_staged_ms / down_f16_ms);
    CHECK(down_f16_ms <= down_staged_ms * 0.98);

    // (i) The deployed chain drops the f32 up: with the down row's type the
    // pair writes only the f16 tile when that down key resolves to the arm and
    // the type is f16-capable. A sentinel preloaded into the up buffer must
    // survive untouched on the skip; a non-f16 down type (the guard) must keep
    // the f32 path bitwise with the two calls.
    // The down-row timings above re-quantized the activation, so take a fresh
    // prepared handle for the fed pair calls here.
    instinct::kernel::cuda::Q4Activation live_skip;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, seq, in_dim, 1e-5f,
                                              normed, &live_skip) == Status::Ok);
    const auto sentinel = instinct::test::pattern(
        static_cast<std::size_t>(seq) * out_dim, 11, 3, 5);
    instinct::test::DeviceBuffer skip_up;
    CHECK(skip_up.allocate(y_bytes));
    auto* skip_up_ptr = static_cast<float*>(skip_up.data());
    auto up_equals_sentinel = [&]() {
        std::vector<float> stored(static_cast<std::size_t>(seq) * out_dim);
        CHECK(skip_up.download(stored.data(), y_bytes));
        return std::memcmp(stored.data(), sentinel.data(), y_bytes) == 0;
    };
    // (i.a) Guard: F32 is not f16-capable, so the down key cannot take the
    // tile and the pair writes the f32 up exactly as before.
    CHECK(skip_up.upload(sentinel.data(), y_bytes));
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              normed, seq, out_dim, in_dim, nullptr, skip_up_ptr, &live_skip,
              &swiglu, instinct::kernel::kTypeF32) == Status::Ok);
    {
        std::vector<float> written(static_cast<std::size_t>(seq) * out_dim);
        std::vector<float> routed(written.size());
        CHECK(skip_up.download(written.data(), y_bytes));
        CHECK(ref_up.download(routed.data(), y_bytes));
        // The reference up is from the two routed calls; ref_up still holds
        // the (g) pair's bitwise-equal result.
        const bool bitwise =
            std::memcmp(written.data(), routed.data(), y_bytes) == 0;
        std::printf("mlp gate/up pair guard (f32 down) up=%s\n",
                    bitwise ? "bitwise" : "DIFF");
        CHECK(bitwise);
    }
    // (i.b) A Q4_0 down row routes to the arm, so the pair skips the f32 up
    // store and only the f16 tile is written.
    CHECK(skip_up.upload(sentinel.data(), y_bytes));
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              normed, seq, out_dim, in_dim, nullptr, skip_up_ptr, &live_skip,
              &swiglu, instinct::test::kQ4_0) == Status::Ok);
    CHECK(up_equals_sentinel());
    std::printf("mlp gate/up pair skip_up: f32 up untouched, f16 tile live\n");

    // (j) The Q4_1 down rows consume the same tile: the staged path pays the
    // f32->q8->f16 round trip, the f16 handoff does not.
    const auto down_q41_weight = instinct::test::q4_1_data(
        static_cast<std::size_t>(kDownOut) * out_dim);
    instinct::test::DeviceBuffer device_down_q41;
    instinct::test::DeviceBuffer q41_default;
    instinct::test::DeviceBuffer q41_f16;
    instinct::test::DeviceBuffer q41_staged;
    CHECK(device_down_q41.allocate(down_q41_weight.size()));
    CHECK(device_down_q41.upload(down_q41_weight.data(),
                                 down_q41_weight.size()));
    CHECK(q41_default.allocate(down_bytes));
    CHECK(q41_f16.allocate(down_bytes));
    CHECK(q41_staged.allocate(down_bytes));
    const auto* down_q41_ptr =
        static_cast<const void*>(device_down_q41.data());
    auto* q41_default_ptr = static_cast<float*>(q41_default.data());
    auto* q41_f16_ptr = static_cast<float*>(q41_f16.data());
    auto* q41_staged_ptr = static_cast<float*>(q41_staged.data());

    // A Q4_1 down key routes to the arm too, so the pair skips the f32 up.
    instinct::kernel::cuda::F16Activation swiglu_q41;
    CHECK(skip_up.upload(sentinel.data(), y_bytes));
    CHECK(instinct::kernel::cuda::linear_gate_up(
              gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0,
              normed, seq, out_dim, in_dim, nullptr, skip_up_ptr, &live_skip,
              &swiglu_q41, instinct::kernel::kTypeQ4_1) == Status::Ok);
    CHECK(up_equals_sentinel());

    // The Default dp4a Q4_1 row is the band reference (input: the two calls'
    // swiglu, bitwise with the tile); the staged path is the row baseline.
    instinct::kernel::plan::set_forced_arm(instinct::kernel::plan::Arm::Default);
    CHECK(instinct::kernel::cuda::linear_residual(
              down_q41_ptr, instinct::kernel::kTypeQ4_1, ref_up_ptr, seq,
              kDownOut, out_dim, residual_ptr, q41_default_ptr) == Status::Ok);
    instinct::kernel::plan::clear_forced_arm();
    CHECK(instinct::kernel::cuda::linear_residual(
              down_q41_ptr, instinct::kernel::kTypeQ4_1, ref_up_ptr, seq,
              kDownOut, out_dim, residual_ptr, q41_f16_ptr, &swiglu_q41) ==
          Status::Ok);
    CHECK(instinct::kernel::cuda::linear_residual(
              down_q41_ptr, instinct::kernel::kTypeQ4_1, ref_up_ptr, seq,
              kDownOut, out_dim, residual_ptr, q41_staged_ptr, nullptr) ==
          Status::Ok);
    {
        std::vector<float> reference(static_cast<std::size_t>(seq) * kDownOut);
        std::vector<float> f16(static_cast<std::size_t>(seq) * kDownOut);
        std::vector<float> staged(reference.size());
        CHECK(q41_default.download(reference.data(), down_bytes));
        CHECK(q41_f16.download(f16.data(), down_bytes));
        CHECK(q41_staged.download(staged.data(), down_bytes));
        double max_abs = 0.0;
        for (float value : reference) {
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(value)));
        }
        const double diff = instinct::test::max_abs_diff(f16, reference);
        std::printf(
            "mlp q4_1 down f16 handoff 128/5120/17408: max_abs_diff=%.6g "
            "max_abs=%.6g\n",
            diff, max_abs);
        CHECK(diff <= 5e-3 * std::max(max_abs, 1.0));
    }
    auto run_q41_staged = [&]() {
        return instinct::kernel::cuda::linear_residual(
            down_q41_ptr, instinct::kernel::kTypeQ4_1, ref_up_ptr, seq, kDownOut,
            out_dim, residual_ptr, q41_staged_ptr, nullptr);
    };
    auto run_q41_f16 = [&]() {
        return instinct::kernel::cuda::linear_residual(
            down_q41_ptr, instinct::kernel::kTypeQ4_1, ref_up_ptr, seq, kDownOut,
            out_dim, residual_ptr, q41_f16_ptr, &swiglu_q41);
    };
    const double q41_staged_ms = time_calls(run_q41_staged);
    const double q41_f16_ms = time_calls(run_q41_f16);
    std::printf("mlp q4_1 down row 128/5120/17408: staged=%.3f ms "
                "f16_handoff=%.3f ms speedup=%.2fx\n",
                q41_staged_ms, q41_f16_ms, q41_staged_ms / q41_f16_ms);
    // Same recalibration as the Q4_0 row: the staged path now runs one fused
    // staging pass, and the measured handoff advantage is 5-6%.
    CHECK(q41_f16_ms <= q41_staged_ms * 0.98);

    // (f) Pair timing on the deployed shape with a live prepared handle: the
    // fused entry saves one staging, the gate re-read and one launch. Without
    // CroqTile the entry only runs the two dispatches, so there is nothing to
    // measure or assert here.
    instinct::kernel::cuda::Q4Activation timed;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, seq, in_dim, 1e-5f,
                                              normed, &timed) == Status::Ok);
    auto run_two = [&]() {
        Status status = instinct::kernel::cuda::linear(
            gate_ptr, instinct::test::kQ4_0, normed, seq, out_dim, in_dim,
            ref_gate_ptr, &timed);
        if (status == Status::Ok) {
            status = instinct::kernel::cuda::linear_silu_mul(
                up_ptr, instinct::test::kQ4_0, normed, seq, out_dim, in_dim,
                ref_gate_ptr, ref_up_ptr, &timed);
        }
        return status;
    };
    // The deployed call: no gate buffer, the pair's f16 out-handle, and the
    // Q4_0 down type, so the f32 up store is skipped whenever the down row
    // consumes the tile.
    instinct::kernel::cuda::F16Activation timed_swiglu;
    auto run_fused = [&]() {
        return instinct::kernel::cuda::linear_gate_up(
            gate_ptr, up_ptr, instinct::test::kQ4_0, instinct::test::kQ4_0, normed,
            seq, out_dim, in_dim, nullptr, fused_up_ptr, &timed, &timed_swiglu,
            instinct::test::kQ4_0);
    };
    const double two_ms = time_calls(run_two);
    const double fused_ms = time_calls(run_fused);
    std::printf(
        "mlp gate/up pair 128/17408/5120: two_calls=%.3f ms fused=%.3f ms "
        "speedup=%.2fx\n",
        two_ms, fused_ms, two_ms / fused_ms);
    // The fused entry saves one activation staging, one launch (the two
    // matrices share one packed grid), the up combine's gate re-read and (with
    // the down type) the f32 gate/up stores; the round's row gate rides on the
    // printed row, so pin a 2 us floor here rather than a ratio the window
    // noise can cross.
    CHECK(fused_ms <= two_ms - 0.002);

    // (g.1) Partial prefill chunks whose width is a multiple of 32 share the
    // padded split2 f16-partials pair and paired swiglu combine (the combine
    // launches seq/32 token tiles and the down row consumes the same f16 tile
    // through its partial f16-partials arm). Gate/up/swiglu outputs must stay
    // bitwise with the two routed calls and the down handoff must keep the
    // existing band for prepared and staged activations.
    for (const int part_seq : {32, 64}) {
        auto chunk_x = instinct::test::pattern(
            static_cast<std::size_t>(part_seq) * in_dim, 9, 4, 17);
        for (float& value : chunk_x) value *= 1e-4f;
        CHECK(device_x.upload(chunk_x.data(),
                              chunk_x.size() * sizeof(float)));
        for (const int prepared : {1, 0}) {
            instinct::kernel::cuda::Q4Activation chunk_handle;
            const instinct::kernel::cuda::Q4Activation* handle = nullptr;
            const float* input = x_ptr;
            if (prepared == 1) {
                CHECK(instinct::kernel::cuda::rms_norm_q4(
                          x_ptr, norm_ptr, part_seq, in_dim, 1e-5f, normed,
                          &chunk_handle) == Status::Ok);
                handle = &chunk_handle;
                input = normed;
            }
            instinct::kernel::cuda::F16Activation chunk_swiglu;
            CHECK(instinct::kernel::cuda::linear_gate_up(
                      gate_ptr, up_ptr, instinct::test::kQ4_0,
                      instinct::test::kQ4_0, input, part_seq, out_dim, in_dim,
                      fused_gate_ptr, fused_up_ptr, handle, &chunk_swiglu,
                      /*down_type=*/-1) == Status::Ok);
            CHECK(instinct::kernel::cuda::linear(
                      gate_ptr, instinct::test::kQ4_0, input, part_seq, out_dim,
                      in_dim, ref_gate_ptr, handle) == Status::Ok);
            CHECK(instinct::kernel::cuda::linear_silu_mul(
                      up_ptr, instinct::test::kQ4_0, input, part_seq, out_dim,
                      in_dim, ref_gate_ptr, ref_up_ptr, handle) == Status::Ok);
            char label[32];
            std::snprintf(label, sizeof(label), "seq%d %s", part_seq,
                          prepared == 1 ? "prep" : "staged");
            compare(label, static_cast<std::size_t>(part_seq) * out_dim *
                               sizeof(float));
            CHECK(chunk_swiglu.seq == part_seq);
            CHECK(chunk_swiglu.in_dim == out_dim);
            CHECK(chunk_swiglu.generation != 0);

            instinct::kernel::plan::set_forced_arm(
                instinct::kernel::plan::Arm::Default);
            CHECK(instinct::kernel::cuda::linear_residual(
                      down_ptr, instinct::test::kQ4_0, fused_up_ptr, part_seq,
                      kDownOut, out_dim, residual_ptr, down_default_ptr) ==
                  Status::Ok);
            instinct::kernel::plan::clear_forced_arm();
            CHECK(instinct::kernel::cuda::linear_residual(
                      down_ptr, instinct::test::kQ4_0, fused_up_ptr, part_seq,
                      kDownOut, out_dim, residual_ptr, down_f16_ptr,
                      &chunk_swiglu) == Status::Ok);
            const std::size_t part_down =
                static_cast<std::size_t>(part_seq) * kDownOut;
            std::vector<float> reference(part_down);
            std::vector<float> f16(part_down);
            CHECK(down_default.download(reference.data(),
                                        part_down * sizeof(float)));
            CHECK(down_f16.download(f16.data(), part_down * sizeof(float)));
            double max_abs = 0.0;
            for (float value : reference) {
                max_abs = std::max(max_abs,
                                   static_cast<double>(std::fabs(value)));
            }
            const double diff = instinct::test::max_abs_diff(f16, reference);
            std::printf(
                "mlp down partial f16 handoff %d/%d: max_abs_diff=%.6g "
                "max_abs=%.6g\n",
                part_seq, prepared == 1 ? 1 : 0, diff, max_abs);
            CHECK(diff <= 5e-3 * std::max(max_abs, 1.0));
        }
    }

#endif
}

// GDN beta/alpha [48, 5120] are the only narrow-out_dim linears in the 27B
// GGUF, and they are F32. Time the full-tile widths (1..4 run the tail kernels
// that the bitwise gate already covers); the two row blocks of the 4-row tile
// are what the narrow policy replaces.
void check_alpha_beta_scaling() {
    constexpr int out_dim = 48;    // n_v_heads
    constexpr int in_dim = 5120;   // embedding_length
    const auto weight =
        instinct::test::f32_data(static_cast<std::size_t>(out_dim) * in_dim, 7, 3);
    time_batches("f32 alpha/beta", weight, out_dim, in_dim,
                 {8, 32, 64, 128},
                 /*with_extra=*/false,
                 [&](const void* w, const float* x, int batch, const float*,
                     float* y) {
                     return instinct::kernel::cuda::linear_sigmoid(
                         w, instinct::kernel::kTypeF32, x, batch, out_dim, in_dim,
                         y);
                 });
}

// The fused pair: one launch for the two narrow F32 matrices the GDN core reads
// off the same activation. Its row is timed beside the single-call row above.
void check_alpha_beta_pair() {
    constexpr int out_dim = 48;
    constexpr int in_dim = 5120;
    constexpr int kMaxBatch = 128;
    const auto weight =
        instinct::test::f32_data(static_cast<std::size_t>(out_dim) * in_dim, 7, 3);
    const auto bias = instinct::test::pattern(out_dim, 3, 5, 17);
    const auto scale = instinct::test::pattern(out_dim, 7, 2, 11);
    instinct::test::DeviceBuffer device_second;
    instinct::test::DeviceBuffer device_bias;
    instinct::test::DeviceBuffer device_scale;
    instinct::test::DeviceBuffer device_second_y;
    CHECK(device_second.allocate(weight.size()));
    CHECK(device_second.upload(weight.data(), weight.size()));
    CHECK(device_bias.allocate(bias.size() * sizeof(float)));
    CHECK(device_bias.upload(bias.data(), bias.size() * sizeof(float)));
    CHECK(device_scale.allocate(scale.size() * sizeof(float)));
    CHECK(device_scale.upload(scale.data(), scale.size() * sizeof(float)));
    CHECK(device_second_y.allocate(static_cast<std::size_t>(kMaxBatch) * out_dim *
                                   sizeof(float)));
    const auto* second = static_cast<const void*>(device_second.data());
    const auto* bias_ptr = static_cast<const float*>(device_bias.data());
    const auto* scale_ptr = static_cast<const float*>(device_scale.data());
    auto* second_y = static_cast<float*>(device_second_y.data());
    // Direct bitwise contract: the paired launch must reproduce the two single
    // calls exactly (same block body and epilogues), not only time well. The
    // fixed-width launches cover the width ladder; 128 is the deployed prefill
    // chunk and runs the eight-row multi-tile grid (16 token tiles per arm), 64
    // is the eight-row gate's edge, 56 the widest four-row width below it, 32
    // the four-row gate's edge, 16 the two-row mid width and 9 the one-token
    // eight-row grid, so a launch-shape or row-gate defect is caught here.
    for (const int kBatch : {128, 64, 56, 32, 16, 9, 8, 4, 2, 1}) {
        const auto x = instinct::test::pattern(
            static_cast<std::size_t>(kBatch) * in_dim, 9, 4, 17);
        const std::size_t y_bytes =
            static_cast<std::size_t>(kBatch) * out_dim * sizeof(float);
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer pair_sigmoid;
        instinct::test::DeviceBuffer pair_softplus;
        instinct::test::DeviceBuffer single_sigmoid;
        instinct::test::DeviceBuffer single_softplus;
        CHECK(device_x.allocate(x.size() * sizeof(float)));
        CHECK(pair_sigmoid.allocate(y_bytes));
        CHECK(pair_softplus.allocate(y_bytes));
        CHECK(single_sigmoid.allocate(y_bytes));
        CHECK(single_softplus.allocate(y_bytes));
        CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
        const auto* x_ptr = static_cast<const float*>(device_x.data());
        CHECK(instinct::kernel::cuda::linear_sigmoid_softplus_pair(
                  second, second, instinct::kernel::kTypeF32, x_ptr, kBatch,
                  out_dim, in_dim, bias_ptr, scale_ptr,
                  static_cast<float*>(pair_sigmoid.data()),
                  static_cast<float*>(pair_softplus.data())) ==
              instinct::kernel::cuda::Status::Ok);
        CHECK(instinct::kernel::cuda::linear_sigmoid(
                  second, instinct::kernel::kTypeF32, x_ptr, kBatch, out_dim,
                  in_dim, static_cast<float*>(single_sigmoid.data())) ==
              instinct::kernel::cuda::Status::Ok);
        CHECK(instinct::kernel::cuda::linear_softplus_affine(
                  second, instinct::kernel::kTypeF32, x_ptr, kBatch, out_dim,
                  in_dim, bias_ptr, scale_ptr,
                  static_cast<float*>(single_softplus.data())) ==
              instinct::kernel::cuda::Status::Ok);
        std::vector<float> fused_sigmoid(kBatch * out_dim);
        std::vector<float> fused_softplus(kBatch * out_dim);
        std::vector<float> lone_sigmoid(kBatch * out_dim);
        std::vector<float> lone_softplus(kBatch * out_dim);
        CHECK(pair_sigmoid.download(fused_sigmoid.data(), y_bytes));
        CHECK(pair_softplus.download(fused_softplus.data(), y_bytes));
        CHECK(single_sigmoid.download(lone_sigmoid.data(), y_bytes));
        CHECK(single_softplus.download(lone_softplus.data(), y_bytes));
        const bool sigmoid_bitwise =
            std::memcmp(fused_sigmoid.data(), lone_sigmoid.data(), y_bytes) == 0;
        const bool softplus_bitwise =
            std::memcmp(fused_softplus.data(), lone_softplus.data(), y_bytes) == 0;
        std::printf("fused alpha/beta pair (batch %d) vs singles: "
                    "sigmoid=%s softplus=%s\n",
                    kBatch, sigmoid_bitwise ? "bitwise" : "DIFF",
                    softplus_bitwise ? "bitwise" : "DIFF");
        CHECK(sigmoid_bitwise);
        CHECK(softplus_bitwise);
    }
    time_batches("f32 alpha+beta pair", weight, out_dim, in_dim,
                 {1, 2, 4, 8, 32, 64, 128},
                 /*with_extra=*/false,
                 [&](const void* w, const float* x, int batch, const float*,
                     float* y) {
                     return instinct::kernel::cuda::linear_sigmoid_softplus_pair(
                         w, second, instinct::kernel::kTypeF32, x, batch, out_dim,
                         in_dim, bias_ptr, scale_ptr, y, second_y);
                 });
}

// The fused pair fuses only while every guard holds (F32 weights, the narrow
// lane path, a seq inside the range, bias/scale present, and a prepared handle
// carrying the live workspace generation). Each exit has to behave exactly like
// the two separate dispatches -- or reject exactly as they do -- so a future
// shape or dtype cannot slip through the fused launch with the wrong layout.
void check_alpha_beta_pair_guard() {
    using instinct::kernel::cuda::Status;
    constexpr int out_dim = 48;
    constexpr int in_dim = 5120;
    constexpr int kBatch = 4;
    constexpr int kWideOutDim = 128;  // beyond the narrow row-split path
    const auto weight =
        instinct::test::f32_data(static_cast<std::size_t>(kWideOutDim) * in_dim, 7, 3);
    const auto bias = instinct::test::pattern(kWideOutDim, 3, 5, 17);
    const auto scale = instinct::test::pattern(kWideOutDim, 7, 2, 11);
    const auto x = instinct::test::pattern(static_cast<std::size_t>(kBatch) * in_dim,
                                           9, 4, 17);
    const auto norm = instinct::test::pattern(in_dim, 5, 2, 13);
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_bias;
    instinct::test::DeviceBuffer device_scale;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_norm;
    instinct::test::DeviceBuffer device_normed;
    instinct::test::DeviceBuffer pair_sigmoid;
    instinct::test::DeviceBuffer pair_softplus;
    instinct::test::DeviceBuffer single_sigmoid;
    instinct::test::DeviceBuffer single_softplus;
    const std::size_t wide_bytes =
        static_cast<std::size_t>(kBatch) * kWideOutDim * sizeof(float);
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_bias.allocate(bias.size() * sizeof(float)));
    CHECK(device_bias.upload(bias.data(), bias.size() * sizeof(float)));
    CHECK(device_scale.allocate(scale.size() * sizeof(float)));
    CHECK(device_scale.upload(scale.data(), scale.size() * sizeof(float)));
    CHECK(device_x.allocate(x.size() * sizeof(float)));
    CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    CHECK(device_normed.allocate(x.size() * sizeof(float)));
    CHECK(pair_sigmoid.allocate(wide_bytes));
    CHECK(pair_softplus.allocate(wide_bytes));
    CHECK(single_sigmoid.allocate(wide_bytes));
    CHECK(single_softplus.allocate(wide_bytes));
    const auto* w = static_cast<const void*>(device_weight.data());
    const auto* bias_ptr = static_cast<const float*>(device_bias.data());
    const auto* scale_ptr = static_cast<const float*>(device_scale.data());
    const auto* x_ptr = static_cast<const float*>(device_x.data());
    const auto* norm_ptr = static_cast<const float*>(device_norm.data());

    // (a) Stale prepared activation: a second quantize bumps the generation, so
    // the pair must reject the saved handle exactly as the single call does --
    // the guard may never let a mismatched activation reach the fused launch.
    instinct::kernel::cuda::Q4Activation stale;
    instinct::kernel::cuda::Q4Activation fresh;
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              x_ptr, norm_ptr, kBatch, in_dim, 1e-5f,
              static_cast<float*>(device_normed.data()), &stale) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm_q4(
              x_ptr, norm_ptr, kBatch, in_dim, 1e-5f,
              static_cast<float*>(device_normed.data()), &fresh) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_sigmoid_softplus_pair(
              w, w, instinct::test::kQ4_0,
              static_cast<const float*>(device_normed.data()), kBatch, out_dim,
              in_dim, bias_ptr, scale_ptr,
              static_cast<float*>(pair_sigmoid.data()),
              static_cast<float*>(pair_softplus.data()), &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear_sigmoid(
              w, instinct::test::kQ4_0,
              static_cast<const float*>(device_normed.data()), kBatch, out_dim,
              in_dim, static_cast<float*>(single_sigmoid.data()), &stale) ==
          Status::Error);

    // (b) Non-F32 weights and (c) a non-narrow out_dim both leave the fused
    // path; each must reproduce the two separate dispatches bitwise.
    for (const int wide : {0, 1}) {
        const std::int32_t type =
            wide == 1 ? instinct::kernel::kTypeF32 : instinct::test::kQ4_0;
        const int rows = wide == 1 ? kWideOutDim : out_dim;
        const std::size_t bytes = static_cast<std::size_t>(kBatch) * rows * sizeof(float);
        CHECK(instinct::kernel::cuda::linear_sigmoid_softplus_pair(
                  w, w, type, x_ptr, kBatch, rows, in_dim, bias_ptr, scale_ptr,
                  static_cast<float*>(pair_sigmoid.data()),
                  static_cast<float*>(pair_softplus.data()), nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_sigmoid(
                  w, type, x_ptr, kBatch, rows, in_dim,
                  static_cast<float*>(single_sigmoid.data())) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_softplus_affine(
                  w, type, x_ptr, kBatch, rows, in_dim, bias_ptr, scale_ptr,
                  static_cast<float*>(single_softplus.data())) == Status::Ok);
        std::vector<float> fused_sigmoid(static_cast<std::size_t>(kBatch) * rows);
        std::vector<float> fused_softplus(fused_sigmoid.size());
        std::vector<float> lone_sigmoid(fused_sigmoid.size());
        std::vector<float> lone_softplus(fused_sigmoid.size());
        CHECK(pair_sigmoid.download(fused_sigmoid.data(), bytes));
        CHECK(pair_softplus.download(fused_softplus.data(), bytes));
        CHECK(single_sigmoid.download(lone_sigmoid.data(), bytes));
        CHECK(single_softplus.download(lone_softplus.data(), bytes));
        CHECK(std::memcmp(fused_sigmoid.data(), lone_sigmoid.data(), bytes) == 0);
        CHECK(std::memcmp(fused_softplus.data(), lone_softplus.data(), bytes) == 0);
        std::printf("pair guard exit %-14s sigmoid=bitwise softplus=bitwise\n",
                    wide == 1 ? "non-narrow out" : "non-F32 type");
    }
    std::printf("pair guard exit %-14s rejected as the singles do\n",
                "stale handle");
}

// The GDN projection prologue: the two wide Q4_0 projections (wqkv 10240x5120,
// z 6144x5120) and the narrow F32 sigmoid/softplus pair (beta/alpha 48x5120)
// read one activation. The fused entry must be bitwise with the four single
// calls at the deployed decode and prefill widths, with and without a prepared
// handle (and with the pre-norm's caller-owned tile at the prefill tile), and
// every fallback must reproduce the three dispatches bitwise; a stale handle
// must be rejected exactly as the singles reject it.
void check_gdn_prologue_pair() {
    using instinct::kernel::cuda::Status;
    constexpr int kWideOut = 10240;   // conv_channels
    constexpr int kSecondOut = 6144;  // d_inner
    constexpr int kNarrowOut = 48;    // n_v_heads
    constexpr int kIn = 5120;         // embedding_length
    constexpr int kPartial = 60;      // a seq that does not fill an 8-token tile
    const auto wide_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kWideOut) * kIn);
    const auto second_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kSecondOut) * kIn, 1);
    const auto sigmoid_weight = instinct::test::f32_data(
        static_cast<std::size_t>(kNarrowOut) * kIn, 7, 3);
    const auto softplus_weight = instinct::test::f32_data(
        static_cast<std::size_t>(kNarrowOut) * kIn, 5, 11);
    const auto bias = instinct::test::pattern(kNarrowOut, 3, 5, 17);
    const auto scale = instinct::test::pattern(kNarrowOut, 7, 2, 11);
    const auto norm = instinct::test::pattern(kIn, 5, 2, 13);

    instinct::test::DeviceBuffer device_wide;
    instinct::test::DeviceBuffer device_second;
    instinct::test::DeviceBuffer device_sigmoid;
    instinct::test::DeviceBuffer device_softplus;
    instinct::test::DeviceBuffer device_bias;
    instinct::test::DeviceBuffer device_scale;
    instinct::test::DeviceBuffer device_norm;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_normed;
    instinct::test::DeviceBuffer fused_wide;
    instinct::test::DeviceBuffer fused_second;
    instinct::test::DeviceBuffer fused_sigmoid;
    instinct::test::DeviceBuffer fused_softplus;
    instinct::test::DeviceBuffer ref_wide;
    instinct::test::DeviceBuffer ref_second;
    instinct::test::DeviceBuffer ref_sigmoid;
    instinct::test::DeviceBuffer ref_softplus;
    // The buffers are sized for the deployed prefill chunk; the partial-width
    // cases read and write only their first kPartial rows. Both output slots
    // hold the wider matrix so the swapped-height case can write either one.
    constexpr int kFull = 128;
    const std::size_t wide_bytes =
        static_cast<std::size_t>(kFull) * kWideOut * sizeof(float);
    const std::size_t second_bytes = wide_bytes;
    const std::size_t narrow_bytes =
        static_cast<std::size_t>(kFull) * kNarrowOut * sizeof(float);
    const std::size_t x_bytes =
        static_cast<std::size_t>(kFull) * kIn * sizeof(float);
    CHECK(device_wide.allocate(wide_weight.size()));
    CHECK(device_wide.upload(wide_weight.data(), wide_weight.size()));
    CHECK(device_second.allocate(second_weight.size()));
    CHECK(device_second.upload(second_weight.data(), second_weight.size()));
    CHECK(device_sigmoid.allocate(sigmoid_weight.size()));
    CHECK(device_sigmoid.upload(sigmoid_weight.data(), sigmoid_weight.size()));
    CHECK(device_softplus.allocate(softplus_weight.size()));
    CHECK(device_softplus.upload(softplus_weight.data(), softplus_weight.size()));
    CHECK(device_bias.allocate(bias.size() * sizeof(float)));
    CHECK(device_bias.upload(bias.data(), bias.size() * sizeof(float)));
    CHECK(device_scale.allocate(scale.size() * sizeof(float)));
    CHECK(device_scale.upload(scale.data(), scale.size() * sizeof(float)));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_normed.allocate(x_bytes));
    CHECK(fused_wide.allocate(wide_bytes));
    CHECK(fused_second.allocate(second_bytes));
    CHECK(fused_sigmoid.allocate(narrow_bytes));
    CHECK(fused_softplus.allocate(narrow_bytes));
    CHECK(ref_wide.allocate(wide_bytes));
    CHECK(ref_second.allocate(second_bytes));
    CHECK(ref_sigmoid.allocate(narrow_bytes));
    CHECK(ref_softplus.allocate(narrow_bytes));
    const auto* wide_ptr = static_cast<const void*>(device_wide.data());
    const auto* second_ptr = static_cast<const void*>(device_second.data());
    const auto* sigmoid_ptr = static_cast<const void*>(device_sigmoid.data());
    const auto* softplus_ptr = static_cast<const void*>(device_softplus.data());
    const auto* bias_ptr = static_cast<const float*>(device_bias.data());
    const auto* scale_ptr = static_cast<const float*>(device_scale.data());
    const auto* norm_ptr = static_cast<const float*>(device_norm.data());
    const auto* x_ptr = static_cast<const float*>(device_x.data());
    auto* normed = static_cast<float*>(device_normed.data());
    auto* fused_wide_ptr = static_cast<float*>(fused_wide.data());
    auto* fused_second_ptr = static_cast<float*>(fused_second.data());
    auto* fused_sigmoid_ptr = static_cast<float*>(fused_sigmoid.data());
    auto* fused_softplus_ptr = static_cast<float*>(fused_softplus.data());
    auto* ref_wide_ptr = static_cast<float*>(ref_wide.data());
    auto* ref_second_ptr = static_cast<float*>(ref_second.data());
    auto* ref_sigmoid_ptr = static_cast<float*>(ref_sigmoid.data());
    auto* ref_softplus_ptr = static_cast<float*>(ref_softplus.data());

    auto compare = [&](const char* name, std::size_t wide_elems,
                       std::size_t second_elems, std::size_t narrow_elems) {
        auto bitwise = [](instinct::test::DeviceBuffer& left,
                          instinct::test::DeviceBuffer& right,
                          std::size_t elements) {
            std::vector<float> a(elements);
            std::vector<float> b(elements);
            CHECK(left.download(a.data(), elements * sizeof(float)));
            CHECK(right.download(b.data(), elements * sizeof(float)));
            return std::memcmp(a.data(), b.data(), elements * sizeof(float)) == 0;
        };
        const bool wide_ok = bitwise(fused_wide, ref_wide, wide_elems);
        const bool second_ok = bitwise(fused_second, ref_second, second_elems);
        const bool sigmoid_ok = bitwise(fused_sigmoid, ref_sigmoid, narrow_elems);
        const bool softplus_ok =
            bitwise(fused_softplus, ref_softplus, narrow_elems);
        std::printf("gdn prologue pair %-14s wqkv=%s z=%s beta=%s alpha=%s\n",
                    name, wide_ok ? "bitwise" : "DIFF",
                    second_ok ? "bitwise" : "DIFF",
                    sigmoid_ok ? "bitwise" : "DIFF",
                    softplus_ok ? "bitwise" : "DIFF");
        CHECK(wide_ok);
        CHECK(second_ok);
        CHECK(sigmoid_ok);
        CHECK(softplus_ok);
    };
    auto compare_seq = [&](const char* name, int seq) {
        const std::size_t rows = static_cast<std::size_t>(seq);
        compare(name, rows * kWideOut, rows * kSecondOut, rows * kNarrowOut);
    };
    auto run_singles = [&](const float* row_x, int seq, float* wide_y,
                           float* second_y, float* sigmoid_y, float* softplus_y,
                           const instinct::kernel::cuda::Q4Activation* handle) {
        CHECK(instinct::kernel::cuda::linear(
                  wide_ptr, instinct::test::kQ4_0, row_x, seq, kWideOut, kIn,
                  wide_y, handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  second_ptr, instinct::test::kQ4_0, row_x, seq, kSecondOut, kIn,
                  second_y, handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_sigmoid(
                  sigmoid_ptr, instinct::kernel::kTypeF32, row_x, seq, kNarrowOut,
                  kIn, sigmoid_y, handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_softplus_affine(
                  softplus_ptr, instinct::kernel::kTypeF32, row_x, seq, kNarrowOut,
                  kIn, bias_ptr, scale_ptr, softplus_y, handle) == Status::Ok);
    };

    // (a) The deployed decode call with the prepared activation the model
    // passes: all four outputs bitwise with the four single calls.
    const auto decode_x = instinct::test::pattern(kIn);
    CHECK(device_x.upload(decode_x.data(), decode_x.size() * sizeof(float)));
    instinct::kernel::cuda::Q4Activation handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeF32, normed, 1, kWideOut, kSecondOut,
              kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              &handle) == Status::Ok);
    run_singles(normed, 1, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                ref_softplus_ptr, &handle);
    compare_seq("prepared", 1);

    // (b) No prepared handle: the in-call quantization must match the singles'
    // on-the-fly quantization too.
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeF32, x_ptr, 1, kWideOut, kSecondOut,
              kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              nullptr) == Status::Ok);
    run_singles(x_ptr, 1, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                ref_softplus_ptr, nullptr);
    compare_seq("quantized", 1);

    // (b.1) Multi-token decode widths (2..4 and the batch width 8) fuse the
    // three launches into one grid: the narrow F32 pair heads the wide Rows=2
    // (widths 2..4) / Rows=4 (width 8) tile blocks. Both the prepared-activation
    // and in-call quantization paths must stay bitwise with the four singles.
    for (const int width : {2, 3, 4, 8}) {
        const auto width_x = instinct::test::pattern(
            static_cast<std::size_t>(width) * kIn, 9, 4, 17);
        CHECK(device_x.upload(width_x.data(), width_x.size() * sizeof(float)));
        char label[32];
        instinct::kernel::cuda::Q4Activation width_handle;
        CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, width, kIn,
                                                  1e-5f, normed,
                                                  &width_handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
                  wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
                  instinct::test::kQ4_0, instinct::test::kQ4_0,
                  instinct::kernel::kTypeF32, normed, width, kWideOut,
                  kSecondOut, kNarrowOut, kIn, bias_ptr, scale_ptr,
                  fused_wide_ptr, fused_second_ptr, fused_sigmoid_ptr,
                  fused_softplus_ptr, &width_handle) == Status::Ok);
        run_singles(normed, width, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                    ref_softplus_ptr, &width_handle);
        std::snprintf(label, sizeof(label), "width%d prepared", width);
        compare_seq(label, width);

        CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
                  wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
                  instinct::test::kQ4_0, instinct::test::kQ4_0,
                  instinct::kernel::kTypeF32, x_ptr, width, kWideOut,
                  kSecondOut, kNarrowOut, kIn, bias_ptr, scale_ptr,
                  fused_wide_ptr, fused_second_ptr, fused_sigmoid_ptr,
                  fused_softplus_ptr, nullptr) == Status::Ok);
        run_singles(x_ptr, width, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                    ref_softplus_ptr, nullptr);
        std::snprintf(label, sizeof(label), "width%d quantized", width);
        compare_seq(label, width);
    }

    // (c) A partial prefill width leaves the fused route (seq != 1); the three
    // dispatches it falls back to must stay bitwise with the four singles.
    const auto partial_x = instinct::test::pattern(
        static_cast<std::size_t>(kPartial) * kIn, 9, 4, 17);
    CHECK(device_x.upload(partial_x.data(), partial_x.size() * sizeof(float)));
    instinct::kernel::cuda::Q4Activation partial_handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kPartial, kIn,
                                              1e-5f, normed,
                                              &partial_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeF32, normed, kPartial, kWideOut,
              kSecondOut, kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              &partial_handle) == Status::Ok);
    run_singles(normed, kPartial, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                ref_softplus_ptr, &partial_handle);
    compare_seq("partial chunk", kPartial);

    // (d) A non-Q4_0 wide type pair (Q5_K) leaves the fused route; the fallback
    // reproduces the three dispatches bitwise.
    constexpr int kFallbackWide = 512;
    constexpr int kFallbackSecond = 256;
    const auto q5_wide = instinct::test::q5_k_data(
        static_cast<std::size_t>(kFallbackWide) * kIn);
    const auto q5_second = instinct::test::q5_k_data(
        static_cast<std::size_t>(kFallbackSecond) * kIn);
    instinct::test::DeviceBuffer device_q5_wide;
    instinct::test::DeviceBuffer device_q5_second;
    CHECK(device_q5_wide.allocate(q5_wide.size()));
    CHECK(device_q5_wide.upload(q5_wide.data(), q5_wide.size()));
    CHECK(device_q5_second.allocate(q5_second.size()));
    CHECK(device_q5_second.upload(q5_second.data(), q5_second.size()));
    const auto* q5_wide_ptr = static_cast<const void*>(device_q5_wide.data());
    const auto* q5_second_ptr = static_cast<const void*>(device_q5_second.data());
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              q5_wide_ptr, q5_second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::kernel::kTypeQ5_K, instinct::kernel::kTypeQ5_K,
              instinct::kernel::kTypeF32, normed, 1, kFallbackWide,
              kFallbackSecond, kNarrowOut, kIn, bias_ptr, scale_ptr,
              fused_wide_ptr, fused_second_ptr, fused_sigmoid_ptr,
              fused_softplus_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              q5_wide_ptr, instinct::kernel::kTypeQ5_K, normed, 1,
              kFallbackWide, kIn, ref_wide_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              q5_second_ptr, instinct::kernel::kTypeQ5_K, normed, 1,
              kFallbackSecond, kIn, ref_second_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_sigmoid(
              sigmoid_ptr, instinct::kernel::kTypeF32, normed, 1, kNarrowOut,
              kIn, ref_sigmoid_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_softplus_affine(
              softplus_ptr, instinct::kernel::kTypeF32, normed, 1, kNarrowOut,
              kIn, bias_ptr, scale_ptr, ref_softplus_ptr, nullptr) == Status::Ok);
    compare("non-Q4_0 types", kFallbackWide, kFallbackSecond, kNarrowOut);

    // (e) The second matrix must not be wider than the first: rows past the
    // first matrix's row space have no Q4_0 block to write them, so the route
    // declines and the three dispatches keep the output complete and bitwise.
    {
        const auto small_wide = instinct::test::q4_0_data(
            static_cast<std::size_t>(kFallbackSecond) * kIn);
        const auto small_second = instinct::test::q4_0_data(
            static_cast<std::size_t>(kFallbackWide) * kIn, 2);
        instinct::test::DeviceBuffer device_small_wide;
        instinct::test::DeviceBuffer device_small_second;
        CHECK(device_small_wide.allocate(small_wide.size()));
        CHECK(device_small_wide.upload(small_wide.data(), small_wide.size()));
        CHECK(device_small_second.allocate(small_second.size()));
        CHECK(device_small_second.upload(small_second.data(), small_second.size()));
        const auto* small_wide_ptr =
            static_cast<const void*>(device_small_wide.data());
        const auto* small_second_ptr =
            static_cast<const void*>(device_small_second.data());
        CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
                  small_wide_ptr, small_second_ptr, sigmoid_ptr, softplus_ptr,
                  instinct::test::kQ4_0, instinct::test::kQ4_0,
                  instinct::kernel::kTypeF32, normed, 1, kFallbackSecond,
                  kFallbackWide, kNarrowOut, kIn, bias_ptr, scale_ptr,
                  fused_wide_ptr, fused_second_ptr, fused_sigmoid_ptr,
                  fused_softplus_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  small_wide_ptr, instinct::test::kQ4_0, normed, 1,
                  kFallbackSecond, kIn, ref_wide_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  small_second_ptr, instinct::test::kQ4_0, normed, 1,
                  kFallbackWide, kIn, ref_second_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_sigmoid(
                  sigmoid_ptr, instinct::kernel::kTypeF32, normed, 1, kNarrowOut,
                  kIn, ref_sigmoid_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_softplus_affine(
                  softplus_ptr, instinct::kernel::kTypeF32, normed, 1,
                  kNarrowOut, kIn, bias_ptr, scale_ptr, ref_softplus_ptr,
                  nullptr) == Status::Ok);
        compare("second > wide", kFallbackSecond, kFallbackWide, kNarrowOut);
    }

    // (f) A stale prepared handle is rejected exactly as the singles do.
    instinct::kernel::cuda::Q4Activation stale;
    instinct::kernel::cuda::Q4Activation fresh;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &stale) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &fresh) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeF32, normed, 1, kWideOut, kSecondOut,
              kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear(
              wide_ptr, instinct::test::kQ4_0, normed, 1, kWideOut, kIn,
              ref_wide_ptr, &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear_sigmoid_softplus_pair(
              sigmoid_ptr, softplus_ptr, instinct::kernel::kTypeF32, normed, 1,
              kNarrowOut, kIn, bias_ptr, scale_ptr, ref_sigmoid_ptr,
              ref_softplus_ptr, &stale) == Status::Error);
    std::printf("gdn prologue pair stale handle rejected as the singles do\n");

    // (g) Heights that do not fill a whole row block exercise both Q4_0 row
    // groups' tails: the wide rows and the second matrix's rows are separate
    // block ranges now, so each group's partial last block and the second
    // group's row base must land on the right rows.
    {
        constexpr int kTailWide = 19;
        constexpr int kTailSecond = 13;
        const auto tail_wide = instinct::test::q4_0_data(
            static_cast<std::size_t>(kTailWide) * kIn, 3);
        const auto tail_second = instinct::test::q4_0_data(
            static_cast<std::size_t>(kTailSecond) * kIn, 4);
        instinct::test::DeviceBuffer device_tail_wide;
        instinct::test::DeviceBuffer device_tail_second;
        CHECK(device_tail_wide.allocate(tail_wide.size()));
        CHECK(device_tail_wide.upload(tail_wide.data(), tail_wide.size()));
        CHECK(device_tail_second.allocate(tail_second.size()));
        CHECK(device_tail_second.upload(tail_second.data(), tail_second.size()));
        const auto* tail_wide_ptr =
            static_cast<const void*>(device_tail_wide.data());
        const auto* tail_second_ptr =
            static_cast<const void*>(device_tail_second.data());
        CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
                  tail_wide_ptr, tail_second_ptr, sigmoid_ptr, softplus_ptr,
                  instinct::test::kQ4_0, instinct::test::kQ4_0,
                  instinct::kernel::kTypeF32, x_ptr, 1, kTailWide, kTailSecond,
                  kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
                  fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
                  nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  tail_wide_ptr, instinct::test::kQ4_0, x_ptr, 1, kTailWide,
                  kIn, ref_wide_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  tail_second_ptr, instinct::test::kQ4_0, x_ptr, 1, kTailSecond,
                  kIn, ref_second_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_sigmoid(
                  sigmoid_ptr, instinct::kernel::kTypeF32, x_ptr, 1, kNarrowOut,
                  kIn, ref_sigmoid_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_softplus_affine(
                  softplus_ptr, instinct::kernel::kTypeF32, x_ptr, 1, kNarrowOut,
                  kIn, bias_ptr, scale_ptr, ref_softplus_ptr, nullptr) ==
              Status::Ok);
        compare("tail rows", kTailWide, kTailSecond, kNarrowOut);
    }

    // (h) The deployed prefill pair: at the 128-token tile both wide rows route
    // to the CroqTile arm, so the entry fuses them (one activation staging,
    // one paired combine) and all four outputs stay bitwise with the four
    // single calls -- with the prepared activation the model passes and with
    // the staging a null handle takes.
    const auto full_x = instinct::test::pattern(
        static_cast<std::size_t>(kFull) * kIn, 9, 4, 17);
    CHECK(device_x.upload(full_x.data(), full_x.size() * sizeof(float)));
    for (const int prepared : {1, 0}) {
        instinct::kernel::cuda::Q4Activation full_handle;
        const instinct::kernel::cuda::Q4Activation* handle = nullptr;
        const float* input = x_ptr;
        if (prepared == 1) {
            CHECK(instinct::kernel::cuda::rms_norm_q4(
                      x_ptr, norm_ptr, kFull, kIn, 1e-5f, normed,
                      &full_handle) == Status::Ok);
            handle = &full_handle;
            input = normed;
        }
        CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
                  wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
                  instinct::test::kQ4_0, instinct::test::kQ4_0,
                  instinct::kernel::kTypeF32, input, kFull, kWideOut,
                  kSecondOut, kNarrowOut, kIn, bias_ptr, scale_ptr,
                  fused_wide_ptr, fused_second_ptr, fused_sigmoid_ptr,
                  fused_softplus_ptr, handle) == Status::Ok);
        run_singles(input, kFull, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                    ref_softplus_ptr, handle);
        compare_seq(prepared == 1 ? "prefill prepared" : "prefill staged",
                    kFull);
    }

    // (i) The two matrices in the other order are routed keys but not the
    // fused entry's shape: the arm declines and the two dispatches keep both
    // outputs bitwise with the singles.
    instinct::kernel::cuda::Q4Activation swapped_handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn,
                                              1e-5f, normed,
                                              &swapped_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              second_ptr, wide_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeF32, normed, kFull, kSecondOut, kWideOut,
              kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              &swapped_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              second_ptr, instinct::test::kQ4_0, normed, kFull, kSecondOut, kIn,
              ref_wide_ptr, &swapped_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              wide_ptr, instinct::test::kQ4_0, normed, kFull, kWideOut, kIn,
              ref_second_ptr, &swapped_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_sigmoid(
              sigmoid_ptr, instinct::kernel::kTypeF32, normed, kFull, kNarrowOut,
              kIn, ref_sigmoid_ptr, &swapped_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_softplus_affine(
              softplus_ptr, instinct::kernel::kTypeF32, normed, kFull, kNarrowOut,
              kIn, bias_ptr, scale_ptr, ref_softplus_ptr, &swapped_handle) ==
          Status::Ok);
    compare("swapped (z,wqkv)", static_cast<std::size_t>(kFull) * kSecondOut,
            static_cast<std::size_t>(kFull) * kWideOut,
            static_cast<std::size_t>(kFull) * kNarrowOut);

    // (j) A stale prepared handle is rejected at the prefill tile exactly as
    // the singles reject it.
    instinct::kernel::cuda::Q4Activation stale_full;
    instinct::kernel::cuda::Q4Activation fresh_full;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn, 1e-5f,
                                              normed, &stale_full) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn, 1e-5f,
                                              normed, &fresh_full) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeF32, normed, kFull, kWideOut, kSecondOut,
              kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              &stale_full) == Status::Error);
    CHECK(instinct::kernel::cuda::linear(
              wide_ptr, instinct::test::kQ4_0, normed, kFull, kWideOut, kIn,
              ref_wide_ptr, &stale_full) == Status::Error);
    CHECK(instinct::kernel::cuda::linear_sigmoid_softplus_pair(
              sigmoid_ptr, softplus_ptr, instinct::kernel::kTypeF32, normed,
              kFull, kNarrowOut, kIn, bias_ptr, scale_ptr, ref_sigmoid_ptr,
              ref_softplus_ptr, &stale_full) == Status::Error);
    std::printf("gdn prefill pair stale handle rejected as the singles do\n");

#if defined(INSTINCT_WITH_CROQTILE)
    // (k) The fused entry against the path it replaces at the full tile: the
    // two arm calls plus the narrow pair. Both run the same GEMMs, so the
    // fused row's win is the removed activation staging and combine launch.
    auto time_calls = [&](auto&& run) {
        for (int warmup = 0; warmup < 2; ++warmup) CHECK(run() == Status::Ok);
        cudaEvent_t start;
        cudaEvent_t stop;
        CHECK(cudaEventCreate(&start) == cudaSuccess);
        CHECK(cudaEventCreate(&stop) == cudaSuccess);
        constexpr int kReps = 10;
        {
            instinct::kernel::cuda::DeferSync defer;
            CHECK(cudaEventRecord(start) == cudaSuccess);
            for (int rep = 0; rep < kReps; ++rep) CHECK(run() == Status::Ok);
            CHECK(cudaEventRecord(stop) == cudaSuccess);
            CHECK(cudaEventSynchronize(stop) == cudaSuccess);
        }
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop) == cudaSuccess);
        CHECK(cudaEventDestroy(start) == cudaSuccess);
        CHECK(cudaEventDestroy(stop) == cudaSuccess);
        return ms / kReps;
    };
    auto run_fused = [&]() {
        return instinct::kernel::cuda::linear_q4_pair_narrow_pair(
            wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
            instinct::test::kQ4_0, instinct::test::kQ4_0,
            instinct::kernel::kTypeF32, normed, kFull, kWideOut, kSecondOut,
            kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
            fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
            &fresh_full);
    };
    auto run_two_calls = [&]() {
        Status status = instinct::kernel::cuda::linear(
            wide_ptr, instinct::test::kQ4_0, normed, kFull, kWideOut, kIn,
            ref_wide_ptr, &fresh_full);
        if (status != Status::Ok) return status;
        status = instinct::kernel::cuda::linear(
            second_ptr, instinct::test::kQ4_0, normed, kFull, kSecondOut, kIn,
            ref_second_ptr, &fresh_full);
        if (status != Status::Ok) return status;
        return instinct::kernel::cuda::linear_sigmoid_softplus_pair(
            sigmoid_ptr, softplus_ptr, instinct::kernel::kTypeF32, normed, kFull,
            kNarrowOut, kIn, bias_ptr, scale_ptr, ref_sigmoid_ptr,
            ref_softplus_ptr, &fresh_full);
    };
    const double fused_ms = time_calls(run_fused);
    const double two_calls_ms = time_calls(run_two_calls);
    std::printf("gdn prologue pair 128/10240+6144/5120: two_calls=%.3f ms "
                "fused=%.3f ms speedup=%.2fx\n",
                two_calls_ms, fused_ms, two_calls_ms / fused_ms);
    CHECK(fused_ms < two_calls_ms);
    // The plan's mechanism bar: the narrow pair used to follow the combine, so
    // its whole ~19 us sat on the prologue's critical path (0.185 ms on the
    // clean tree). Issuing it between the wqkv grid and the z join must put
    // the row >=8% below that. Both timed routes ran last into these buffers,
    // so they must also still agree byte for byte.
    CHECK(fused_ms <= 0.170);
    compare_seq("timed fused vs calls", kFull);
#endif

    // (j.1) The pre-norm's producer tile: at the prefill tile the norm fills
    // the wide pair's f16 activation itself (bitwise with the q8 -> f16
    // staging) and the entry consumes it instead of staging, with and without
    // a prepared q8 handle. A dead or shape-mismatched tile must fall back to
    // the entry's own staging, also bitwise.
    {
        instinct::test::DeviceBuffer device_tile;
        CHECK(device_tile.allocate(static_cast<std::size_t>(kFull) * kIn *
                                   sizeof(std::uint16_t)));
        instinct::kernel::cuda::F16Activation produced;
        produced.data = device_tile.data();
        CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn,
                                                  1e-5f, normed, nullptr,
                                                  &produced) == Status::Ok);
        CHECK(produced.seq == kFull);
        CHECK(produced.in_dim == kIn);
        CHECK(produced.data == device_tile.data());
        auto pair_with = [&](const float* input,
                             const instinct::kernel::cuda::Q4Activation* handle,
                             const instinct::kernel::cuda::F16Activation* tile) {
            return instinct::kernel::cuda::linear_q4_pair_narrow_pair(
                wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
                instinct::test::kQ4_0, instinct::test::kQ4_0,
                instinct::kernel::kTypeF32, input, kFull, kWideOut, kSecondOut,
                kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
                fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr, handle,
                tile);
        };
        // The q8-staged singles the tile replaces.
        instinct::kernel::cuda::Q4Activation full_handle;
        CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn,
                                                  1e-5f, normed,
                                                  &full_handle) == Status::Ok);
        run_singles(normed, kFull, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                    ref_softplus_ptr, &full_handle);
        CHECK(pair_with(normed, nullptr, &produced) == Status::Ok);
        compare_seq("prefill tile", kFull);
        CHECK(pair_with(normed, &full_handle, &produced) == Status::Ok);
        compare_seq("tile + q8", kFull);
        instinct::kernel::cuda::F16Activation dead;
        CHECK(pair_with(normed, nullptr, &dead) == Status::Ok);
        // The dead tile stages from x in-call; the singles do the same.
        run_singles(normed, kFull, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                    ref_softplus_ptr, nullptr);
        compare_seq("dead tile", kFull);
        instinct::kernel::cuda::F16Activation mismatched = produced;
        mismatched.in_dim = kIn / 2;
        CHECK(pair_with(normed, nullptr, &mismatched) == Status::Ok);
        compare_seq("mismatched tile", kFull);
#if defined(INSTINCT_WITH_CROQTILE)
        // Prove the wide pair consumed the tile instead of staging: name a
        // different f32 buffer as x. The narrow F32 rows have no tile route, so
        // only the two wide outputs stay bitwise with the q8-staged reference.
        const auto other = instinct::test::pattern(
            static_cast<std::size_t>(kFull) * kIn, 2, 1, 3);
        instinct::test::DeviceBuffer device_other;
        CHECK(device_other.allocate(x_bytes));
        CHECK(device_other.upload(other.data(), x_bytes));
        CHECK(pair_with(static_cast<const float*>(device_other.data()), nullptr,
                        &produced) == Status::Ok);
        const auto wide_same = [](instinct::test::DeviceBuffer& left,
                                  instinct::test::DeviceBuffer& right,
                                  std::size_t elements) {
            std::vector<float> a(elements);
            std::vector<float> b(elements);
            CHECK(left.download(a.data(), elements * sizeof(float)));
            CHECK(right.download(b.data(), elements * sizeof(float)));
            return std::memcmp(a.data(), b.data(), elements * sizeof(float)) == 0;
        };
        const std::size_t wide_elems = static_cast<std::size_t>(kFull) * kWideOut;
        const std::size_t second_elems =
            static_cast<std::size_t>(kFull) * kSecondOut;
        const bool wide_ok = wide_same(fused_wide, ref_wide, wide_elems);
        const bool second_ok = wide_same(fused_second, ref_second, second_elems);
        std::printf("gdn prologue pair tile over x: wqkv=%s z=%s\n",
                    wide_ok ? "bitwise" : "DIFF", second_ok ? "bitwise" : "DIFF");
        CHECK(wide_ok);
        CHECK(second_ok);
#endif
    }
}

// The attention projection prologue: wq (12288x5120) and the wk/wv pair
// (1024x5120 each) read one activation. The entry must be bitwise with
// linear() + linear_pair() at the deployed decode width, and with the pre-norm's
// caller-owned tile at the prefill tile, with and without a prepared q8 handle;
// every fallback must reproduce those two calls bitwise, and a stale handle must
// be rejected exactly as they reject it.
void check_q4_triple() {
    using instinct::kernel::cuda::Status;
    constexpr int kFirstOut = 12288;  // 2 * q_dim
    constexpr int kSecondOut = 1024;  // kv_dim
    constexpr int kThirdOut = 1024;   // kv_dim
    constexpr int kIn = 5120;         // embedding_length
    constexpr int kPartial = 60;      // a seq that does not fill an 8-token tile
    constexpr int kFull = 128;        // the plan rows' exact prefill width
    const auto first_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kFirstOut) * kIn);
    const auto second_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kSecondOut) * kIn, 1);
    const auto third_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kThirdOut) * kIn, 2);
    const auto norm = instinct::test::pattern(kIn, 5, 2, 13);

    instinct::test::DeviceBuffer device_first;
    instinct::test::DeviceBuffer device_second;
    instinct::test::DeviceBuffer device_third;
    instinct::test::DeviceBuffer device_norm;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_normed;
    instinct::test::DeviceBuffer fused_first;
    instinct::test::DeviceBuffer fused_second;
    instinct::test::DeviceBuffer fused_third;
    instinct::test::DeviceBuffer ref_first;
    instinct::test::DeviceBuffer ref_second;
    instinct::test::DeviceBuffer ref_third;
    const std::size_t first_bytes =
        static_cast<std::size_t>(kFull) * kFirstOut * sizeof(float);
    const std::size_t second_bytes =
        static_cast<std::size_t>(kFull) * kSecondOut * sizeof(float);
    const std::size_t third_bytes =
        static_cast<std::size_t>(kFull) * kThirdOut * sizeof(float);
    const std::size_t x_bytes =
        static_cast<std::size_t>(kFull) * kIn * sizeof(float);
    CHECK(device_first.allocate(first_weight.size()));
    CHECK(device_first.upload(first_weight.data(), first_weight.size()));
    CHECK(device_second.allocate(second_weight.size()));
    CHECK(device_second.upload(second_weight.data(), second_weight.size()));
    CHECK(device_third.allocate(third_weight.size()));
    CHECK(device_third.upload(third_weight.data(), third_weight.size()));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_normed.allocate(x_bytes));
    CHECK(fused_first.allocate(first_bytes));
    CHECK(fused_second.allocate(second_bytes));
    CHECK(fused_third.allocate(third_bytes));
    CHECK(ref_first.allocate(first_bytes));
    CHECK(ref_second.allocate(second_bytes));
    CHECK(ref_third.allocate(third_bytes));
    const auto* first_ptr = static_cast<const void*>(device_first.data());
    const auto* second_ptr = static_cast<const void*>(device_second.data());
    const auto* third_ptr = static_cast<const void*>(device_third.data());
    const auto* norm_ptr = static_cast<const float*>(device_norm.data());
    const auto* x_ptr = static_cast<const float*>(device_x.data());
    auto* normed = static_cast<float*>(device_normed.data());
    auto* fused_first_ptr = static_cast<float*>(fused_first.data());
    auto* fused_second_ptr = static_cast<float*>(fused_second.data());
    auto* fused_third_ptr = static_cast<float*>(fused_third.data());
    auto* ref_first_ptr = static_cast<float*>(ref_first.data());
    auto* ref_second_ptr = static_cast<float*>(ref_second.data());
    auto* ref_third_ptr = static_cast<float*>(ref_third.data());

    auto compare = [&](const char* name, std::size_t first_elems,
                       std::size_t second_elems, std::size_t third_elems) {
        auto bitwise = [](instinct::test::DeviceBuffer& left,
                          instinct::test::DeviceBuffer& right,
                          std::size_t elements) {
            std::vector<float> a(elements);
            std::vector<float> b(elements);
            CHECK(left.download(a.data(), elements * sizeof(float)));
            CHECK(right.download(b.data(), elements * sizeof(float)));
            return std::memcmp(a.data(), b.data(), elements * sizeof(float)) == 0;
        };
        const bool first_ok = bitwise(fused_first, ref_first, first_elems);
        const bool second_ok = bitwise(fused_second, ref_second, second_elems);
        const bool third_ok = bitwise(fused_third, ref_third, third_elems);
        std::printf("q4 triple %-14s wq=%s wk=%s wv=%s\n", name,
                    first_ok ? "bitwise" : "DIFF", second_ok ? "bitwise" : "DIFF",
                    third_ok ? "bitwise" : "DIFF");
        CHECK(first_ok);
        CHECK(second_ok);
        CHECK(third_ok);
    };
    auto compare_seq = [&](const char* name, int seq) {
        const std::size_t rows = static_cast<std::size_t>(seq);
        compare(name, rows * kFirstOut, rows * kSecondOut, rows * kThirdOut);
    };
    auto run_singles = [&](const float* row_x, int seq, float* first_y,
                           float* second_y, float* third_y,
                           const instinct::kernel::cuda::Q4Activation* handle) {
        CHECK(instinct::kernel::cuda::linear(
                  first_ptr, instinct::test::kQ4_0, row_x, seq, kFirstOut, kIn,
                  first_y, handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_pair(
                  second_ptr, third_ptr, instinct::test::kQ4_0,
                  instinct::test::kQ4_0, row_x, seq, kSecondOut, kIn, second_y,
                  third_y, handle) == Status::Ok);
    };

    // (a) The deployed decode call with the prepared activation the model
    // passes: all three outputs bitwise with the two calls it replaces.
    const auto decode_x = instinct::test::pattern(kIn);
    CHECK(device_x.upload(decode_x.data(), decode_x.size() * sizeof(float)));
    instinct::kernel::cuda::Q4Activation handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_triple(
              first_ptr, second_ptr, third_ptr, instinct::test::kQ4_0,
              instinct::test::kQ4_0, instinct::test::kQ4_0, normed, 1, kFirstOut,
              kSecondOut, kThirdOut, kIn, fused_first_ptr, fused_second_ptr,
              fused_third_ptr, &handle) == Status::Ok);
    run_singles(normed, 1, ref_first_ptr, ref_second_ptr, ref_third_ptr, &handle);
    compare_seq("prepared", 1);

    // (b) No prepared handle: the in-call quantization must match the singles'
    // on-the-fly quantization too.
    CHECK(instinct::kernel::cuda::linear_q4_triple(
              first_ptr, second_ptr, third_ptr, instinct::test::kQ4_0,
              instinct::test::kQ4_0, instinct::test::kQ4_0, x_ptr, 1, kFirstOut,
              kSecondOut, kThirdOut, kIn, fused_first_ptr, fused_second_ptr,
              fused_third_ptr, nullptr) == Status::Ok);
    run_singles(x_ptr, 1, ref_first_ptr, ref_second_ptr, ref_third_ptr, nullptr);
    compare_seq("quantized", 1);

    // (b.1) Multi-token decode widths (2..4 and the batch width 8) fuse the wq,
    // wk and wv ranges into one grid with the Rows=4 tiles; prepared and
    // in-call quantization paths must stay bitwise with the two calls they
    // replace.
    for (const int width : {2, 3, 4, 8}) {
        const auto width_x = instinct::test::pattern(
            static_cast<std::size_t>(width) * kIn, 9, 4, 17);
        CHECK(device_x.upload(width_x.data(), width_x.size() * sizeof(float)));
        char label[32];
        instinct::kernel::cuda::Q4Activation width_handle;
        CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, width, kIn,
                                                  1e-5f, normed,
                                                  &width_handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_q4_triple(
                  first_ptr, second_ptr, third_ptr, instinct::test::kQ4_0,
                  instinct::test::kQ4_0, instinct::test::kQ4_0, normed, width,
                  kFirstOut, kSecondOut, kThirdOut, kIn, fused_first_ptr,
                  fused_second_ptr, fused_third_ptr, &width_handle) == Status::Ok);
        run_singles(normed, width, ref_first_ptr, ref_second_ptr, ref_third_ptr,
                    &width_handle);
        std::snprintf(label, sizeof(label), "width%d prepared", width);
        compare_seq(label, width);

        CHECK(instinct::kernel::cuda::linear_q4_triple(
                  first_ptr, second_ptr, third_ptr, instinct::test::kQ4_0,
                  instinct::test::kQ4_0, instinct::test::kQ4_0, x_ptr, width,
                  kFirstOut, kSecondOut, kThirdOut, kIn, fused_first_ptr,
                  fused_second_ptr, fused_third_ptr, nullptr) == Status::Ok);
        run_singles(x_ptr, width, ref_first_ptr, ref_second_ptr, ref_third_ptr,
                    nullptr);
        std::snprintf(label, sizeof(label), "width%d quantized", width);
        compare_seq(label, width);
    }

    // (c) A partial prefill width leaves the fused route (seq != 1); the two
    // dispatches it falls back to must stay bitwise with the singles.
    const auto partial_x = instinct::test::pattern(
        static_cast<std::size_t>(kPartial) * kIn, 9, 4, 17);
    CHECK(device_x.upload(partial_x.data(), partial_x.size() * sizeof(float)));
    instinct::kernel::cuda::Q4Activation partial_handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kPartial, kIn,
                                              1e-5f, normed,
                                              &partial_handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_triple(
              first_ptr, second_ptr, third_ptr, instinct::test::kQ4_0,
              instinct::test::kQ4_0, instinct::test::kQ4_0, normed, kPartial,
              kFirstOut, kSecondOut, kThirdOut, kIn, fused_first_ptr,
              fused_second_ptr, fused_third_ptr,
              &partial_handle) == Status::Ok);
    run_singles(normed, kPartial, ref_first_ptr, ref_second_ptr, ref_third_ptr,
                &partial_handle);
    compare_seq("partial chunk", kPartial);

    // (d) Non-Q4_0 types (Q5_K) leave the fused route; the fallback reproduces
    // the singles bitwise (three of them: the two smaller heights differ).
    constexpr int kFallbackFirst = 512;
    constexpr int kFallbackSecond = 256;
    constexpr int kFallbackThird = 384;
    const auto q5_first = instinct::test::q5_k_data(
        static_cast<std::size_t>(kFallbackFirst) * kIn);
    const auto q5_second = instinct::test::q5_k_data(
        static_cast<std::size_t>(kFallbackSecond) * kIn);
    const auto q5_third = instinct::test::q5_k_data(
        static_cast<std::size_t>(kFallbackThird) * kIn);
    instinct::test::DeviceBuffer device_q5_first;
    instinct::test::DeviceBuffer device_q5_second;
    instinct::test::DeviceBuffer device_q5_third;
    CHECK(device_q5_first.allocate(q5_first.size()));
    CHECK(device_q5_first.upload(q5_first.data(), q5_first.size()));
    CHECK(device_q5_second.allocate(q5_second.size()));
    CHECK(device_q5_second.upload(q5_second.data(), q5_second.size()));
    CHECK(device_q5_third.allocate(q5_third.size()));
    CHECK(device_q5_third.upload(q5_third.data(), q5_third.size()));
    const auto* q5_first_ptr = static_cast<const void*>(device_q5_first.data());
    const auto* q5_second_ptr = static_cast<const void*>(device_q5_second.data());
    const auto* q5_third_ptr = static_cast<const void*>(device_q5_third.data());
    CHECK(instinct::kernel::cuda::linear_q4_triple(
              q5_first_ptr, q5_second_ptr, q5_third_ptr,
              instinct::kernel::kTypeQ5_K, instinct::kernel::kTypeQ5_K,
              instinct::kernel::kTypeQ5_K, normed, 1, kFallbackFirst,
              kFallbackSecond, kFallbackThird, kIn, fused_first_ptr,
              fused_second_ptr, fused_third_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              q5_first_ptr, instinct::kernel::kTypeQ5_K, normed, 1,
              kFallbackFirst, kIn, ref_first_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              q5_second_ptr, instinct::kernel::kTypeQ5_K, normed, 1,
              kFallbackSecond, kIn, ref_second_ptr, nullptr) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear(
              q5_third_ptr, instinct::kernel::kTypeQ5_K, normed, 1,
              kFallbackThird, kIn, ref_third_ptr, nullptr) == Status::Ok);
    compare("non-Q4_0 types", kFallbackFirst, kFallbackSecond, kFallbackThird);

    // (e) A stale prepared handle is rejected exactly as the singles reject it.
    instinct::kernel::cuda::Q4Activation stale;
    instinct::kernel::cuda::Q4Activation fresh;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &stale) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &fresh) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_triple(
              first_ptr, second_ptr, third_ptr, instinct::test::kQ4_0,
              instinct::test::kQ4_0, instinct::test::kQ4_0, normed, 1, kFirstOut,
              kSecondOut, kThirdOut, kIn, fused_first_ptr, fused_second_ptr,
              fused_third_ptr, &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear(
              first_ptr, instinct::test::kQ4_0, normed, 1, kFirstOut, kIn,
              ref_first_ptr, &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear_pair(
              second_ptr, third_ptr, instinct::test::kQ4_0,
              instinct::test::kQ4_0, normed, 1, kSecondOut, kIn, ref_second_ptr,
              ref_third_ptr, &stale) == Status::Error);
    std::printf("q4 triple stale handle rejected as the singles do\n");

    // (f) Heights that do not fill a whole row block exercise every group's
    // partial last block: the second and third groups' row bases must land on
    // their own rows, not continue the previous matrix's numbering. The three
    // heights differ, so each reference is a single call (the pair is bitwise
    // with its two singles).
    {
        constexpr int kTailFirst = 19;
        constexpr int kTailSecond = 13;
        constexpr int kTailThird = 21;
        const auto tail_first = instinct::test::q4_0_data(
            static_cast<std::size_t>(kTailFirst) * kIn, 3);
        const auto tail_second = instinct::test::q4_0_data(
            static_cast<std::size_t>(kTailSecond) * kIn, 4);
        const auto tail_third = instinct::test::q4_0_data(
            static_cast<std::size_t>(kTailThird) * kIn, 5);
        instinct::test::DeviceBuffer device_tail_first;
        instinct::test::DeviceBuffer device_tail_second;
        instinct::test::DeviceBuffer device_tail_third;
        CHECK(device_tail_first.allocate(tail_first.size()));
        CHECK(device_tail_first.upload(tail_first.data(), tail_first.size()));
        CHECK(device_tail_second.allocate(tail_second.size()));
        CHECK(device_tail_second.upload(tail_second.data(), tail_second.size()));
        CHECK(device_tail_third.allocate(tail_third.size()));
        CHECK(device_tail_third.upload(tail_third.data(), tail_third.size()));
        const auto* tail_first_ptr =
            static_cast<const void*>(device_tail_first.data());
        const auto* tail_second_ptr =
            static_cast<const void*>(device_tail_second.data());
        const auto* tail_third_ptr =
            static_cast<const void*>(device_tail_third.data());
        CHECK(instinct::kernel::cuda::linear_q4_triple(
                  tail_first_ptr, tail_second_ptr, tail_third_ptr,
                  instinct::test::kQ4_0, instinct::test::kQ4_0,
                  instinct::test::kQ4_0, x_ptr, 1, kTailFirst, kTailSecond,
                  kTailThird, kIn, fused_first_ptr, fused_second_ptr,
                  fused_third_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  tail_first_ptr, instinct::test::kQ4_0, x_ptr, 1, kTailFirst,
                  kIn, ref_first_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  tail_second_ptr, instinct::test::kQ4_0, x_ptr, 1, kTailSecond,
                  kIn, ref_second_ptr, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  tail_third_ptr, instinct::test::kQ4_0, x_ptr, 1, kTailThird,
                  kIn, ref_third_ptr, nullptr) == Status::Ok);
        compare("tail rows", kTailFirst, kTailSecond, kTailThird);
    }

    // (g) The attention prologue's caller-owned tile: at the 128-token tile the
    // pre-norm fills the f16 activation itself (bitwise with the q8 -> f16
    // staging), and the entry's wq single and wk/wv pair consume it instead of
    // staging. The tile-driven calls must stay bitwise with the q8-staged
    // calls, with and without a prepared q8 handle; a dead or shape-mismatched
    // tile must fall back to the in-call quantization, also bitwise.
    const auto full_x = instinct::test::pattern(
        static_cast<std::size_t>(kFull) * kIn, 9, 4, 17);
    CHECK(device_x.upload(full_x.data(), full_x.size() * sizeof(float)));
    instinct::test::DeviceBuffer device_tile;
    CHECK(device_tile.allocate(static_cast<std::size_t>(kFull) * kIn *
                               sizeof(std::uint16_t)));
    instinct::kernel::cuda::Q4Activation full_handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn, 1e-5f,
                                              normed, &full_handle) == Status::Ok);
    run_singles(normed, kFull, ref_first_ptr, ref_second_ptr, ref_third_ptr,
                &full_handle);
    instinct::kernel::cuda::F16Activation produced;
    produced.data = device_tile.data();
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn, 1e-5f,
                                              normed, nullptr,
                                              &produced) == Status::Ok);
    CHECK(produced.seq == kFull);
    CHECK(produced.in_dim == kIn);
    CHECK(produced.data == device_tile.data());
    auto triple_with = [&](const float* input,
                           const instinct::kernel::cuda::Q4Activation* handle,
                           const instinct::kernel::cuda::F16Activation* tile) {
        return instinct::kernel::cuda::linear_q4_triple(
            first_ptr, second_ptr, third_ptr, instinct::test::kQ4_0,
            instinct::test::kQ4_0, instinct::test::kQ4_0, input, kFull, kFirstOut,
            kSecondOut, kThirdOut, kIn, fused_first_ptr, fused_second_ptr,
            fused_third_ptr, handle, tile);
    };
    CHECK(triple_with(normed, nullptr, &produced) == Status::Ok);
    compare_seq("producer tile", kFull);
    CHECK(triple_with(normed, &full_handle, &produced) == Status::Ok);
    compare_seq("tile + q8", kFull);
    // A stale q8 handle is rejected at the prefill tile exactly as the two
    // calls reject it, even though the fused route reads only the tile: the
    // entry keeps their live-handle check.
    instinct::kernel::cuda::Q4Activation stale_full;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn,
                                              1e-5f, normed,
                                              &stale_full) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, kFull, kIn,
                                              1e-5f, normed,
                                              &full_handle) == Status::Ok);
    CHECK(triple_with(normed, &stale_full, &produced) == Status::Error);
    std::printf("q4 triple prefill tile stale handle rejected as the singles "
                "do\n");
    instinct::kernel::cuda::F16Activation dead;
    CHECK(triple_with(normed, nullptr, &dead) == Status::Ok);
    // The dead tile stages from x in-call; the singles do the same.
    run_singles(normed, kFull, ref_first_ptr, ref_second_ptr, ref_third_ptr,
                nullptr);
    compare_seq("dead tile", kFull);
    instinct::kernel::cuda::F16Activation mismatched = produced;
    mismatched.in_dim = kIn / 2;
    CHECK(triple_with(normed, nullptr, &mismatched) == Status::Ok);
    compare_seq("mismatched tile", kFull);
#if defined(INSTINCT_WITH_CROQTILE)
    // Prove the entry consumed the tile instead of staging: name a different
    // f32 buffer as x, so a fallback would quantize that buffer and miss the
    // q8-staged reference. Only the arm route can stay bitwise here.
    const auto other =
        instinct::test::pattern(static_cast<std::size_t>(kFull) * kIn, 2, 1, 3);
    instinct::test::DeviceBuffer device_other;
    CHECK(device_other.allocate(x_bytes));
    CHECK(device_other.upload(other.data(), x_bytes));
    CHECK(triple_with(static_cast<const float*>(device_other.data()), nullptr,
                      &produced) == Status::Ok);
    compare_seq("tile over x", kFull);

    // (h) The fused triple against the two entries it replaces at the full
    // tile: the wq unsplit pipe (which now stores y0 transposed itself) on the
    // default stream while the wk/wv pair's two split8 GEMMs run on the arm's
    // overlay stream, then one paired combine. Both sides run the same kernels
    // over the same tile, so the fused outputs stay bitwise; the row must clear
    // the plan's 2% bar before the model's prefill takes it.
    auto time_calls = [&](auto&& run) {
        for (int warmup = 0; warmup < 2; ++warmup) CHECK(run() == Status::Ok);
        cudaEvent_t start;
        cudaEvent_t stop;
        CHECK(cudaEventCreate(&start) == cudaSuccess);
        CHECK(cudaEventCreate(&stop) == cudaSuccess);
        constexpr int kReps = 10;
        {
            instinct::kernel::cuda::DeferSync defer;
            CHECK(cudaEventRecord(start) == cudaSuccess);
            for (int rep = 0; rep < kReps; ++rep) CHECK(run() == Status::Ok);
            CHECK(cudaEventRecord(stop) == cudaSuccess);
            CHECK(cudaEventSynchronize(stop) == cudaSuccess);
        }
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop) == cudaSuccess);
        CHECK(cudaEventDestroy(start) == cudaSuccess);
        CHECK(cudaEventDestroy(stop) == cudaSuccess);
        return ms / kReps;
    };
    auto run_fused = [&]() { return triple_with(normed, nullptr, &produced); };
    auto run_two_entries = [&]() {
        Status status = instinct::kernel::cuda::linear(
            first_ptr, instinct::test::kQ4_0, normed, kFull, kFirstOut, kIn,
            ref_first_ptr, nullptr, &produced);
        if (status != Status::Ok) return status;
        return instinct::kernel::cuda::linear_pair(
            second_ptr, third_ptr, instinct::test::kQ4_0,
            instinct::test::kQ4_0, normed, kFull, kSecondOut, kIn,
            ref_second_ptr, ref_third_ptr, nullptr, &produced);
    };
    const double fused_ms = time_calls(run_fused);
    const double two_entries_ms = time_calls(run_two_entries);
    std::printf("q4 triple 128/12288+1024+1024/5120: two_entries=%.3f ms "
                "fused=%.3f ms speedup=%.2fx\n",
                two_entries_ms, fused_ms, two_entries_ms / fused_ms);
    CHECK(fused_ms < two_entries_ms * 0.98);
    // Both timed routes end with wq's folded store writing y0 in [token, out]
    // order, so the two buffers the last runs filled must match byte for byte.
    compare_seq("fused vs entries", kFull);
#endif
}

// The batched GDN path needs seq=group to be bitwise identical to B seq=1
// calls, otherwise greedy tokens change with concurrency. Gate the GDN
// projection shapes at the 27B dimensions: wqkv 10240x5120, z 6144x5120,
// beta/alpha 48x5120, ssm_out 5120x6144, for every 2..8-token group width.
void check_gdn_batch_bitwise() {
    constexpr int batch = 8;
    struct Case {
        int out_dim;
        int in_dim;
        std::int32_t type;
        bool plain;
        EpilogueMode mode;
        const char* name;
    };
    constexpr std::int32_t kQ4 = instinct::kernel::kTypeQ4_0;
    constexpr std::int32_t kQ4_1 = instinct::kernel::kTypeQ4_1;
    constexpr std::int32_t kQ5K = instinct::kernel::kTypeQ5_K;
    constexpr std::int32_t kF32 = instinct::kernel::kTypeF32;
    const Case cases[] = {
        {10240, 5120, kQ4, true, EpilogueMode::Sigmoid, "gdn wqkv"},
        {6144, 5120, kQ4, true, EpilogueMode::Sigmoid, "gdn z"},
        {48, 5120, kQ4, false, EpilogueMode::Sigmoid, "gdn beta"},
        {48, 5120, kQ4, false, EpilogueMode::SoftplusAffine, "gdn alpha"},
        {48, 5120, kF32, false, EpilogueMode::Sigmoid, "gdn beta f32"},
        {48, 5120, kF32, false, EpilogueMode::SoftplusAffine, "gdn alpha f32"},
        {5120, 6144, kQ4, false, EpilogueMode::Residual, "gdn ssm_out"},
        {5120, 6144, kQ4_1, false, EpilogueMode::Residual,
         "gdn ssm_out q4_1"},
        {5120, 6144, kQ5K, false, EpilogueMode::Residual,
         "gdn ssm_out q5_k"},
        {517, 768, kQ5K, false, EpilogueMode::Residual,
         "gdn ssm_out q5_k odd"},
        {5120, 17408, kQ4, true, EpilogueMode::Residual, "gdn down q4_0"},
        {5120, 17408, kQ4_1, true, EpilogueMode::Residual, "gdn down q4_1"},
    };
    for (const Case& c : cases) {
        const std::size_t weight_values =
            static_cast<std::size_t>(c.out_dim) * c.in_dim;
        const auto weight = [&] {
            switch (c.type) {
                case kQ4_1:
                    return instinct::test::q4_1_data(weight_values);
                case kQ5K:
                    return instinct::test::q5_k_data(weight_values);
                case kF32:
                    return instinct::test::f32_data(weight_values, 7, 3);
                default:
                    return instinct::test::q4_0_data(weight_values);
            }
        }();
        const auto x =
            instinct::test::pattern(static_cast<std::size_t>(batch) * c.in_dim);
        const auto extra = instinct::test::pattern(
            static_cast<std::size_t>(batch) * c.out_dim, 3, 5, 17);
        const auto bias =
            instinct::test::pattern(static_cast<std::size_t>(c.out_dim), 2, 3, 7);
        const auto scale =
            instinct::test::pattern(static_cast<std::size_t>(c.out_dim), 5, 2, 11);
        instinct::test::DeviceBuffer dw;
        instinct::test::DeviceBuffer dx;
        instinct::test::DeviceBuffer dextra;
        instinct::test::DeviceBuffer dbias;
        instinct::test::DeviceBuffer dscale;
        instinct::test::DeviceBuffer dbatch;
        instinct::test::DeviceBuffer dsingle;
        CHECK(dw.allocate(weight.size()));
        CHECK(dw.upload(weight.data(), weight.size()));
        CHECK(dx.allocate(x.size() * sizeof(float)));
        CHECK(dx.upload(x.data(), x.size() * sizeof(float)));
        CHECK(dextra.allocate(extra.size() * sizeof(float)));
        CHECK(dextra.upload(extra.data(), extra.size() * sizeof(float)));
        CHECK(dbias.allocate(bias.size() * sizeof(float)));
        CHECK(dbias.upload(bias.data(), bias.size() * sizeof(float)));
        CHECK(dscale.allocate(scale.size() * sizeof(float)));
        CHECK(dscale.upload(scale.data(), scale.size() * sizeof(float)));
        CHECK(dbatch.allocate(static_cast<std::size_t>(batch) * c.out_dim *
                              sizeof(float)));
        CHECK(dsingle.allocate(static_cast<std::size_t>(batch) * c.out_dim *
                               sizeof(float)));
        const auto* x_ptr = static_cast<const float*>(dx.data());
        const auto* extra_ptr = static_cast<const float*>(dextra.data());
        auto* batch_ptr = static_cast<float*>(dbatch.data());
        auto* single_ptr = static_cast<float*>(dsingle.data());
        const EpilogueMode mode = c.mode;
        auto call = [&](const float* row_x, int seq, const float* row_extra,
                        float* out) {
            switch (mode) {
                case EpilogueMode::Residual:
                    return instinct::kernel::cuda::linear_residual(
                        dw.data(), c.type, row_x, seq, c.out_dim,
                        c.in_dim, row_extra, out);
                case EpilogueMode::Sigmoid:
                    return instinct::kernel::cuda::linear_sigmoid(
                        dw.data(), c.type, row_x, seq, c.out_dim,
                        c.in_dim, out);
                case EpilogueMode::SoftplusAffine:
                    return instinct::kernel::cuda::linear_softplus_affine(
                        dw.data(), c.type, row_x, seq, c.out_dim,
                        c.in_dim, static_cast<const float*>(dbias.data()),
                        static_cast<const float*>(dscale.data()), out);
                case EpilogueMode::SiluMul:
                    return instinct::kernel::cuda::linear_silu_mul(
                        dw.data(), c.type, row_x, seq, c.out_dim,
                        c.in_dim, row_extra, out);
            }
            return instinct::kernel::cuda::Status::Error;
        };
        auto invoke = [&](const float* row_x, int seq, const float* row_extra,
                          float* out) {
            if (c.plain) {
                return instinct::kernel::cuda::linear(
                    dw.data(), c.type, row_x, seq, c.out_dim,
                    c.in_dim, out);
            }
            return call(row_x, seq, row_extra, out);
        };
        for (int seq = 2; seq <= batch; ++seq) {
            CHECK(invoke(x_ptr, seq, extra_ptr, batch_ptr) ==
                  instinct::kernel::cuda::Status::Ok);
            for (int row = 0; row < seq; ++row) {
                CHECK(invoke(x_ptr + static_cast<std::size_t>(row) * c.in_dim, 1,
                             extra_ptr +
                                 static_cast<std::size_t>(row) * c.out_dim,
                             single_ptr +
                                 static_cast<std::size_t>(row) * c.out_dim) ==
                      instinct::kernel::cuda::Status::Ok);
            }
            const std::size_t elements =
                static_cast<std::size_t>(seq) * c.out_dim;
            std::vector<float> got(elements);
            std::vector<float> want(elements);
            CHECK(dbatch.download(got.data(), elements * sizeof(float)));
            CHECK(dsingle.download(want.data(), elements * sizeof(float)));
            double max_abs = 0.0;
            std::size_t first = elements;
            for (std::size_t i = 0; i < elements; ++i) {
                const double diff =
                    std::fabs(static_cast<double>(got[i]) - want[i]);
                if (diff > 0.0 && first == elements) first = i;
                max_abs = std::max(max_abs, diff);
            }
            std::printf("%s seq=%d batch-vs-single: %s max_abs=%.9g first=%zu\n",
                        c.name, seq, first == elements ? "bitwise" : "DIFF",
                        max_abs, first);
            CHECK(max_abs == 0.0);
        }
    }
}

// Multi-tile prefill outputs must be bitwise with the single-token launch of
// the same rows, catching any tile/grid-order defect in the transposed
// full-tile grid.
void check_prefill_batch_bitwise(const instinct::test::Bytes& weight,
                                 std::int32_t type, int out_dim, int in_dim,
                                 int seq, const char* name) {
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    const std::size_t elements = static_cast<std::size_t>(seq) * out_dim;
    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_batch;
    instinct::test::DeviceBuffer device_single;
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_x.allocate(x.size() * sizeof(float)));
    CHECK(device_batch.allocate(elements * sizeof(float)));
    CHECK(device_single.allocate(elements * sizeof(float)));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
    const auto* x_ptr = static_cast<const float*>(device_x.data());
    auto* batch_ptr = static_cast<float*>(device_batch.data());
    auto* single_ptr = static_cast<float*>(device_single.data());
    CHECK(instinct::kernel::cuda::linear(device_weight.data(), type, x_ptr, seq,
                                         out_dim, in_dim, batch_ptr) ==
          instinct::kernel::cuda::Status::Ok);
    for (int row = 0; row < seq; ++row) {
        CHECK(instinct::kernel::cuda::linear(
                  device_weight.data(), type,
                  x_ptr + static_cast<std::size_t>(row) * in_dim, 1, out_dim,
                  in_dim, single_ptr + static_cast<std::size_t>(row) * out_dim) ==
              instinct::kernel::cuda::Status::Ok);
    }
    std::vector<float> got(elements);
    std::vector<float> want(elements);
    CHECK(device_batch.download(got.data(), elements * sizeof(float)));
    CHECK(device_single.download(want.data(), elements * sizeof(float)));
    const bool bitwise =
        std::memcmp(got.data(), want.data(), elements * sizeof(float)) == 0;
    std::printf("%s: batch=%d bitwise vs single=%s\n", name, seq,
                bitwise ? "bitwise" : "DIFF");
    CHECK(bitwise);
}

// The packed Q6_K decode kernel (the lm_head): every multi-token width 2..8
// shares the weight phase decode across its tokens (widths 2/4 two rows per
// warp, width 8 four rows per warp) and must stay bitwise with the
// single-token decode calls whose per-token arithmetic order it reuses.
void check_q6_k_decode_bitwise() {
    constexpr int in_dim = 512;
    // 255 rows leaves the last four-row warp's trailing rows past out_dim, so
    // the clamped weight pointers and guarded store are exercised too.
    for (const int out_dim : {256, 255}) {
        const auto weight =
            instinct::test::q6_k_data(static_cast<std::size_t>(out_dim) * in_dim);
        for (int seq = 2; seq <= 8; ++seq) {
            check_prefill_batch_bitwise(weight, instinct::kernel::kTypeQ6_K,
                                        out_dim, in_dim, seq,
                                        "cuda linear q6_k decode");
        }
    }
}

// The two-lane Q4_1 dp4a mapping (16 unit slots per warp, two int2 activation
// loads) must stay bitwise with the one-row decode at every token width.
// out_dim 517 is odd and past the 16-block full-tile threshold, so the width
// 2/4 tails run the narrow Rows=3 tile and the wide/full tiles run Rows=4 with
// clamped trailing rows; seq 32 also covers the prefill chunk launches.
void check_q4_1_two_lane_bitwise() {
    constexpr int out_dim = 517;
    constexpr int in_dim = 1024;
    const auto weight =
        instinct::test::q4_1_data(static_cast<std::size_t>(out_dim) * in_dim);
    for (int seq = 2; seq <= 8; ++seq) {
        check_prefill_batch_bitwise(weight, instinct::kernel::kTypeQ4_1, out_dim,
                                    in_dim, seq, "cuda linear q4_1 two-lane");
    }
    check_prefill_batch_bitwise(weight, instinct::kernel::kTypeQ4_1, out_dim,
                                in_dim, 32, "cuda linear q4_1 two-lane");
}

// The two-lane Q5_K decode mapping (two lanes per 32-value sub-block, 16 unit
// slots = two 256-value blocks per warp iteration) must stay bitwise with the
// single-token decode at every batch width. out_dim 517 is odd and in_dim 768
// is three 256-value blocks, so both the row mask and the odd-block-pair guard
// are exercised.
void check_q5_k_two_lane_bitwise() {
    constexpr int out_dim = 517;
    constexpr int in_dim = 768;
    const auto weight =
        instinct::test::q5_k_data(static_cast<std::size_t>(out_dim) * in_dim);
    for (int seq = 2; seq <= 8; ++seq) {
        check_prefill_batch_bitwise(weight, instinct::kernel::kTypeQ5_K, out_dim,
                                    in_dim, seq, "cuda linear q5_k two-lane");
    }
}

// The width-1 two-lane Q5_K decode dispatch now shares the even-block
// specialization and folds the 9B ssm_out in_dim 4096 width: in_dim 4096 runs
// <1,true,true,4096>, other even unit counts run <1,true,true>, and odd unit
// counts keep the guarded <1,true>. All three must match the CPU reference and
// stay bitwise with the multi-token decodes (which run their own even/guarded
// launches) at the same width.
void check_q5_k_width1_static_bitwise() {
    // Q5_K quantizes its activations before dp4a, so the CPU reference carries
    // the same ~2e-3 band as the prefill parity rows.
    constexpr double kTolerance = 0.02;
    {
        constexpr int out_dim = 4096;  // Qwen3.5-9B ssm_out
        constexpr int in_dim = 4096;   // Qwen3.5-9B d_inner
        const auto weight = instinct::test::q5_k_data(
            static_cast<std::size_t>(out_dim) * in_dim);
        check_parity(weight, instinct::kernel::kTypeQ5_K, out_dim, in_dim, 1,
                     "cuda linear q5_k width1 static4096", true, kTolerance,
                     kTolerance);
        for (int seq = 2; seq <= 8; ++seq) {
            check_prefill_batch_bitwise(weight, instinct::kernel::kTypeQ5_K,
                                        out_dim, in_dim, seq,
                                        "cuda linear q5_k width1 static4096");
        }
    }
    // The two-row 4096 tile with trailing rows past out_dim: the last warp's
    // clamped row repeats the last weight row and the epilogue's row guard
    // drops it.
    {
        constexpr int out_dim = 33;
        constexpr int in_dim = 4096;
        const auto weight = instinct::test::q5_k_data(
            static_cast<std::size_t>(out_dim) * in_dim);
        check_parity(weight, instinct::kernel::kTypeQ5_K, out_dim, in_dim, 1,
                     "cuda linear q5_k width1 rows2 tail", true, kTolerance,
                     kTolerance);
        for (int seq = 2; seq <= 4; ++seq) {
            check_prefill_batch_bitwise(weight, instinct::kernel::kTypeQ5_K,
                                        out_dim, in_dim, seq,
                                        "cuda linear q5_k width1 rows2 tail");
        }
        check_epilogue(weight, instinct::kernel::kTypeQ5_K, out_dim, in_dim, 1,
                       EpilogueMode::Residual,
                       "cuda linear q5_k width1 rows2 residual");
    }
    // Even (4 units -> <1,true,true>) and odd (3 units -> <1,true>) widths,
    // with an out_dim that leaves a partial trailing warp block.
    for (const int in_dim : {1024, 768}) {
        constexpr int out_dim = 257;
        const auto weight = instinct::test::q5_k_data(
            static_cast<std::size_t>(out_dim) * in_dim);
        const char* name = in_dim == 1024 ? "cuda linear q5_k width1 even"
                                          : "cuda linear q5_k width1 odd";
        check_parity(weight, instinct::kernel::kTypeQ5_K, out_dim, in_dim, 1,
                     name, true, kTolerance, kTolerance);
        check_prefill_batch_bitwise(weight, instinct::kernel::kTypeQ5_K, out_dim,
                                    in_dim, 4, name);
    }
}

// The width-4 Q4_0/Q4_1 decode tail now runs the Rows=3 four-warp tile: each
// warp covers three output rows and the 5120-row grid is ceil(5120/12)=427
// blocks, with the last block clamping the rows past 5120 (5120 mod 12 = 8).
// The Rows=3 path must be bitwise with four row-single decode calls and within
// the existing CPU-reference tolerance.
void check_q4_width4_rows3_bitwise() {
    using Status = instinct::kernel::cuda::Status;
    constexpr int out_dim = 5120;
    constexpr int in_dim = 512;
    constexpr int seq = 4;
    const std::vector<float> x = instinct::test::pattern(
        static_cast<std::size_t>(seq) * in_dim, 9, 4, 17);
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t y_bytes =
        static_cast<std::size_t>(seq) * out_dim * sizeof(float);
    instinct::test::DeviceBuffer device_x;
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_x.upload(x.data(), x_bytes));
    const auto* x_ptr = static_cast<const float*>(device_x.data());
    const std::int32_t types[2] = {instinct::test::kQ4_0,
                                   instinct::kernel::kTypeQ4_1};
    const char* names[2] = {"q4_0", "q4_1"};
    for (int kind = 0; kind < 2; ++kind) {
        const std::int32_t type = types[kind];
        const auto weight =
            kind == 0
                ? instinct::test::q4_0_data(
                      static_cast<std::size_t>(out_dim) * in_dim)
                : instinct::test::q4_1_data(
                      static_cast<std::size_t>(out_dim) * in_dim);
        instinct::test::DeviceBuffer device_weight;
        instinct::test::DeviceBuffer batch_out;
        instinct::test::DeviceBuffer rows_out;
        CHECK(device_weight.allocate(weight.size()));
        CHECK(batch_out.allocate(y_bytes));
        CHECK(rows_out.allocate(y_bytes));
        CHECK(device_weight.upload(weight.data(), weight.size()));
        float* batch_ptr = static_cast<float*>(batch_out.data());
        float* rows_ptr = static_cast<float*>(rows_out.data());
        CHECK(instinct::kernel::cuda::linear(
                  device_weight.data(), type, x_ptr, seq, out_dim, in_dim,
                  batch_ptr) == Status::Ok);
        for (int row = 0; row < seq; ++row) {
            CHECK(instinct::kernel::cuda::linear(
                      device_weight.data(), type,
                      x_ptr + static_cast<std::size_t>(row) * in_dim, 1, out_dim,
                      in_dim,
                      rows_ptr + static_cast<std::size_t>(row) * out_dim) ==
                  Status::Ok);
        }
        std::vector<float> batch(y_bytes / sizeof(float));
        std::vector<float> rows(batch.size());
        CHECK(batch_out.download(batch.data(), y_bytes));
        CHECK(rows_out.download(rows.data(), y_bytes));
        const bool bitwise =
            std::memcmp(batch.data(), rows.data(), y_bytes) == 0;
        std::printf("q4 rows3 width4 %s out=%d in=%d: %s max_abs=%.9g\n",
                    names[kind], out_dim, in_dim,
                    bitwise ? "bitwise" : "DIFF",
                    instinct::test::max_abs_diff(batch, rows));
        CHECK(bitwise);
        check_parity(weight, type, out_dim, in_dim, seq, names[kind], true, 0.02,
                     0.02);
    }
}

// The width-2 Q4_0/Q4_1 decode tail on the narrow 5120-row grids (ffn_down
// 5120x17408 and attention wo 5120x6144) runs the Rows=3 four-warp tile: each
// warp covers three rows, the grid is ceil(5120/12)=427 four-warp blocks, and
// the last block clamps past row 5120. It must stay bitwise with row-single
// decode calls.
void check_q4_decode_rows3_bitwise() {
    using Status = instinct::kernel::cuda::Status;
    constexpr int kOut = 5120;
    struct Shape {
        std::int32_t type;
        int in_dim;
        const char* name;
    };
    const Shape shapes[3] = {
        {instinct::test::kQ4_0, 17408, "q4_0 down"},
        {instinct::kernel::kTypeQ4_1, 17408, "q4_1 down"},
        {instinct::test::kQ4_0, 6144, "q4_0 wo"},
    };
    for (const Shape& shape : shapes) {
        const std::size_t elements =
            static_cast<std::size_t>(kOut) * shape.in_dim;
        const auto weight = shape.type == instinct::test::kQ4_0
                                ? instinct::test::q4_0_data(elements)
                                : instinct::test::q4_1_data(elements);
        instinct::test::DeviceBuffer device_weight;
        CHECK(device_weight.allocate(weight.size()));
        CHECK(device_weight.upload(weight.data(), weight.size()));
        constexpr int seq = 2;
        const auto x = instinct::test::pattern(
            static_cast<std::size_t>(seq) * shape.in_dim, 9, 4, 17);
        const std::size_t x_bytes = x.size() * sizeof(float);
        const std::size_t y_bytes =
            static_cast<std::size_t>(seq) * kOut * sizeof(float);
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer batch_out;
        instinct::test::DeviceBuffer rows_out;
        CHECK(device_x.allocate(x_bytes));
        CHECK(batch_out.allocate(y_bytes));
        CHECK(rows_out.allocate(y_bytes));
        CHECK(device_x.upload(x.data(), x_bytes));
        const auto* x_ptr = static_cast<const float*>(device_x.data());
        float* batch_ptr = static_cast<float*>(batch_out.data());
        float* rows_ptr = static_cast<float*>(rows_out.data());
        CHECK(instinct::kernel::cuda::linear(
                  device_weight.data(), shape.type, x_ptr, seq, kOut,
                  shape.in_dim, batch_ptr) == Status::Ok);
        for (int row = 0; row < seq; ++row) {
            CHECK(instinct::kernel::cuda::linear(
                      device_weight.data(), shape.type,
                      x_ptr + static_cast<std::size_t>(row) * shape.in_dim, 1,
                      kOut, shape.in_dim,
                      rows_ptr + static_cast<std::size_t>(row) * kOut) ==
                  Status::Ok);
        }
        std::vector<float> batch(y_bytes / sizeof(float));
        std::vector<float> rows(batch.size());
        CHECK(batch_out.download(batch.data(), y_bytes));
        CHECK(rows_out.download(rows.data(), y_bytes));
        const bool bitwise =
            std::memcmp(batch.data(), rows.data(), y_bytes) == 0;
        std::printf("q4 rows3 width2 %s out=%d in=%d: %s max_abs=%.9g\n",
                    shape.name, kOut, shape.in_dim,
                    bitwise ? "bitwise" : "DIFF",
                    instinct::test::max_abs_diff(batch, rows));
        CHECK(bitwise);
    }
}

// The Q4_0 signed-nibble decoder must map every byte's low and high nibble
// (each 0..15) to the exact signed int8 byte (nibble - 8) for all 256 byte
// patterns in every lane-span position, and for random packed words. Compare
// the kernel-visible lane_int8 result against the byte-wise reference.
void check_q4_decode_nibbles() {
    using Block = instinct::kernel::cuda::Q4_0Block;
    alignas(16) std::uint8_t block[Block::kBytes] = {};
    const auto byte_of = [](int packed, int index) {
        return static_cast<std::uint8_t>(
            static_cast<std::uint32_t>(packed) >> (8 * index));
    };
    for (int lane = 0; lane < Block::kLaneStride; ++lane) {
        const int offset = 2 + Block::kLaneStride * lane;
        for (int position = 0; position < 4; ++position) {
            for (int value = 0; value < 256; ++value) {
                std::uint8_t span[4] = {0x1B, 0xE4, 0x72, 0x9D};
                span[position] = static_cast<std::uint8_t>(value);
                std::memcpy(block + offset, span, sizeof(span));
                int low = 0;
                int high = 0;
                Block::lane_int8(block, lane, low, high);
                for (int pos = 0; pos < 4; ++pos) {
                    const int byte = span[pos];
                    const std::uint8_t expected_low = static_cast<std::uint8_t>(
                        static_cast<std::int8_t>((byte & 0x0F) - 8));
                    const std::uint8_t expected_high = static_cast<std::uint8_t>(
                        static_cast<std::int8_t>((byte >> 4) - 8));
                    CHECK(byte_of(low, pos) == expected_low);
                    CHECK(byte_of(high, pos) == expected_high);
                }
            }
        }
    }
    std::uint32_t state = 0x9E3779B9u;
    for (int iter = 0; iter < 10000; ++iter) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        std::uint8_t span[4];
        for (int pos = 0; pos < 4; ++pos) {
            span[pos] = static_cast<std::uint8_t>(state >> (8 * pos));
        }
        const int lane = iter % Block::kLaneStride;
        const int offset = 2 + Block::kLaneStride * lane;
        std::memcpy(block + offset, span, sizeof(span));
        int low = 0;
        int high = 0;
        Block::lane_int8(block, lane, low, high);
        for (int pos = 0; pos < 4; ++pos) {
            const int byte = span[pos];
            const std::uint8_t expected_low = static_cast<std::uint8_t>(
                static_cast<std::int8_t>((byte & 0x0F) - 8));
            const std::uint8_t expected_high = static_cast<std::uint8_t>(
                static_cast<std::int8_t>((byte >> 4) - 8));
            CHECK(byte_of(low, pos) == expected_low);
            CHECK(byte_of(high, pos) == expected_high);
        }
    }
    std::printf("q4_0 signed nibble decode: all 256 byte patterns x 4 positions "
                "and 10000 random packed words bitwise\n");
}

void check_linear() {
    constexpr int out_dim = 64;
    constexpr int in_dim = 256;
    constexpr int seq = 3;
    const auto weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(out_dim) * in_dim);
    check_parity(weight, instinct::test::kQ4_0, out_dim, in_dim, seq, "cuda linear");

    using instinct::kernel::cuda::Status;
    auto call = [&](const void* w, std::int32_t type, int s, int columns) {
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer device_y;
        CHECK(device_x.allocate(static_cast<std::size_t>(seq) * in_dim * sizeof(float)));
        CHECK(device_y.allocate(static_cast<std::size_t>(seq) * out_dim * sizeof(float)));
        return instinct::kernel::cuda::linear(
            w, type, static_cast<const float*>(device_x.data()), s, out_dim, columns,
            static_cast<float*>(device_y.data()));
    };
    CHECK(call(nullptr, instinct::test::kQ4_0, seq, in_dim) == Status::Error);
    CHECK(call(weight.data(), instinct::test::kQ4_0, 0, in_dim) == Status::Error);
    CHECK(call(weight.data(), instinct::test::kQ4_0, seq, in_dim - 1) == Status::Error);
    CHECK(call(weight.data(), 1, seq, in_dim) == Status::Unsupported);
    CHECK(instinct::kernel::cuda::linear_supports(instinct::kernel::kTypeQ8_0));
    CHECK(instinct::kernel::cuda::linear(weight.data(), 1, nullptr, seq, out_dim, in_dim,
                                         nullptr) == Status::Error);

    check_parity(instinct::test::q4_0_data(32), instinct::test::kQ4_0, 1, 32, 65536,
                 "cuda linear chunked seq");
    check_parity(weight, instinct::test::kQ4_0, out_dim, in_dim, 9,
                 "cuda linear q4_0 seq9");
    check_parity(weight, instinct::test::kQ4_0, out_dim, in_dim, 8,
                 "cuda linear q4_0 full tile");
    check_parity(weight, instinct::test::kQ4_0, out_dim, in_dim, 13,
                 "cuda linear q4_0 full plus half tail");
    check_parity(weight, instinct::test::kQ4_0, out_dim, in_dim, 14,
                 "cuda linear q4_0 half plus pair tail");
    check_parity(weight, instinct::test::kQ4_0, out_dim, in_dim, 15,
                 "cuda linear q4_0 half pair single tail");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(16) * 512),
                 instinct::test::kQ4_0, 16, 512, 3,
                 "cuda linear q4_0 two warp passes");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(16) * 128),
                 instinct::test::kQ4_0, 16, 128, 3, "cuda linear q4_0 four units");
    // Units not divisible by the eight units a quad warp covers, including the
    // single-unit case, exercise unit slots that have no unit.
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(16) * 288),
                 instinct::test::kQ4_0, 16, 288, 3, "cuda linear q4_0 unit tail");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(16) * 288),
                 instinct::test::kQ4_0, 16, 288, 4,
                 "cuda linear q4_0 unit tail seq4");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(8) * 96),
                 instinct::test::kQ4_0, 8, 96, 2, "cuda linear q4_0 three units");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(8) * 32),
                 instinct::test::kQ4_0, 8, 32, 2, "cuda linear q4_0 one unit");
    // out_dim not divisible by the four rows a warp covers: the last warp's
    // spare rows are clamped and dropped, so the full tile still has to match.
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(6) * 32),
                 instinct::test::kQ4_0, 6, 32, 8, "cuda linear q4_0 row tail");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(33) * 64),
                 instinct::test::kQ4_0, 33, 64, 8, "cuda linear q4_0 row tail wide");
    check_parity(instinct::test::q4_1_data(static_cast<std::size_t>(13) * 32),
                 instinct::kernel::kTypeQ4_1, 13, 32, 8,
                 "cuda linear q4_1 row tail");
    // Same guard on the Rows=4 tile: out_dim crosses full_tile_rows()'s
    // threshold but its last row block keeps only one of the four rows, which
    // the cooperative store masks per lane instead of per lane 0.
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(517) * 512),
                 instinct::test::kQ4_0, 517, 512, 8,
                 "cuda linear q4_0 row tail full tile");
    const auto f32_weight =
        instinct::test::f32_data(static_cast<std::size_t>(32) * 512, 7, 3);
    check_parity(f32_weight, instinct::kernel::kTypeF32, 32, 512, 2,
                 "cuda linear f32");
    check_parity(f32_weight, instinct::kernel::kTypeF32, 32, 512, 8,
                 "cuda linear f32 full tile");
    check_parity(instinct::test::f32_data(static_cast<std::size_t>(16) * 288, 7, 3),
                 instinct::kernel::kTypeF32, 16, 288, 2, "cuda linear f32 unit tail");
    check_parity(instinct::test::q4_1_data(
                     static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ4_1, 32, 512, 2, "cuda linear q4_1");
    check_parity(instinct::test::q4_1_data(static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ4_1, 32, 512, 8,
                 "cuda linear q4_1 full tile");
    check_parity(instinct::test::q4_1_data(static_cast<std::size_t>(16) * 288),
                 instinct::kernel::kTypeQ4_1, 16, 288, 2,
                 "cuda linear q4_1 unit tail");
    check_parity(instinct::test::q4_1_data(32), instinct::kernel::kTypeQ4_1, 1, 32,
                 65536, "cuda linear q4_1 chunked seq");
    check_parity(instinct::test::q6_k_data(
                     static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ6_K, 32, 512, 9, "cuda linear q6_k");
    check_parity(instinct::test::q5_k_data(
                     static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ5_K, 32, 512, 9, "cuda linear q5_k");
    // The min-term plane is indexed per token row, so a tail launch bases it at
    // its own row: 9 is a full tile plus the one-token width (read from the
    // quantizer's fill) and 10 a full tile plus a multi-token tail (its own
    // pass). Both must land on the right rows.
    check_parity(instinct::test::q5_k_data(
                     static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ5_K, 32, 512, 10,
                 "cuda linear q5_k full plus pair tail");
    check_parity(instinct::test::q5_k_data(
                     static_cast<std::size_t>(8) * 2048),
                 instinct::kernel::kTypeQ5_K, 8, 2048, 1,
                 "cuda linear q5_k decode full warp");
    check_parity(instinct::test::q8_0_data(
                     static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ8_0, 32, 512, 13,
                 "cuda linear q8_0 full plus tails");
    // The deployed prefill chunk: 128 tokens run 16 full-width tiles. out_dim
    // 512 crosses full_tile_rows()'s 16-block threshold, so these cases run the
    // Rows=4 full tile (not the one-row fallback) that the prefill matrices use.
    // Direct CPU-vs-CUDA parity here keeps a tile-split/epilogue defect from
    // being mistaken for reference/association drift.
    const auto prefill = [&](const instinct::test::Bytes& w, std::int32_t type,
                             const char* name) {
        // Q4_0/Q5_K quantize activations before dp4a, so they carry the same
        // ~2e-3 band as test_cuda_real_matrix; the exact lanes keep 1e-4.
        const double tolerance =
            instinct::kernel::cuda::linear_quantizes_activation(type) ? 0.02
                                                                      : 1e-4;
        check_parity(w, type, kFullTileOutDim, kFullTileOutDim, kPrefillChunk, name,
                     /*report_max_abs=*/true, tolerance, tolerance);
    };
    const auto wide_q4_0 = instinct::test::q4_0_data(
        static_cast<std::size_t>(kFullTileOutDim) * kFullTileOutDim);
    check_prefill_batch_bitwise(wide_q4_0, instinct::test::kQ4_0,
                                kFullTileOutDim, kFullTileOutDim, 32,
                                "cuda linear q4_0 prefill multi-tile");
    check_prefill_batch_bitwise(
        instinct::test::q4_1_data(static_cast<std::size_t>(kFullTileOutDim) *
                                  kFullTileOutDim),
        instinct::kernel::kTypeQ4_1, kFullTileOutDim, kFullTileOutDim, 32,
        "cuda linear q4_1 prefill multi-tile");
    prefill(wide_q4_0, instinct::test::kQ4_0, "cuda linear q4_0 prefill chunk");
    prefill(instinct::test::q4_1_data(
                static_cast<std::size_t>(kFullTileOutDim) * kFullTileOutDim),
            instinct::kernel::kTypeQ4_1, "cuda linear q4_1 prefill chunk");
    prefill(instinct::test::q5_k_data(
                static_cast<std::size_t>(kFullTileOutDim) * kFullTileOutDim),
            instinct::kernel::kTypeQ5_K, "cuda linear q5_k prefill chunk");
    prefill(instinct::test::q6_k_data(
                static_cast<std::size_t>(kFullTileOutDim) * kFullTileOutDim),
            instinct::kernel::kTypeQ6_K, "cuda linear q6_k prefill chunk");
    prefill(instinct::test::q8_0_data(
                static_cast<std::size_t>(kFullTileOutDim) * kFullTileOutDim),
            instinct::kernel::kTypeQ8_0, "cuda linear q8_0 prefill chunk");
    prefill(instinct::test::f32_data(
                static_cast<std::size_t>(kFullTileOutDim) * kFullTileOutDim, 7, 3),
            instinct::kernel::kTypeF32, "cuda linear f32 prefill chunk");
    check_epilogue(wide_q4_0, instinct::test::kQ4_0, kFullTileOutDim, kFullTileOutDim,
                   kPrefillChunk, EpilogueMode::Residual,
                   "cuda linear residual q4_0 prefill chunk");
    check_epilogue(wide_q4_0, instinct::test::kQ4_0, kFullTileOutDim, kFullTileOutDim,
                   kPrefillChunk, EpilogueMode::SiluMul,
                   "cuda linear silu_mul q4_0 prefill chunk");
    check_epilogue(weight, instinct::test::kQ4_0, out_dim, in_dim, seq,
                   EpilogueMode::Residual, "cuda linear residual q4_0");
    check_epilogue(weight, instinct::test::kQ4_0, out_dim, in_dim, 13,
                   EpilogueMode::Residual, "cuda linear residual tail offsets");
    check_epilogue(weight, instinct::test::kQ4_0, out_dim, in_dim, seq,
                   EpilogueMode::Sigmoid, "cuda linear sigmoid q4_0");
    check_epilogue(f32_weight, instinct::kernel::kTypeF32, 32, 512, 8,
                   EpilogueMode::Residual, "cuda linear residual f32");
    check_epilogue(f32_weight, instinct::kernel::kTypeF32, 32, 512, 8,
                   EpilogueMode::SiluMul, "cuda linear silu_mul f32");
    check_epilogue(f32_weight, instinct::kernel::kTypeF32, 32, 512, 8,
                   EpilogueMode::Sigmoid, "cuda linear sigmoid f32");
    check_epilogue(f32_weight, instinct::kernel::kTypeF32, 32, 512, 8,
                   EpilogueMode::SoftplusAffine, "cuda linear softplus_affine f32");
    check_epilogue(instinct::test::q5_k_data(static_cast<std::size_t>(8) * 2048),
                   instinct::kernel::kTypeQ5_K, 8, 2048, 4, EpilogueMode::Residual,
                   "cuda linear residual q5_k");
    // Production shape: Q5_K ssm_out is a Residual full tile (8 tokens).
    check_epilogue(instinct::test::q5_k_data(static_cast<std::size_t>(32) * 512),
                   instinct::kernel::kTypeQ5_K, 32, 512, 8, EpilogueMode::Residual,
                   "cuda linear residual q5_k full tile");
    check_epilogue(instinct::test::q5_k_data(static_cast<std::size_t>(8) * 2048),
                   instinct::kernel::kTypeQ5_K, 8, 2048, 1, EpilogueMode::Residual,
                   "cuda linear residual q5_k decode");
    check_epilogue(instinct::test::q5_k_data(static_cast<std::size_t>(8) * 2048),
                   instinct::kernel::kTypeQ5_K, 8, 2048, 1, EpilogueMode::SiluMul,
                   "cuda linear silu_mul q5_k decode");

    {
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer device_y;
        CHECK(device_x.allocate(static_cast<std::size_t>(seq) * in_dim *
                                sizeof(float)));
        CHECK(device_y.allocate(static_cast<std::size_t>(seq) * out_dim *
                                sizeof(float)));
        CHECK(instinct::kernel::cuda::linear_residual(
                  weight.data(), instinct::test::kQ4_0,
                  static_cast<const float*>(device_x.data()), seq, out_dim, in_dim,
                  nullptr, static_cast<float*>(device_y.data())) == Status::Error);
        CHECK(instinct::kernel::cuda::linear_silu_mul(
                  weight.data(), instinct::test::kQ4_0,
                  static_cast<const float*>(device_x.data()), seq, out_dim, in_dim,
                  nullptr, static_cast<float*>(device_y.data())) == Status::Error);
        CHECK(instinct::kernel::cuda::linear_softplus_affine(
                  weight.data(), instinct::test::kQ4_0,
                  static_cast<const float*>(device_x.data()), seq, out_dim, in_dim,
                  nullptr, nullptr, static_cast<float*>(device_y.data())) ==
              Status::Error);
    }
}
// Fused MLP-down q8 handoff at the multi-token decode widths: the gate/up tile
// epilogue writes the down input's q8 values and scales into the secondary
// workspace, skips the f32 up store, and linear_residual consumes the stamped
// secondary Q4Activation handle. The down result and the secondary q8/scales
// must be bitwise with gate_up + quantize_q8_rows + residual for Q4_0 and Q4_1
// down weights at seq 2..4.
void check_mlp_fused_down_q8() {
    using instinct::kernel::cuda::Q4Activation;
    using instinct::kernel::cuda::Status;
    constexpr int kIn = 512;
    constexpr int kFfn = 512;
    constexpr int kHidden = 128;
    constexpr int kBlock = instinct::kernel::cuda::kQ8BlockValues;
    const auto gate_weight =
        instinct::test::q4_0_data(static_cast<std::size_t>(kFfn) * kIn);
    const auto up_weight =
        instinct::test::q4_0_data(static_cast<std::size_t>(kFfn) * kIn, 3);
    const auto down_q4_0 =
        instinct::test::q4_0_data(static_cast<std::size_t>(kHidden) * kFfn, 2);
    const auto down_q4_1 =
        instinct::test::q4_1_data(static_cast<std::size_t>(kHidden) * kFfn);
    const auto norm = instinct::test::pattern(kIn, 5, 2, 13);

    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_up;
    instinct::test::DeviceBuffer device_down0;
    instinct::test::DeviceBuffer device_down1;
    instinct::test::DeviceBuffer device_norm;
    CHECK(device_gate.allocate(gate_weight.size()));
    CHECK(device_gate.upload(gate_weight.data(), gate_weight.size()));
    CHECK(device_up.allocate(up_weight.size()));
    CHECK(device_up.upload(up_weight.data(), up_weight.size()));
    CHECK(device_down0.allocate(down_q4_0.size()));
    CHECK(device_down0.upload(down_q4_0.data(), down_q4_0.size()));
    CHECK(device_down1.allocate(down_q4_1.size()));
    CHECK(device_down1.upload(down_q4_1.data(), down_q4_1.size()));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    const auto* gate_ptr = static_cast<const void*>(device_gate.data());
    const auto* up_ptr = static_cast<const void*>(device_up.data());
    const auto* norm_ptr = static_cast<const float*>(device_norm.data());
    const void* down_ptrs[2] = {
        static_cast<const void*>(device_down0.data()),
        static_cast<const void*>(device_down1.data())};
    const std::int32_t down_types[2] = {instinct::test::kQ4_0,
                                        instinct::kernel::kTypeQ4_1};
    const char* down_names[2] = {"q4_0", "q4_1"};

    for (const int width : {1, 2, 3, 4, 8}) {
        const auto x = instinct::test::pattern(
            static_cast<std::size_t>(width) * kIn, 9, 4, 17);
        const auto residual = instinct::test::pattern(
            static_cast<std::size_t>(width) * kHidden, 3, 5, 17);
        const auto sentinel = instinct::test::pattern(
            static_cast<std::size_t>(width) * kFfn, 11, 3, 5);
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer device_residual;
        instinct::test::DeviceBuffer device_normed;
        instinct::test::DeviceBuffer device_up_fused;
        instinct::test::DeviceBuffer device_ref_up;
        instinct::test::DeviceBuffer device_y_fused;
        instinct::test::DeviceBuffer device_y_ref;
        CHECK(device_x.allocate(x.size() * sizeof(float)));
        CHECK(device_residual.allocate(residual.size() * sizeof(float)));
        CHECK(device_normed.allocate(x.size() * sizeof(float)));
        CHECK(device_up_fused.allocate(sentinel.size() * sizeof(float)));
        CHECK(device_ref_up.allocate(sentinel.size() * sizeof(float)));
        CHECK(device_y_fused.allocate(
            static_cast<std::size_t>(width) * kHidden * sizeof(float)));
        CHECK(device_y_ref.allocate(
            static_cast<std::size_t>(width) * kHidden * sizeof(float)));
        CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
        CHECK(device_residual.upload(residual.data(),
                                     residual.size() * sizeof(float)));
        const auto* x_ptr = static_cast<const float*>(device_x.data());
        const auto* residual_ptr =
            static_cast<const float*>(device_residual.data());
        auto* normed = static_cast<float*>(device_normed.data());
        auto* up_fused_ptr = static_cast<float*>(device_up_fused.data());
        auto* ref_up_ptr = static_cast<float*>(device_ref_up.data());
        auto* y_fused_ptr = static_cast<float*>(device_y_fused.data());
        auto* y_ref_ptr = static_cast<float*>(device_y_ref.data());
        for (const bool prepared : {true, false}) {
            const float* input_ptr = x_ptr;
            Q4Activation input_handle;
            if (prepared) {
                CHECK(instinct::kernel::cuda::rms_norm_q4(
                          x_ptr, norm_ptr, width, kIn, 1e-5f, normed,
                          &input_handle) == Status::Ok);
                input_ptr = normed;
            }
            CHECK(device_up_fused.upload(sentinel.data(),
                                         sentinel.size() * sizeof(float)));
            for (int down = 0; down < 2; ++down) {
                Q4Activation up_q8;
                const std::int32_t down_type = down_types[down];
                if (prepared) {
                    CHECK(instinct::kernel::cuda::rms_norm_q4(
                              x_ptr, norm_ptr, width, kIn, 1e-5f, normed,
                              &input_handle) == Status::Ok);
                }
                CHECK(instinct::kernel::cuda::linear_gate_up(
                          gate_ptr, up_ptr, instinct::test::kQ4_0,
                          instinct::test::kQ4_0, input_ptr, width, kFfn, kIn,
                          nullptr, up_fused_ptr,
                          prepared ? &input_handle : nullptr, nullptr, down_type,
                          nullptr, &up_q8) == Status::Ok);
                CHECK(up_q8.seq == width);
                CHECK(up_q8.in_dim == kFfn);
                CHECK(up_q8.generation != 0);
                CHECK(!up_q8.with_terms);
                CHECK(up_q8.secondary);
                // The fused epilogue must skip the f32 up store.
                std::vector<float> up_bytes(sentinel.size());
                CHECK(device_up_fused.download(up_bytes.data(),
                                               sentinel.size() * sizeof(float)));
                CHECK(std::memcmp(up_bytes.data(), sentinel.data(),
                                  sentinel.size() * sizeof(float)) == 0);
                CHECK(instinct::kernel::cuda::linear_residual(
                          down_ptrs[down], down_type, up_fused_ptr, width,
                          kHidden, kFfn, residual_ptr, y_fused_ptr, nullptr,
                          &up_q8) == Status::Ok);

                // Reference: the unfused gate/up pair (writes f32 up) followed by
                // the down residual that quantizes it itself.
                Q4Activation ref_input;
                const float* ref_input_ptr = input_ptr;
                if (prepared) {
                    CHECK(instinct::kernel::cuda::rms_norm_q4(
                              x_ptr, norm_ptr, width, kIn, 1e-5f, normed,
                              &ref_input) == Status::Ok);
                    ref_input_ptr = normed;
                }
                CHECK(instinct::kernel::cuda::linear_gate_up(
                          gate_ptr, up_ptr, instinct::test::kQ4_0,
                          instinct::test::kQ4_0, ref_input_ptr, width, kFfn, kIn,
                          nullptr, ref_up_ptr,
                          prepared ? &ref_input : nullptr, nullptr, -1, nullptr,
                          nullptr) == Status::Ok);
                CHECK(instinct::kernel::cuda::linear_residual(
                          down_ptrs[down], down_type, ref_up_ptr, width, kHidden,
                          kFfn, residual_ptr, y_ref_ptr, nullptr, nullptr) ==
                      Status::Ok);
                const std::size_t y_elements =
                    static_cast<std::size_t>(width) * kHidden;
                std::vector<float> got(y_elements);
                std::vector<float> want(y_elements);
                CHECK(device_y_fused.download(got.data(),
                                              y_elements * sizeof(float)));
                CHECK(device_y_ref.download(want.data(),
                                            y_elements * sizeof(float)));
                const bool out_ok =
                    std::memcmp(got.data(), want.data(),
                                y_elements * sizeof(float)) == 0;
                const std::size_t q8_elements =
                    static_cast<std::size_t>(width) * kFfn;
                const std::size_t scales_count =
                    static_cast<std::size_t>(width) * (kFfn / kBlock);
                std::vector<std::int8_t> sec_q8(q8_elements);
                std::vector<float> sec_scales(scales_count);
                std::vector<std::int8_t> ref_q8(q8_elements);
                std::vector<float> ref_scales(scales_count);
                instinct::test::check_cuda(
                    cudaMemcpy(sec_q8.data(),
                               instinct::kernel::cuda::q8_secondary_workspace.values,
                               q8_elements * sizeof(std::int8_t),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy secondary q8 values");
                instinct::test::check_cuda(
                    cudaMemcpy(sec_scales.data(),
                               instinct::kernel::cuda::q8_secondary_workspace.scales,
                               scales_count * sizeof(float),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy secondary q8 scales");
                // The reference down residual left its quantized up in the
                // primary workspace.
                instinct::test::check_cuda(
                    cudaMemcpy(ref_q8.data(),
                               instinct::kernel::cuda::q8_workspace.values,
                               q8_elements * sizeof(std::int8_t),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy reference q8 values");
                instinct::test::check_cuda(
                    cudaMemcpy(ref_scales.data(),
                               instinct::kernel::cuda::q8_workspace.scales,
                               scales_count * sizeof(float),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy reference q8 scales");
                const bool q8_ok =
                    std::memcmp(sec_q8.data(), ref_q8.data(), q8_elements) == 0;
                const bool scales_ok =
                    std::memcmp(sec_scales.data(), ref_scales.data(),
                                scales_count * sizeof(float)) == 0;
                std::printf("mlp fused down q8 seq=%d down=%s prepared=%d: "
                            "down=%s q8=%s scales=%s up_store=skipped\n",
                            width, down_names[down], prepared ? 1 : 0,
                            out_ok ? "bitwise" : "DIFF",
                            q8_ok ? "bitwise" : "DIFF",
                            scales_ok ? "bitwise" : "DIFF");
                CHECK(out_ok);
                CHECK(q8_ok);
                CHECK(scales_ok);
            }
        }
    }

    // The emit_q8 guard exits at width 1: an out_dim that is not a whole 32-row
    // q8 block multiple (48) or a non-quantizing down type (-1) keeps the
    // one-row gate/up kernel, writes the f32 up row, and leaves the handle
    // empty so the down row quantizes inline.
    {
        constexpr int kGuardOut = 48;
        const auto guard_gate = instinct::test::q4_0_data(
            static_cast<std::size_t>(kGuardOut) * kIn);
        const auto guard_up = instinct::test::q4_0_data(
            static_cast<std::size_t>(kGuardOut) * kIn, 3);
        const auto guard_x = instinct::test::pattern(kIn, 9, 4, 17);
        instinct::test::DeviceBuffer device_gate;
        instinct::test::DeviceBuffer device_up;
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer device_up_fused;
        instinct::test::DeviceBuffer device_up_ref;
        CHECK(device_gate.allocate(guard_gate.size()));
        CHECK(device_gate.upload(guard_gate.data(), guard_gate.size()));
        CHECK(device_up.allocate(guard_up.size()));
        CHECK(device_up.upload(guard_up.data(), guard_up.size()));
        CHECK(device_x.allocate(guard_x.size() * sizeof(float)));
        CHECK(device_x.upload(guard_x.data(), guard_x.size() * sizeof(float)));
        CHECK(device_up_fused.allocate(static_cast<std::size_t>(kFfn) *
                                       sizeof(float)));
        CHECK(device_up_ref.allocate(static_cast<std::size_t>(kFfn) *
                                     sizeof(float)));
        const auto* x_ptr = static_cast<const float*>(device_x.data());
        auto* up_fused = static_cast<float*>(device_up_fused.data());
        auto* up_ref = static_cast<float*>(device_up_ref.data());
        // (1) out_dim 48 (not a 32-row q8 block multiple) with a Q4_0 down.
        Q4Activation guard_q8;
        CHECK(instinct::kernel::cuda::linear_gate_up(
                  device_gate.data(), device_up.data(), instinct::test::kQ4_0,
                  instinct::test::kQ4_0, x_ptr, 1, kGuardOut, kIn, nullptr,
                  up_fused, nullptr, nullptr, instinct::test::kQ4_0, nullptr,
                  &guard_q8) == Status::Ok);
        CHECK(guard_q8.generation == 0);
        CHECK(instinct::kernel::cuda::linear(
                  device_gate.data(), instinct::test::kQ4_0, x_ptr, 1, kGuardOut,
                  kIn, up_ref, nullptr) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_silu_mul(
                  device_up.data(), instinct::test::kQ4_0, x_ptr, 1, kGuardOut,
                  kIn, up_ref, up_ref, nullptr) == Status::Ok);
        std::vector<float> fused_up(kGuardOut);
        std::vector<float> ref_up(kGuardOut);
        CHECK(device_up_fused.download(fused_up.data(),
                                       kGuardOut * sizeof(float)));
        CHECK(device_up_ref.download(ref_up.data(), kGuardOut * sizeof(float)));
        const bool up_ok =
            std::memcmp(fused_up.data(), ref_up.data(),
                        kGuardOut * sizeof(float)) == 0;
        // (2) A non-quantizing down type (-1) at width 1 on a valid out_dim.
        Q4Activation nq_q8;
        CHECK(instinct::kernel::cuda::linear_gate_up(
                  gate_ptr, up_ptr, instinct::test::kQ4_0,
                  instinct::test::kQ4_0, x_ptr, 1, kFfn, kIn, nullptr, up_fused,
                  nullptr, nullptr, -1, nullptr, &nq_q8) == Status::Ok);
        CHECK(nq_q8.generation == 0);
        std::printf("mlp fused down q8 guard exits (out_dim=48, down_type=-1): "
                    "up=%s handle=empty\n",
                    up_ok ? "bitwise" : "DIFF");
        CHECK(up_ok);
    }
}

// The GDN prologue pair at the 9B's decode shape: two Q4_0 wide matrices and a
// Q8_0 narrow beta/alpha pair (32x5120). The fused decode-width launch must
// stay bitwise with the four single calls (wide, second, and the two Q8_0
// narrow row-split dispatches) with and without a prepared handle; the guard
// exits (non-narrow Q8_0 out_dim, stale handle, non-fused widths) must
// reproduce the singles byte for byte.
void check_gdn_prologue_pair_q8_narrow() {
    using instinct::kernel::cuda::Status;
    constexpr int kWideOut = 10240;
    constexpr int kSecondOut = 6144;
    constexpr int kNarrowOut = 32;  // Qwen3.5-9B n_v_heads
    constexpr int kIn = 4096;       // Qwen3.5-9B embedding_length
    const auto wide_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kWideOut) * kIn);
    const auto second_weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(kSecondOut) * kIn, 1);
    const auto sigmoid_weight = instinct::test::q8_0_data(
        static_cast<std::size_t>(kNarrowOut) * kIn, 2);
    const auto softplus_weight = instinct::test::q8_0_data(
        static_cast<std::size_t>(kNarrowOut) * kIn, 3);
    const auto bias = instinct::test::pattern(kNarrowOut, 3, 5, 17);
    const auto scale = instinct::test::pattern(kNarrowOut, 7, 2, 11);
    const auto norm = instinct::test::pattern(kIn, 5, 2, 13);
    const auto x = instinct::test::pattern(kIn, 9, 4, 17);

    instinct::test::DeviceBuffer device_wide;
    instinct::test::DeviceBuffer device_second;
    instinct::test::DeviceBuffer device_sigmoid;
    instinct::test::DeviceBuffer device_softplus;
    instinct::test::DeviceBuffer device_bias;
    instinct::test::DeviceBuffer device_scale;
    instinct::test::DeviceBuffer device_norm;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_normed;
    instinct::test::DeviceBuffer fused_wide;
    instinct::test::DeviceBuffer fused_second;
    instinct::test::DeviceBuffer fused_sigmoid;
    instinct::test::DeviceBuffer fused_softplus;
    instinct::test::DeviceBuffer ref_wide;
    instinct::test::DeviceBuffer ref_second;
    instinct::test::DeviceBuffer ref_sigmoid;
    instinct::test::DeviceBuffer ref_softplus;
    CHECK(device_wide.allocate(wide_weight.size()));
    CHECK(device_wide.upload(wide_weight.data(), wide_weight.size()));
    CHECK(device_second.allocate(second_weight.size()));
    CHECK(device_second.upload(second_weight.data(), second_weight.size()));
    CHECK(device_sigmoid.allocate(sigmoid_weight.size()));
    CHECK(device_sigmoid.upload(sigmoid_weight.data(), sigmoid_weight.size()));
    CHECK(device_softplus.allocate(softplus_weight.size()));
    CHECK(device_softplus.upload(softplus_weight.data(), softplus_weight.size()));
    CHECK(device_bias.allocate(bias.size() * sizeof(float)));
    CHECK(device_bias.upload(bias.data(), bias.size() * sizeof(float)));
    CHECK(device_scale.allocate(scale.size() * sizeof(float)));
    CHECK(device_scale.upload(scale.data(), scale.size() * sizeof(float)));
    CHECK(device_norm.allocate(norm.size() * sizeof(float)));
    CHECK(device_norm.upload(norm.data(), norm.size() * sizeof(float)));
    CHECK(device_x.allocate(x.size() * sizeof(float)));
    CHECK(device_x.upload(x.data(), x.size() * sizeof(float)));
    CHECK(device_normed.allocate(x.size() * sizeof(float)));
    const std::size_t wide_bytes =
        static_cast<std::size_t>(kWideOut) * sizeof(float);
    const std::size_t second_bytes =
        static_cast<std::size_t>(kSecondOut) * sizeof(float);
    const std::size_t narrow_bytes =
        static_cast<std::size_t>(kNarrowOut) * sizeof(float);
    CHECK(fused_wide.allocate(wide_bytes));
    CHECK(fused_second.allocate(second_bytes));
    CHECK(fused_sigmoid.allocate(narrow_bytes));
    CHECK(fused_softplus.allocate(narrow_bytes));
    CHECK(ref_wide.allocate(wide_bytes));
    CHECK(ref_second.allocate(second_bytes));
    CHECK(ref_sigmoid.allocate(narrow_bytes));
    CHECK(ref_softplus.allocate(narrow_bytes));

    const auto* wide_ptr = static_cast<const void*>(device_wide.data());
    const auto* second_ptr = static_cast<const void*>(device_second.data());
    const auto* sigmoid_ptr = static_cast<const void*>(device_sigmoid.data());
    const auto* softplus_ptr = static_cast<const void*>(device_softplus.data());
    const auto* bias_ptr = static_cast<const float*>(device_bias.data());
    const auto* scale_ptr = static_cast<const float*>(device_scale.data());
    const auto* norm_ptr = static_cast<const float*>(device_norm.data());
    const auto* x_ptr = static_cast<const float*>(device_x.data());
    auto* normed = static_cast<float*>(device_normed.data());
    auto* fused_wide_ptr = static_cast<float*>(fused_wide.data());
    auto* fused_second_ptr = static_cast<float*>(fused_second.data());
    auto* fused_sigmoid_ptr = static_cast<float*>(fused_sigmoid.data());
    auto* fused_softplus_ptr = static_cast<float*>(fused_softplus.data());
    auto* ref_wide_ptr = static_cast<float*>(ref_wide.data());
    auto* ref_second_ptr = static_cast<float*>(ref_second.data());
    auto* ref_sigmoid_ptr = static_cast<float*>(ref_sigmoid.data());
    auto* ref_softplus_ptr = static_cast<float*>(ref_softplus.data());

    auto bitwise = [](instinct::test::DeviceBuffer& left,
                      instinct::test::DeviceBuffer& right,
                      std::size_t elements) {
        std::vector<float> a(elements);
        std::vector<float> b(elements);
        CHECK(left.download(a.data(), elements * sizeof(float)));
        CHECK(right.download(b.data(), elements * sizeof(float)));
        return std::memcmp(a.data(), b.data(), elements * sizeof(float)) == 0;
    };
    auto compare = [&](const char* name) {
        const bool wide_ok = bitwise(fused_wide, ref_wide, kWideOut);
        const bool second_ok = bitwise(fused_second, ref_second, kSecondOut);
        const bool sigmoid_ok = bitwise(fused_sigmoid, ref_sigmoid, kNarrowOut);
        const bool softplus_ok =
            bitwise(fused_softplus, ref_softplus, kNarrowOut);
        std::printf("gdn prologue q8 narrow %-14s wqkv=%s z=%s beta=%s alpha=%s\n",
                    name, wide_ok ? "bitwise" : "DIFF",
                    second_ok ? "bitwise" : "DIFF",
                    sigmoid_ok ? "bitwise" : "DIFF",
                    softplus_ok ? "bitwise" : "DIFF");
        CHECK(wide_ok);
        CHECK(second_ok);
        CHECK(sigmoid_ok);
        CHECK(softplus_ok);
    };
    auto run_singles = [&](const float* row_x, int seq, float* wide_y,
                           float* second_y, float* sigmoid_y, float* softplus_y,
                           const instinct::kernel::cuda::Q4Activation* handle) {
        CHECK(instinct::kernel::cuda::linear(
                  wide_ptr, instinct::test::kQ4_0, row_x, seq, kWideOut, kIn,
                  wide_y, handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear(
                  second_ptr, instinct::test::kQ4_0, row_x, seq, kSecondOut, kIn,
                  second_y, handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_sigmoid(
                  sigmoid_ptr, instinct::kernel::kTypeQ8_0, row_x, seq, kNarrowOut,
                  kIn, sigmoid_y, handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_softplus_affine(
                  softplus_ptr, instinct::kernel::kTypeQ8_0, row_x, seq, kNarrowOut,
                  kIn, bias_ptr, scale_ptr, softplus_y, handle) == Status::Ok);
    };

    // (a) The deployed decode call with the prepared activation the model
    // passes: all four outputs bitwise with the four single calls.
    instinct::kernel::cuda::Q4Activation handle;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &handle) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeQ8_0, normed, 1, kWideOut, kSecondOut,
              kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              &handle) == Status::Ok);
    run_singles(normed, 1, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                ref_softplus_ptr, &handle);
    compare("prepared");

    // (b) No prepared handle: the in-call quantization must match the singles'
    // on-the-fly quantization too.
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeQ8_0, x_ptr, 1, kWideOut, kSecondOut,
              kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              nullptr) == Status::Ok);
    run_singles(x_ptr, 1, ref_wide_ptr, ref_second_ptr, ref_sigmoid_ptr,
                ref_softplus_ptr, nullptr);
    compare("quantized");

    // (c) The narrow out_dim envelope: out_dim 64 still fuses (boundary), 128
    // leaves the fused route and the four dispatches stay bitwise.
    for (const int out_dim : {64, 128}) {
        const auto w_sig = instinct::test::q8_0_data(
            static_cast<std::size_t>(out_dim) * kIn, 4);
        const auto w_soft = instinct::test::q8_0_data(
            static_cast<std::size_t>(out_dim) * kIn, 5);
        instinct::test::DeviceBuffer d_sig, d_soft, d_bias, d_scale;
        instinct::test::DeviceBuffer f_sig, f_soft, r_sig, r_soft;
        const auto b = instinct::test::pattern(out_dim, 3, 5, 17);
        const auto s = instinct::test::pattern(out_dim, 7, 2, 11);
        CHECK(d_sig.allocate(w_sig.size()));
        CHECK(d_sig.upload(w_sig.data(), w_sig.size()));
        CHECK(d_soft.allocate(w_soft.size()));
        CHECK(d_soft.upload(w_soft.data(), w_soft.size()));
        CHECK(d_bias.allocate(b.size() * sizeof(float)));
        CHECK(d_bias.upload(b.data(), b.size() * sizeof(float)));
        CHECK(d_scale.allocate(s.size() * sizeof(float)));
        CHECK(d_scale.upload(s.data(), s.size() * sizeof(float)));
        const std::size_t nb = static_cast<std::size_t>(out_dim) * sizeof(float);
        CHECK(f_sig.allocate(nb));
        CHECK(f_soft.allocate(nb));
        CHECK(r_sig.allocate(nb));
        CHECK(r_soft.allocate(nb));
        const auto* sp = static_cast<const void*>(d_sig.data());
        const auto* so = static_cast<const void*>(d_soft.data());
        const auto* bp = static_cast<const float*>(d_bias.data());
        const auto* sc = static_cast<const float*>(d_scale.data());
        auto* fs = static_cast<float*>(f_sig.data());
        auto* fo = static_cast<float*>(f_soft.data());
        auto* rs = static_cast<float*>(r_sig.data());
        auto* ro = static_cast<float*>(r_soft.data());
        CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
                  wide_ptr, second_ptr, sp, so,
                  instinct::test::kQ4_0, instinct::test::kQ4_0,
                  instinct::kernel::kTypeQ8_0, normed, 1, kWideOut, kSecondOut,
                  out_dim, kIn, bp, sc, fused_wide_ptr, fused_second_ptr, fs, fo,
                  &handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_sigmoid(
                  sp, instinct::kernel::kTypeQ8_0, normed, 1, out_dim, kIn, rs,
                  &handle) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_softplus_affine(
                  so, instinct::kernel::kTypeQ8_0, normed, 1, out_dim, kIn, bp, sc,
                  ro, &handle) == Status::Ok);
        const bool sig_ok = bitwise(f_sig, r_sig, out_dim);
        const bool soft_ok = bitwise(f_soft, r_soft, out_dim);
        std::printf("gdn prologue q8 narrow out_dim=%d beta=%s alpha=%s\n", out_dim,
                    sig_ok ? "bitwise" : "DIFF", soft_ok ? "bitwise" : "DIFF");
        CHECK(sig_ok);
        CHECK(soft_ok);
    }

    // (d) Widths other than 1 keep the four dispatches; the result stays
    // bitwise with the singles at width 2 as well.
    {
        const auto x2 = instinct::test::pattern(
            static_cast<std::size_t>(2) * kIn, 9, 4, 17);
        instinct::test::DeviceBuffer d_x2, d_normed2, f_w2, f_s2, f_sig2,
            f_soft2, r_w2, r_s2, r_sig2, r_soft2;
        CHECK(d_x2.allocate(x2.size() * sizeof(float)));
        CHECK(d_x2.upload(x2.data(), x2.size() * sizeof(float)));
        CHECK(d_normed2.allocate(x2.size() * sizeof(float)));
        const std::size_t wb = static_cast<std::size_t>(2) * kWideOut * sizeof(float);
        const std::size_t sb =
            static_cast<std::size_t>(2) * kSecondOut * sizeof(float);
        const std::size_t nb =
            static_cast<std::size_t>(2) * kNarrowOut * sizeof(float);
        CHECK(f_w2.allocate(wb));
        CHECK(f_s2.allocate(sb));
        CHECK(f_sig2.allocate(nb));
        CHECK(f_soft2.allocate(nb));
        CHECK(r_w2.allocate(wb));
        CHECK(r_s2.allocate(sb));
        CHECK(r_sig2.allocate(nb));
        CHECK(r_soft2.allocate(nb));
        auto* n2 = static_cast<float*>(d_normed2.data());
        instinct::kernel::cuda::Q4Activation h2;
        CHECK(instinct::kernel::cuda::rms_norm_q4(
                  static_cast<const float*>(d_x2.data()), norm_ptr, 2, kIn, 1e-5f,
                  n2, &h2) == Status::Ok);
        CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
                  wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
                  instinct::test::kQ4_0, instinct::test::kQ4_0,
                  instinct::kernel::kTypeQ8_0, n2, 2, kWideOut, kSecondOut,
                  kNarrowOut, kIn, bias_ptr, scale_ptr,
                  static_cast<float*>(f_w2.data()),
                  static_cast<float*>(f_s2.data()),
                  static_cast<float*>(f_sig2.data()),
                  static_cast<float*>(f_soft2.data()), &h2) == Status::Ok);
        run_singles(n2, 2, static_cast<float*>(r_w2.data()),
                    static_cast<float*>(r_s2.data()),
                    static_cast<float*>(r_sig2.data()),
                    static_cast<float*>(r_soft2.data()), &h2);
        const bool sig_ok = bitwise(f_sig2, r_sig2, 2 * kNarrowOut);
        const bool soft_ok = bitwise(f_soft2, r_soft2, 2 * kNarrowOut);
        std::printf("gdn prologue q8 narrow width2 beta=%s alpha=%s\n",
                    sig_ok ? "bitwise" : "DIFF", soft_ok ? "bitwise" : "DIFF");
        CHECK(sig_ok);
        CHECK(soft_ok);
    }

    // (e) A stale prepared handle is rejected exactly as the singles do.
    instinct::kernel::cuda::Q4Activation stale;
    instinct::kernel::cuda::Q4Activation fresh;
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &stale) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm_q4(x_ptr, norm_ptr, 1, kIn, 1e-5f,
                                              normed, &fresh) == Status::Ok);
    CHECK(instinct::kernel::cuda::linear_q4_pair_narrow_pair(
              wide_ptr, second_ptr, sigmoid_ptr, softplus_ptr,
              instinct::test::kQ4_0, instinct::test::kQ4_0,
              instinct::kernel::kTypeQ8_0, normed, 1, kWideOut, kSecondOut,
              kNarrowOut, kIn, bias_ptr, scale_ptr, fused_wide_ptr,
              fused_second_ptr, fused_sigmoid_ptr, fused_softplus_ptr,
              &stale) == Status::Error);
    CHECK(instinct::kernel::cuda::linear(
              wide_ptr, instinct::test::kQ4_0, normed, 1, kWideOut, kIn,
              ref_wide_ptr, &stale) == Status::Error);
    std::printf("gdn prologue q8 narrow stale handle rejected as the singles do\n");
}

// The narrow Q8_0 row split (Qwen3.5-9B's ssm_beta/ssm_alpha are Q8_0, out_dim
// 32): out_dim <= 64 runs one block per output row with eight warps splitting
// the reduction, and out_dim above the envelope keeps the generic warp tile.
// Both paths must stay within the f32 tolerance of the CPU reference and
// bitwise between batch and single calls (same reduction order per token).
void check_q8_row_split() {
    for (const int out_dim : {32, 48, 64, 65, 128}) {
        const auto weight =
            instinct::test::q8_0_data(static_cast<std::size_t>(out_dim) * 5120);
        for (const int seq : {1, 2, 3, 8, 9}) {
            char name[64];
            std::snprintf(name, sizeof(name), "cuda linear q8_0 out=%d seq=%d",
                          out_dim, seq);
            check_parity(weight, instinct::kernel::kTypeQ8_0, out_dim, 5120, seq,
                         name);
        }
        check_prefill_batch_bitwise(weight, instinct::kernel::kTypeQ8_0, out_dim,
                                    5120, 8, "cuda linear q8_0 narrow decode");
        if (out_dim == 32) {
            check_epilogue(weight, instinct::kernel::kTypeQ8_0, 32, 5120, 2,
                           EpilogueMode::Sigmoid,
                           "cuda linear q8_0 narrow sigmoid");
            check_epilogue(weight, instinct::kernel::kTypeQ8_0, 32, 5120, 2,
                           EpilogueMode::SoftplusAffine,
                           "cuda linear q8_0 narrow softplus_affine");
        }
    }
}

// Time the 27B MLP gate shape at the serving sweep's decode widths and at
// prefill chunk widths; this is a readout, not a gate (no performance assert).
// Prefill re-reads the weight once per 8-token tile, so the per-token cost
// and effective bandwidth bound the upside of a different linear tile.
void check_batch_scaling() {
    constexpr int out_dim = 17408;  // Qwen3.8-27B feed_forward_length
    constexpr int in_dim = 5120;    // embedding_length
    const auto weight =
        instinct::test::q4_0_data(static_cast<std::size_t>(out_dim) * in_dim);
    time_batches("linear q4", weight, out_dim, in_dim,
                 {1, 2, 4, 8, 16, 32, 64, 128}, /*with_extra=*/false,
                 [&](const void* w, const float* x, int batch, const float*,
                     float* y) {
                     return instinct::kernel::cuda::linear(
                         w, instinct::test::kQ4_0, x, batch, out_dim, in_dim, y);
                 });
}

}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA linear", [] {
        check_linear();
        check_q4_decode_nibbles();
        check_q4_width4_rows3_bitwise();
        check_q6_k_decode_bitwise();
        check_q4_1_two_lane_bitwise();
        check_q5_k_two_lane_bitwise();
        check_q5_k_width1_static_bitwise();
        check_q4_decode_rows3_bitwise();
        check_rms_norm_q4();
        check_q8_quantizer();
        check_silu_mul_q8_fill();
        check_gdn_ssm_out_handoff();
        check_sigmoid_mul_q8_fill();
        check_wo_q8_handoff();
        check_block_output_tile_handoff();
        check_batch_scaling();
        check_q5k_scaling();
        check_q4_narrow_scaling();
        check_q4_pair();
        check_q4_pair_guard();
        check_mlp_gate_up_pair();
        check_mlp_fused_down_q8();
        check_alpha_beta_scaling();
        check_alpha_beta_pair();
        check_alpha_beta_pair_guard();
        check_gdn_prologue_pair();
        check_q4_triple();
        check_gdn_batch_bitwise();
        check_q8_row_split();
        check_gdn_prologue_pair_q8_narrow();
    });
}
