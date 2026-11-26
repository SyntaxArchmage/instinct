#include "cuda_fixture.h"
#include "kernel/cuda/megakernel.h"
#include "kernel/quant.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
namespace kc = instinct::kernel::cuda;
using instinct::test::DeviceBuffer;

void geometry(int type, int units, int batch, int offset, int out = 7) {
    const int in = units * 32;
    const int bytes = static_cast<int>(instinct::kernel::quant_block_bytes(type));
    const bool affine = type == instinct::kernel::kTypeQ4_1;
    std::vector<std::uint8_t> weights(out * units * bytes + offset, 0);
    std::vector<std::int8_t> x(batch * in);
    std::vector<float> scales(batch * units), expected(batch * out, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (int u = 0; u < units; ++u) {
            scales[b * units + u] = (1 + (b + u) % 4) / 32.0f;
            for (int k = 0; k < 32; ++k) {
                const int group = k / 4;
                const int lane_major = (group & 3) * 8 + (group >> 2) * 4 + k % 4;
                x[b * in + u * 32 + lane_major] = (b * 13 + u * 7 + k * 3) % 31 - 15;
            }
        }
    }
    for (int row = 0; row < out; ++row) {
        for (int u = 0; u < units; ++u) {
            auto* block = weights.data() + offset + (row * units + u) * bytes;
            const std::uint16_t half_scale = 0x3000;  // 0.125
            const std::uint16_t half_min = 0x3400;    // 0.25
            std::memcpy(block, &half_scale, 2);
            if (affine) std::memcpy(block + 2, &half_min, 2);
            auto* qs = block + (affine ? 4 : 2);
            for (int k = 0; k < 16; ++k)
                qs[k] = ((row * 3 + u * 5 + k * 7) & 15) |
                        (((row * 11 + u * 3 + k * 5 + 1) & 15) << 4);
            for (int b = 0; b < batch; ++b) {
                int dot = 0, sum = 0;
                for (int k = 0; k < 32; ++k) {
                    const int group = k / 4;
                    const int lane_major = (group & 3) * 8 + (group >> 2) * 4 + k % 4;
                    const int act = x[b * in + u * 32 + lane_major];
                    const int nibble = (qs[k % 16] >> (k < 16 ? 0 : 4)) & 15;
                    dot += act * (nibble - (affine ? 0 : 8));
                    sum += act;
                }
                expected[b * out + row] +=
                    (dot * 0.125f + (affine ? sum * 0.25f : 0.0f)) * scales[b * units + u];
            }
        }
    }
    // Norm overwrites the same arena between Linear instructions. Check its
    // output too, so a lifetime error cannot hide behind a later weight reload.
    std::vector<float> expected_norm(expected.size());
    for (int b = 0; b < batch; ++b) {
        double sum = 0;
        for (int r = 0; r < out; ++r) {
            const double value = expected[b * out + r];
            sum += value * value;
        }
        const float inverse = static_cast<float>(1.0 / std::sqrt(sum / out + 1e-6));
        for (int r = 0; r < out; ++r)
            expected_norm[b * out + r] = expected[b * out + r] * inverse;
    }
    DeviceBuffer dw, dx, ds, dy, dn, program;
    CHECK(dw.allocate(weights.size()) && dw.upload(weights.data(), dw.size()));
    CHECK(dx.allocate(x.size()) && dx.upload(x.data(), dx.size()));
    CHECK(ds.allocate(scales.size() * sizeof(float)) && ds.upload(scales.data(), ds.size()));
    CHECK(dy.allocate(expected.size() * sizeof(float)) && dn.allocate(dy.size()));
    kc::MegaInstruction ops[5]{};
    for (int pc = 0; pc < 5; ++pc) {
        if (pc % 2 == 0) {
            ops[pc].op = kc::MegaOp::Linear;
            ops[pc].tasks = kc::mega_linear_dp4a_tasks(batch, out);
            ops[pc].linear = {static_cast<std::uint8_t*>(dw.data()) + offset,
                static_cast<float*>(dx.data()), static_cast<float*>(dy.data()),
                type, batch, in, out, {}, static_cast<float*>(ds.data())};
        } else {
            ops[pc].op = kc::MegaOp::Norm;
            ops[pc].tasks = batch;
            ops[pc].norm = {static_cast<float*>(dy.data()), nullptr, nullptr,
                static_cast<float*>(dn.data()), batch, out, out, out, 1e-6f,
                kc::MegaNorm::Rms, 0, 0, 0};
        }
    }
    CHECK(program.allocate(sizeof(ops)) && program.upload(ops, sizeof(ops)));
    std::vector<float> separate(expected.size()), reused(expected.size());
    std::vector<float> normalized(expected.size());
    for (auto arena : {kc::MegaArena::Separate, kc::MegaArena::Reuse}) {
        CHECK(kc::launch_megakernel(static_cast<const kc::MegaInstruction*>(program.data()),
                                   5, arena) == kc::Status::Ok);
        auto& actual = arena == kc::MegaArena::Separate ? separate : reused;
        CHECK(dy.download(actual.data(), dy.size()));
        CHECK(std::all_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v); }));
        instinct::test::expect_close(actual, expected, "Q4 independent CPU oracle", 2e-4, 2e-5);
        CHECK(dn.download(normalized.data(), dn.size()));
        CHECK(std::all_of(normalized.begin(), normalized.end(),
                          [](float v) { return std::isfinite(v); }));
        instinct::test::expect_close(normalized, expected_norm, "reused arena Norm CPU oracle", 2e-5, 2e-5);
    }
    CHECK(separate == reused);
    std::printf("PASS type=%d units=%d batch=%d out=%d offset=%d max_abs=%.8g\n",
        type, units, batch, out, offset, instinct::test::max_abs_diff(reused, expected));
}

void test() {
    for (int type : {instinct::kernel::kTypeQ4_0, instinct::kernel::kTypeQ4_1}) {
        // One ready chunk, the rejected tail geometry, and ring wraparound.
        // All four token-tile specializations and 16-byte alignment fallback.
        for (int units : {32, 33, 160, 256})
            for (int batch : {1, 2, 3, 5, 9})
                for (int offset : {0, 4}) geometry(type, units, batch, offset);
        // On H800 this also requires a CTA to reuse its ring for a second task.
        geometry(type, 32, 9, 0, 1373);
    }
}
}  // namespace

int main() { return instinct::test::run_cuda_test("Q4 megakernel geometry", test); }
