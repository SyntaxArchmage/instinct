#include "linear.h"

#include "kernel/quant.h"
#include "launch.cuh"
#include "quant_units.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
namespace {
constexpr int kMaxGridY = 65535;
constexpr int kWarpRowsPerBlock = 8;
// Smoke-tuned on H800: after moving tails to Tokens=1 launches, 8 tokens gives
// no further gain over 4 while adding register pressure.
constexpr int kTokensPerWarp = 4;
constexpr int kMaxSeqChunk = kMaxGridY * kTokensPerWarp;

// One warp per output element, tiled over exactly Tokens consecutive tokens so
// the weight unit is loaded once for the whole tile. Full tiles have no
// per-token guard; partial tails are launched as Tokens=1 tiles.
template <typename Unit, int Tokens>
__global__ void linear_warp_kernel(const std::uint8_t* __restrict__ weight,
                                   const float* __restrict__ x, int out_dim, int in_dim,
                                   float* __restrict__ y) {
    static_assert(Unit::kSize % 32 == 0, "warp units must be multiples of 32");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int o = static_cast<int>(blockIdx.x) * warps + warp;
    if (o >= out_dim) return;
    const int first = static_cast<int>(blockIdx.y) * Tokens;
    const int units = in_dim / Unit::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(units) * Unit::kBytes;
    const std::uint8_t* row = weight + static_cast<std::size_t>(o) * row_bytes;

    float sums[Tokens] = {};
    for (int b = 0; b < units; ++b) {
        const std::uint8_t* unit = row + static_cast<std::size_t>(b) * Unit::kBytes;
        if constexpr (Unit::kSize == 32) {
            const float weight_value = Unit::warp_value(unit, lane, 0);
            const std::size_t offset = static_cast<std::size_t>(b) * Unit::kSize + lane;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                sums[t] +=
                    weight_value *
                    x[static_cast<std::size_t>(first + t) * in_dim + offset];
            }
        } else {
            float partial[Tokens] = {};
#pragma unroll
            for (int group = 0; group < Unit::kSize / 32; ++group) {
                const float weight_value = Unit::warp_value(unit, lane, group);
                const std::size_t offset =
                    static_cast<std::size_t>(b) * Unit::kSize + group * 32 + lane;
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    partial[t] +=
                        weight_value *
                        x[static_cast<std::size_t>(first + t) * in_dim + offset];
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) sums[t] += partial[t];
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float total = warp_sum(sums[t]);
        if (lane == 0) {
            y[static_cast<std::size_t>(first + t) * out_dim + o] = total;
        }
    }
}

template <typename Unit, int Tokens>
void launch_tile(const void* weight, const float* x, int tokens, int out_dim,
                 int in_dim, float* y) {
    const dim3 grid(
        static_cast<unsigned>((out_dim + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock),
        static_cast<unsigned>(tokens / Tokens));
    linear_warp_kernel<Unit, Tokens><<<grid, kWarpRowsPerBlock * 32>>>(
        static_cast<const std::uint8_t*>(weight), x, out_dim, in_dim, y);
}

template <typename Unit>
bool launch_warp(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                 float* y) {
    if (in_dim % Unit::kSize != 0) return false;
    for (int begin = 0; begin < seq; begin += kMaxSeqChunk) {
        const int count = std::min(kMaxSeqChunk, seq - begin);
        const int full = count - count % kTokensPerWarp;
        const int tail = count - full;
        const float* chunk_x = x + static_cast<std::size_t>(begin) * in_dim;
        float* chunk_y = y + static_cast<std::size_t>(begin) * out_dim;
        if (full > 0) {
            launch_tile<Unit, kTokensPerWarp>(weight, chunk_x, full, out_dim, in_dim,
                                              chunk_y);
        }
        if (tail > 0) {
            launch_tile<Unit, 1>(weight, chunk_x + static_cast<std::size_t>(full) * in_dim,
                                 tail, out_dim, in_dim,
                                 chunk_y + static_cast<std::size_t>(full) * out_dim);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return launch_ok();
}
}  // namespace

bool linear_supports(std::int32_t w_type) {
    switch (w_type) {
        case kTypeF32:
        case kTypeQ4_0:
        case kTypeQ4_1:
        case kTypeQ5_K:
        case kTypeQ6_K:
            return true;
        default:
            return false;
    }
}

Status linear(const void* weight, std::int32_t w_type, const float* x, int seq,
              int out_dim, int in_dim, float* y) {
    if (weight == nullptr || x == nullptr || y == nullptr || seq <= 0 || out_dim <= 0 ||
        in_dim <= 0) {
        return Status::Error;
    }
    switch (w_type) {
        case kTypeF32:
            return to_status(launch_warp<F32Tile>(weight, x, seq, out_dim, in_dim, y));
        case kTypeQ4_0:
            return to_status(launch_warp<Q4_0Block>(weight, x, seq, out_dim, in_dim, y));
        case kTypeQ4_1:
            return to_status(launch_warp<Q4_1Block>(weight, x, seq, out_dim, in_dim, y));
        case kTypeQ5_K:
            return to_status(launch_warp<Q5_KBlock>(weight, x, seq, out_dim, in_dim, y));
        case kTypeQ6_K:
            return to_status(launch_warp<Q6_KBlock>(weight, x, seq, out_dim, in_dim, y));
        default:
            return Status::Unsupported;
    }
}
}  // namespace instinct::kernel::cuda
