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

template <typename Unit>
__global__ void linear_block_kernel(const std::uint8_t* __restrict__ weight,
                                    const float* __restrict__ x, int out_dim, int in_dim,
                                    float* __restrict__ y) {
    const int o = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int units = in_dim / Unit::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(units) * Unit::kBytes;
    const std::uint8_t* row = weight + static_cast<std::size_t>(o) * row_bytes;
    const float* x_row = x + static_cast<std::size_t>(t) * in_dim;

    float sum = 0.0f;
    for (int b = threadIdx.x; b < units; b += blockDim.x) {
        const std::uint8_t* unit = row + static_cast<std::size_t>(b) * Unit::kBytes;
        sum += Unit::dot(unit, x_row + static_cast<std::size_t>(b) * Unit::kSize);
    }

    const float total = block_sum(sum);
    if (threadIdx.x == 0) {
        y[static_cast<std::size_t>(t) * out_dim + o] = total;
    }
}

// One warp per output element; lane l owns element group*32 + l of each unit.
template <typename Unit>
__global__ void linear_warp_kernel(const std::uint8_t* __restrict__ weight,
                                   const float* __restrict__ x, int out_dim, int in_dim,
                                   float* __restrict__ y) {
    static_assert(Unit::kSize % 32 == 0, "warp units must be multiples of 32");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int o = static_cast<int>(blockIdx.x) * warps + warp;
    if (o >= out_dim) return;
    const int t = static_cast<int>(blockIdx.y);
    const int units = in_dim / Unit::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(units) * Unit::kBytes;
    const std::uint8_t* row = weight + static_cast<std::size_t>(o) * row_bytes;
    const float* x_row = x + static_cast<std::size_t>(t) * in_dim;

    float sum = 0.0f;
    for (int b = 0; b < units; ++b) {
        const std::uint8_t* unit = row + static_cast<std::size_t>(b) * Unit::kBytes;
        sum += warp_dot<Unit>(unit, x_row + static_cast<std::size_t>(b) * Unit::kSize,
                              lane);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        y[static_cast<std::size_t>(t) * out_dim + o] = sum;
    }
}

template <typename Launch>
bool launch_chunked(int seq, const Launch& launch) {
    for (int begin = 0; begin < seq; begin += kMaxGridY) {
        const int count = std::min(kMaxGridY, seq - begin);
        launch(begin, count);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return launch_ok();
}

template <typename Unit>
bool launch_block(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                  float* y) {
    if (in_dim % Unit::kSize != 0) return false;
    const int units = in_dim / Unit::kSize;
    const unsigned threads = static_cast<unsigned>(warp_threads(units));
    return launch_chunked(seq, [&](int begin, int count) {
        const dim3 grid(static_cast<unsigned>(out_dim), static_cast<unsigned>(count));
        linear_block_kernel<Unit><<<grid, threads>>>(
            static_cast<const std::uint8_t*>(weight),
            x + static_cast<std::size_t>(begin) * in_dim, out_dim, in_dim,
            y + static_cast<std::size_t>(begin) * out_dim);
    });
}

template <typename Unit>
bool launch_warp(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                 float* y) {
    if (in_dim % Unit::kSize != 0) return false;
    return launch_chunked(seq, [&](int begin, int count) {
        const dim3 grid(
            static_cast<unsigned>((out_dim + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock),
            static_cast<unsigned>(count));
        linear_warp_kernel<Unit><<<grid, kWarpRowsPerBlock * 32>>>(
            static_cast<const std::uint8_t*>(weight),
            x + static_cast<std::size_t>(begin) * in_dim, out_dim, in_dim,
            y + static_cast<std::size_t>(begin) * out_dim);
    });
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
            return to_status(launch_block<Q4_0Block>(weight, x, seq, out_dim, in_dim, y));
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
