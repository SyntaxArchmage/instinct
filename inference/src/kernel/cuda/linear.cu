#include "linear.h"

#include "kernel/dequant.h"
#include "reduction.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
namespace {
constexpr int kMaxGridY = 65535;
constexpr int kWarpRowsPerBlock = 8;

__device__ __forceinline__ float load_f16(const std::uint8_t* pointer) {
    return __half2float(
        __ushort_as_half(static_cast<unsigned short>(pointer[0] | (pointer[1] << 8))));
}

struct Q4_0Block {
    static constexpr int kSize = static_cast<int>(kQ4_0BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_0BlockBytes);

    __device__ static float dot(const std::uint8_t* block, const float* x) {
        const float d = load_f16(block);
        const std::uint8_t* qs = block + 2;
        float low = 0.0f;
        float high = 0.0f;
        for (int j = 0; j < 16; ++j) {
            low += d * static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8) * x[j];
            high += d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * x[j + 16];
        }
        return low + high;
    }
};

// F32 has one element per dequant block, so the warp path groups 32 values
// into a CUDA-local tile instead of a quant block.
struct F32Tile {
    static constexpr int kSize = 32;
    static constexpr int kBytes = kSize * static_cast<int>(sizeof(float));

    __device__ static float warp_dot(const std::uint8_t* tile, const float* x,
                                     int lane) {
        return reinterpret_cast<const float*>(tile)[lane] * x[lane];
    }
};

struct Q4_1Block {
    static constexpr int kSize = static_cast<int>(kQ4_1BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_1BlockBytes);
    static_assert(kSize == 32, "warp_dot assumes one 32-element group");

    __device__ static float warp_dot(const std::uint8_t* block, const float* x,
                                     int lane) {
        // Block strides are multiples of 4 bytes, so d/m load as one half2.
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        const std::uint8_t byte = block[4 + (lane & 15)];
        const int q = (lane < 16) ? (byte & 0x0F) : (byte >> 4);
        return (dm.x * static_cast<float>(q) + dm.y) * x[lane];
    }
};

struct Q5_KBlock {
    static constexpr int kSize = static_cast<int>(kQ5_KBlockSize);
    static constexpr int kBytes = static_cast<int>(kQ5_KBlockBytes);
    static_assert(kSize == 8 * 32, "warp_dot assumes eight 32-element groups");

    __device__ static void scale_min(const std::uint8_t* scales, int index, int& scale,
                                     int& minimum) {
        const std::uint8_t* low = scales;
        const std::uint8_t* high = scales + 4;
        const std::uint8_t* top = scales + 8;
        if (index < 4) {
            scale = low[index] & 0x3F;
            minimum = high[index] & 0x3F;
        } else {
            const int i = index - 4;
            scale = (top[i] & 0x0F) | ((low[i] >> 6) << 4);
            minimum = (top[i] >> 4) | ((high[i] >> 6) << 4);
        }
    }

    __device__ static float warp_dot(const std::uint8_t* block, const float* x,
                                     int lane) {
        const float d = load_f16(block);
        const float minimum_scale = load_f16(block + 2);
        const std::uint8_t* scales = block + 4;
        const std::uint8_t* qh = block + 16;
        const std::uint8_t* ql = block + 48;
        const std::uint8_t ql0 = ql[lane];
        const std::uint8_t ql1 = ql[32 + lane];
        const std::uint8_t ql2 = ql[64 + lane];
        const std::uint8_t ql3 = ql[96 + lane];
        const std::uint8_t qh_byte = qh[lane];
        float partial = 0.0f;
#pragma unroll
        for (int group = 0; group < 8; ++group) {
            int scale = 0;
            int minimum = 0;
            scale_min(scales, group, scale, minimum);
            const std::uint8_t ql_chunks[4] = {ql0, ql1, ql2, ql3};
            const std::uint8_t low_byte = ql_chunks[group >> 1];
            const int low = (group & 1) ? (low_byte >> 4) : (low_byte & 0x0F);
            const int high = (qh_byte >> group) & 1;
            const int q = low | (high << 4);
            const float dl = d * static_cast<float>(scale);
            const float ml = minimum_scale * static_cast<float>(minimum);
            partial += (dl * static_cast<float>(q) - ml) * x[group * 32 + lane];
        }
        return partial;
    }
};

struct Q6_KBlock {
    static constexpr int kSize = static_cast<int>(kQ6_KBlockSize);
    static constexpr int kBytes = static_cast<int>(kQ6_KBlockBytes);
    static_assert(kSize == 8 * 32, "warp_dot assumes eight 32-element groups");

    __device__ static float warp_dot(const std::uint8_t* block, const float* x,
                                     int lane) {
        const std::uint8_t* ql = block;
        const std::uint8_t* qh = block + 128;
        const auto* scales = reinterpret_cast<const std::int8_t*>(block + 192);
        const float d = load_f16(block + 208);
        const std::uint8_t ql0 = ql[lane];
        const std::uint8_t ql1 = ql[32 + lane];
        const std::uint8_t ql2 = ql[64 + lane];
        const std::uint8_t ql3 = ql[96 + lane];
        const std::uint8_t qh0 = qh[lane];
        const std::uint8_t qh1 = qh[32 + lane];
        float partial = 0.0f;
#pragma unroll
        for (int group = 0; group < 8; ++group) {
            const int rem = group & 3;
            const int chunk = group >> 2;
            const std::uint8_t low_byte =
                chunk ? ((rem & 1) ? ql3 : ql2) : ((rem & 1) ? ql1 : ql0);
            const int ql_nibble = (rem >> 1) ? (low_byte >> 4) : (low_byte & 0x0F);
            const std::uint8_t qh_byte = chunk ? qh1 : qh0;
            const int qh_bits = (qh_byte >> (2 * rem)) & 3;
            const int q = (ql_nibble | (qh_bits << 4)) - 32;
            const float scale =
                static_cast<float>(scales[group * 2 + (lane >> 4)]);
            partial += d * scale * static_cast<float>(q) * x[group * 32 + lane];
        }
        return partial;
    }
};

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
        sum += Unit::warp_dot(unit, x_row + static_cast<std::size_t>(b) * Unit::kSize,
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
    return cudaDeviceSynchronize() == cudaSuccess;
}

template <typename Unit>
bool launch_block(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                  float* y) {
    if (in_dim % Unit::kSize != 0) return false;
    const int units = in_dim / Unit::kSize;
    const int warps = (units + 31) / 32;
    const unsigned threads =
        warps >= kMaxWarps ? kMaxBlockThreads
                           : static_cast<unsigned>(std::max(32, warps * 32));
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

Status to_status(bool ok) { return ok ? Status::Ok : Status::Error; }
}  // namespace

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
