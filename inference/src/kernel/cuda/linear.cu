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

template <typename Block>
__global__ void linear_kernel(const std::uint8_t* __restrict__ weight,
                              const float* __restrict__ x, int out_dim, int in_dim,
                              float* __restrict__ y) {
    const int o = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int quant_blocks = in_dim / Block::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(quant_blocks) * Block::kBytes;
    const std::uint8_t* row = weight + static_cast<std::size_t>(o) * row_bytes;
    const float* x_row = x + static_cast<std::size_t>(t) * in_dim;

    float sum = 0.0f;
    for (int b = threadIdx.x; b < quant_blocks; b += blockDim.x) {
        const std::uint8_t* quant_block =
            row + static_cast<std::size_t>(b) * Block::kBytes;
        sum += Block::dot(quant_block, x_row + static_cast<std::size_t>(b) * Block::kSize);
    }

    const float total = block_sum(sum);
    if (threadIdx.x == 0) {
        y[static_cast<std::size_t>(t) * out_dim + o] = total;
    }
}

// One warp per output element; lane l owns elements g*32 + l of each Q6_K
// block, so weight bytes and x loads are coalesced within the warp.
constexpr int kQ6WarpsPerBlock = 8;

__global__ void linear_q6_k_kernel(const std::uint8_t* __restrict__ weight,
                                   const float* __restrict__ x, int out_dim, int in_dim,
                                   float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int o = static_cast<int>(blockIdx.x) * kQ6WarpsPerBlock + warp;
    if (o >= out_dim) return;
    const int t = static_cast<int>(blockIdx.y);
    const int quant_blocks = in_dim / static_cast<int>(kQ6_KBlockSize);
    const std::size_t row_bytes = static_cast<std::size_t>(quant_blocks) * kQ6_KBlockBytes;
    const std::uint8_t* row = weight + static_cast<std::size_t>(o) * row_bytes;
    const float* x_row = x + static_cast<std::size_t>(t) * in_dim;

    float sum = 0.0f;
    for (int b = 0; b < quant_blocks; ++b) {
        const std::uint8_t* quant_block =
            row + static_cast<std::size_t>(b) * kQ6_KBlockBytes;
        const std::uint8_t* ql = quant_block;
        const std::uint8_t* qh = quant_block + 128;
        const auto* scales = reinterpret_cast<const std::int8_t*>(quant_block + 192);
        const float d = load_f16(quant_block + 208);
        const std::uint8_t ql0 = ql[lane];
        const std::uint8_t ql1 = ql[32 + lane];
        const std::uint8_t ql2 = ql[64 + lane];
        const std::uint8_t ql3 = ql[96 + lane];
        const std::uint8_t qh0 = qh[lane];
        const std::uint8_t qh1 = qh[32 + lane];
        const float* xb = x_row + static_cast<std::size_t>(b) * kQ6_KBlockSize;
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
            partial += d * scale * static_cast<float>(q) * xb[group * 32 + lane];
        }
        sum += warp_sum(partial);
    }
    if (lane == 0) {
        y[static_cast<std::size_t>(t) * out_dim + o] = sum;
    }
}

template <typename Block>
bool launch_linear(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                   float* y) {
    if (in_dim % Block::kSize != 0) return false;
    const int quant_blocks = in_dim / Block::kSize;
    const int warps = (quant_blocks + 31) / 32;
    const unsigned threads =
        warps >= kMaxWarps ? kMaxBlockThreads
                           : static_cast<unsigned>(std::max(32, warps * 32));
    for (int begin = 0; begin < seq; begin += kMaxGridY) {
        const int count = std::min(kMaxGridY, seq - begin);
        const dim3 grid(static_cast<unsigned>(out_dim), static_cast<unsigned>(count));
        linear_kernel<Block><<<grid, threads>>>(
            static_cast<const std::uint8_t*>(weight),
            x + static_cast<std::size_t>(begin) * in_dim, out_dim, in_dim,
            y + static_cast<std::size_t>(begin) * out_dim);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool launch_q6_k(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                 float* y) {
    if (in_dim % static_cast<int>(kQ6_KBlockSize) != 0) return false;
    constexpr int kWarps = kQ6WarpsPerBlock;
    for (int begin = 0; begin < seq; begin += kMaxGridY) {
        const int count = std::min(kMaxGridY, seq - begin);
        const dim3 grid(static_cast<unsigned>((out_dim + kWarps - 1) / kWarps),
                        static_cast<unsigned>(count));
        linear_q6_k_kernel<<<grid, kWarps * 32>>>(
            static_cast<const std::uint8_t*>(weight),
            x + static_cast<std::size_t>(begin) * in_dim, out_dim, in_dim,
            y + static_cast<std::size_t>(begin) * out_dim);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}
}  // namespace

Status linear(const void* weight, std::int32_t w_type, const float* x, int seq,
              int out_dim, int in_dim, float* y) {
    if (weight == nullptr || x == nullptr || y == nullptr || seq <= 0 || out_dim <= 0 ||
        in_dim <= 0) {
        return Status::Error;
    }
    switch (w_type) {
        case kTypeQ4_0:
            return launch_linear<Q4_0Block>(weight, x, seq, out_dim, in_dim, y)
                       ? Status::Ok
                       : Status::Error;
        case kTypeQ6_K:
            return launch_q6_k(weight, x, seq, out_dim, in_dim, y) ? Status::Ok
                                                                   : Status::Error;
        default:
            return Status::Unsupported;
    }
}
}  // namespace instinct::kernel::cuda
