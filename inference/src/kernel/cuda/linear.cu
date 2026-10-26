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

__global__ void linear_q4_0_kernel(const std::uint8_t* __restrict__ weight,
                                   const float* __restrict__ x, int out_dim, int in_dim,
                                   float* __restrict__ y) {
    const int o = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int quant_blocks = in_dim / static_cast<int>(kQ4_0BlockSize);
    const std::size_t row_bytes = static_cast<std::size_t>(quant_blocks) * kQ4_0BlockBytes;
    const std::uint8_t* row = weight + static_cast<std::size_t>(o) * row_bytes;
    const float* x_row = x + static_cast<std::size_t>(t) * in_dim;

    float sum = 0.0f;
    for (int b = threadIdx.x; b < quant_blocks; b += blockDim.x) {
        const std::uint8_t* quant_block =
            row + static_cast<std::size_t>(b) * kQ4_0BlockBytes;
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(
            quant_block[0] | (quant_block[1] << 8))));
        const std::uint8_t* qs = quant_block + 2;
        const float* xb = x_row + static_cast<std::size_t>(b) * kQ4_0BlockSize;
        float low = 0.0f;
        float high = 0.0f;
        for (int j = 0; j < 16; ++j) {
            low += d * static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8) * xb[j];
            high += d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) *
                    xb[j + 16];
        }
        sum += low + high;
    }

    const float total = block_sum(sum);
    if (threadIdx.x == 0) {
        y[static_cast<std::size_t>(t) * out_dim + o] = total;
    }
}
}  // namespace

bool linear(const void* weight, std::int32_t w_type, const float* x, int seq,
            int out_dim, int in_dim, float* y) {
    if (weight == nullptr || x == nullptr || y == nullptr || seq <= 0 || out_dim <= 0 ||
        in_dim <= 0 || in_dim % static_cast<int>(kQ4_0BlockSize) != 0 ||
        w_type != kTypeQ4_0) {
        return false;
    }

    const int quant_blocks = in_dim / static_cast<int>(kQ4_0BlockSize);
    const int warps = (quant_blocks + 31) / 32;
    const unsigned threads =
        warps >= kMaxWarps ? kMaxBlockThreads
                           : static_cast<unsigned>(std::max(32, warps * 32));
    for (int begin = 0; begin < seq; begin += kMaxGridY) {
        const int count = std::min(kMaxGridY, seq - begin);
        const dim3 grid(static_cast<unsigned>(out_dim), static_cast<unsigned>(count));
        linear_q4_0_kernel<<<grid, threads>>>(
            static_cast<const std::uint8_t*>(weight),
            x + static_cast<std::size_t>(begin) * in_dim, out_dim, in_dim,
            y + static_cast<std::size_t>(begin) * out_dim);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return cudaDeviceSynchronize() == cudaSuccess;
}
}  // namespace instinct::kernel::cuda
