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
    static constexpr int kSize = 32;
    static constexpr int kBytes = 18;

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

struct Q6_KBlock {
    static constexpr int kSize = 256;
    static constexpr int kBytes = 210;

    __device__ static float dot(const std::uint8_t* block, const float* x) {
        const std::uint8_t* ql = block;
        const std::uint8_t* qh = block + 128;
        const auto* scales = reinterpret_cast<const std::int8_t*>(block + 192);
        const float d = load_f16(block + 208);
        float sum = 0.0f;
        for (int group = 0; group < 8; ++group) {
            const int rem = group % 4;
            const std::uint8_t* low = ql + (group / 4) * 64 + (rem % 2) * 32;
            const std::uint8_t* high = qh + (group / 4) * 32;
            for (int l = 0; l < 32; ++l) {
                const int ql_byte = (rem / 2) ? (low[l] >> 4) : (low[l] & 0x0F);
                const int qh_bits = (high[l] >> (2 * rem)) & 3;
                const int q = (ql_byte | (qh_bits << 4)) - 32;
                sum += d * static_cast<float>(scales[group * 2 + l / 16]) *
                       static_cast<float>(q) * x[group * 32 + l];
            }
        }
        return sum;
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
}  // namespace

bool linear(const void* weight, std::int32_t w_type, const float* x, int seq,
            int out_dim, int in_dim, float* y) {
    if (weight == nullptr || x == nullptr || y == nullptr || seq <= 0 || out_dim <= 0 ||
        in_dim <= 0) {
        return false;
    }
    switch (w_type) {
        case kTypeQ4_0: return launch_linear<Q4_0Block>(weight, x, seq, out_dim, in_dim, y);
        case kTypeQ6_K: return launch_linear<Q6_KBlock>(weight, x, seq, out_dim, in_dim, y);
        default: return false;
    }
}
}  // namespace instinct::kernel::cuda
