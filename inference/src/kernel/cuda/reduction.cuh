#pragma once

#include <cuda_runtime.h>

namespace instinct::kernel::cuda {
constexpr int kMaxBlockThreads = 256;
constexpr int kMaxWarps = kMaxBlockThreads / 32;

// Round a positive thread count up to a full warp, clamped to Cap.
template <int Cap = kMaxBlockThreads>
constexpr int warp_threads(int count) {
    const int rounded = (count + 31) / 32 * 32;
    return rounded < 32 ? 32 : (rounded > Cap ? Cap : rounded);
}

// Blocks needed for `size` independent elements at one element per thread.
constexpr int block_count(int size) {
    return (size + kMaxBlockThreads - 1) / kMaxBlockThreads;
}

// Blocks needed for `warps` independent warps at one warp per 32 threads.
constexpr int warp_block_count(int warps) {
    return (warps + kMaxWarps - 1) / kMaxWarps;
}

// Sum across Width consecutive lanes; every lane of the warp must call it.
// The default spans the whole warp; smaller widths reduce lane groups.
template <int Width = 32>
__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xFFFFFFFFu, value, offset);
    }
    return value;
}

// One halving step of a 32-value reduce-scatter; every lane of the warp must
// call it with Half = 16, 8, 4, 2, 1 in turn. Lane L keeps the half of `values`
// whose index bit (log2 Half) equals its own lane bit, adds the partner's copy
// of that half, and gives the other half away. Each value keeps the pairwise
// tree of warp_sum, so the lane that ends with values[0] holds the same bits as
// warp_sum would return for lane `lane` value. Indices are compile-time; only
// the select depends on the lane.
template <int Half>
__device__ __forceinline__ void warp_reduce_scatter_step(float (&values)[32],
                                                        unsigned lane) {
    const bool upper = (lane & Half) != 0;
#pragma unroll
    for (int i = 0; i < Half; ++i) {
        const float low = values[i];
        const float high = values[i + Half];
        const float send = upper ? low : high;
        const float keep = upper ? high : low;
        values[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, Half);
    }
}

// Max across a warp; every lane of the warp must call it.
__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xFFFFFFFFu, value, offset));
    }
    return value;
}

// Block-wide sum. Every thread in the block must call it with the same
// blockDim; the result is broadcast to all threads. Uses two barriers. The
// staging array covers the 1024-thread CUDA maximum, so any launch fits.
__device__ __forceinline__ float block_sum(float value) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    value = warp_sum(value);
    __shared__ float warp_sums[32];
    if (lane == 0) warp_sums[warp] = value;
    __syncthreads();
    if (warp == 0) {
        const unsigned warps = (blockDim.x + 31u) / 32u;
        value = warp_sum(lane < warps ? warp_sums[lane] : 0.0f);
        if (lane == 0) warp_sums[0] = value;
    }
    __syncthreads();
    return warp_sums[0];
}

// Sum of squares over a strided row. Every thread in the block must call it.
__device__ __forceinline__ float block_sum_sq(const float* row, int size) {
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum_sq += row[i] * row[i];
    }
    return block_sum(sum_sq);
}
}  // namespace instinct::kernel::cuda
