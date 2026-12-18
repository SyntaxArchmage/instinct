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

// Remaining single-value warp_sum offsets after a P-value reduce-scatter has
// narrowed the live slots to values[0]: every lane adds the partner at each
// low offset in descending order.
template <int Values, int Offset>
__device__ __forceinline__ void warp_reduce_scatter_value_tail(
    float (&values)[Values]) {
    static_assert(Offset >= 1 && Offset <= 16);
    values[0] += __shfl_xor_sync(0xFFFFFFFFu, values[0], Offset);
    if constexpr (Offset > 1) {
        warp_reduce_scatter_value_tail<Values, Offset / 2>(values);
    }
}

// One value-splitting stage of a P-value reduce-scatter. The live slots are
// values[0..2*Half); lane bit log2(Offset) selects the half whose value-index
// bit matches it, exchanges the other half with the lane at xor Offset, and
// keeps the result in values[0..Half). Offsets run 16, 8, ... while Half
// shrinks P/2, P/4, ..., 1; once one value survives, the remaining low offsets
// fold into it so every value keeps warp_sum's 16,8,4,2,1 addition order.
template <int Values, int Half, int Offset>
__device__ __forceinline__ void warp_reduce_scatter_split(
    float (&values)[Values], unsigned lane) {
    static_assert(Half >= 1 && Half * 2 <= Values && Offset >= 1);
    const bool upper = (lane & Offset) != 0;
#pragma unroll
    for (int i = 0; i < Half; ++i) {
        const float low = values[i];
        const float high = values[i + Half];
        const float send = upper ? low : high;
        const float keep = upper ? high : low;
        values[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, Offset);
    }
    if constexpr (Half > 1) {
        warp_reduce_scatter_split<Values, Half / 2, Offset / 2>(values, lane);
    } else if constexpr (Offset > 1) {
        warp_reduce_scatter_value_tail<Values, Offset / 2>(values);
    }
}

// Reduce-scatter a power-of-two Values-slot tile for every lane of the warp:
// each lane starts with all Values partial values (slots past the live values
// are zero), and the steps apply the XOR offsets 16, 8, 4, 2, 1 in warp_sum's
// exact tree order. Afterwards lane L with (L & (32 / Values - 1)) == 0 holds
// value L / (32 / Values)'s total, bitwise with warp_sum, and lanes past the
// live value count store nothing. Indices are compile-time; only the lane-bit
// selects are dynamic.
template <int Values>
__device__ __forceinline__ void warp_reduce_scatter_values(
    float (&values)[Values], unsigned lane) {
    static_assert(Values >= 2 && Values <= 32 &&
                      (Values & (Values - 1)) == 0,
                  "reduce-scatter needs a power-of-two value count");
    warp_reduce_scatter_split<Values, Values / 2, 16>(values, lane);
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
