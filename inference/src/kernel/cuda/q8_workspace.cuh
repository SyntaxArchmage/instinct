#pragma once

#include "kernel/quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
constexpr int kQ8BlockValues = static_cast<int>(kQ8_0BlockSize);

// A 32-value int8 block is stored lane-major: the block's eight 4-value words
// are written in the order the dp4a tiles of linear.cu read them, so lane L of
// a four-lane unit fetches its two words as one aligned int2 at byte 8L instead
// of two 4-byte words 16 bytes apart inside the same 32-byte sector. `group` is
// the canonical group index, i.e. elements 4g..4g+3 of the block.
constexpr int kQ8LaneBytes = 8;
static_assert(kQ8BlockValues == 4 * kQ8LaneBytes,
              "the lane-major layout assumes eight 4-value words per block");
__device__ __forceinline__ int q8_group_offset(int group) {
    return (group & 3) * kQ8LaneBytes + (group >> 2) * 4;
}
__device__ __forceinline__ int q8_lane_offset(int lane) {
    return lane * kQ8LaneBytes;
}

// The Q4_0 activation-quantization rule shared by the standalone quantizer and
// the fused rms_norm kernel: one float scale per 32-element block.
__device__ __forceinline__ float q8_scale(float max_abs) {
    return max_abs / 127.0f;
}

__device__ __forceinline__ float q8_inv_scale(float scale) {
    return scale > 0.0f ? 1.0f / scale : 0.0f;
}

__device__ __forceinline__ std::int8_t q8_value(float value, float inv_scale) {
#if defined(__CUDACC__)
    return static_cast<std::int8_t>(__float2int_rn(value * inv_scale));
#else
    // Host code (the workspace's test reference) applies the same
    // round-half-to-even rule; device code always takes the intrinsic.
    return static_cast<std::int8_t>(std::nearbyint(value * inv_scale));
#endif
}

// The dequantized f16 form of one block value: the same scale * int8
// expression and __float2half conversion q8_to_f16_kernel applies, so a
// producer-filled f16 tile is bitwise with the f32 -> f16 staging pass.
// Device-only: the host test TUs include this header for the workspace.
#if defined(__CUDACC__)
__device__ __forceinline__ __half q8_dequant_half(std::int8_t quantized,
                                                 float scale) {
    return __float2half(scale * static_cast<float>(quantized));
}

// Zero-seeded 32-value block max over one full warp; every lane of the warp
// must call it. Starting from zero like the standalone quantizer means an
// all-NaN block collapses to scale 0 instead of a NaN scale.
__device__ __forceinline__ float q8_block_max(float value) {
    float max_abs = fmaxf(0.0f, fabsf(value));
#pragma unroll
    for (int offset = kQ8BlockValues / 2; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, offset));
    }
    return max_abs;
}

// Quantizes one 32-value block held one value per lane across a full warp and
// stores it in the lane-major layout with one scale per block. `block_base` is
// the canonical element index of the block (a multiple of kQ8BlockValues) and
// must be uniform across the warp.
__device__ __forceinline__ void q8_store_block(float value,
                                               std::int8_t* __restrict__ q8,
                                               float* __restrict__ scales,
                                               std::size_t block_base) {
    const int lane = threadIdx.x & 31;
    const float qscale = q8_scale(q8_block_max(value));
    const std::int8_t quantized = q8_value(value, q8_inv_scale(qscale));
    q8[block_base + q8_group_offset(lane >> 2) + (lane & 3)] = quantized;
    if (lane == 0) scales[block_base / kQ8BlockValues] = qscale;
}
#endif

// Thread-local int8 activation workspace, grown on demand. The engine runs one
// stream and one forward at a time (the DeferSync contract), so a per-host-
// thread buffer matches the existing ownership model. Values, scales and the
// min-term plane share one allocation, and growth doubles the capacity so a
// model's sequence of per-layer shapes reallocates O(log max) times instead of
// once per maximum.
struct Q8Workspace {
    void* buffer = nullptr;
    int8_t* values = nullptr;
    float* scales = nullptr;
    // One entry per 32-value block, indexed by the block's position in the
    // fill: the block's activation sum (for the Q5_K min term) next to a copy of
    // its q8 scale, so a prefill tile fetches both with one load instead of
    // recomputing the sum in every output row's warp. The pass that fills it is
    // in linear.cu; a quarter byte per activation value on top of the values.
    float2* min_terms = nullptr;
    std::size_t elements = 0;
    // Any fill (the standalone quantizer or the fused rms_norm kernel)
    // overwrites values/scales; only advance_q8_generation() invalidates
    // outstanding Q4Activation handles, so they are only valid for the same
    // activation.
    std::uint64_t generation = 0;
};
inline thread_local Q8Workspace q8_workspace;

inline bool ensure_q8_workspace(std::size_t elements) {
    if (elements <= q8_workspace.elements) return true;
    const std::size_t capacity =
        (std::max(elements, q8_workspace.elements * 2) + kQ8BlockValues - 1) /
        kQ8BlockValues * kQ8BlockValues;
    const std::size_t scale_offset = (capacity + 3) & ~std::size_t{3};
    // The min-term plane holds float2 and is read as one 8-byte load per block.
    const std::size_t term_offset =
        (scale_offset + capacity / kQ8BlockValues * sizeof(float) + 7) &
        ~std::size_t{7};
    const std::size_t bytes =
        term_offset + capacity / kQ8BlockValues * sizeof(float2);
    if (q8_workspace.buffer != nullptr) (void)cudaFree(q8_workspace.buffer);
    q8_workspace = {};
    void* buffer = nullptr;
    if (cudaMalloc(&buffer, bytes) != cudaSuccess) return false;
    std::uint8_t* base = static_cast<std::uint8_t*>(buffer);
    q8_workspace.buffer = buffer;
    q8_workspace.values = static_cast<int8_t*>(buffer);
    q8_workspace.scales = reinterpret_cast<float*>(base + scale_offset);
    q8_workspace.min_terms = reinterpret_cast<float2*>(base + term_offset);
    q8_workspace.elements = capacity;
    return true;
}

// Advances the handle generation and returns it; skips zero so a default handle
// is never valid.
inline std::uint64_t advance_q8_generation() {
    ++q8_workspace.generation;
    if (q8_workspace.generation == 0) ++q8_workspace.generation;
    return q8_workspace.generation;
}

// Secondary activation workspace for the fused gate/up epilogue, which writes
// the down projection's q8 fill while the primary workspace still feeds the
// gate/up tile itself. Values and scales only; growth doubles like the primary
// workspace and carries its own generation so a secondary handle can never be
// validated against a primary fill.
struct Q8SecondaryWorkspace {
    void* buffer = nullptr;
    int8_t* values = nullptr;
    float* scales = nullptr;
    std::size_t elements = 0;
    std::uint64_t generation = 0;
};
inline thread_local Q8SecondaryWorkspace q8_secondary_workspace;

inline bool ensure_q8_secondary_workspace(std::size_t elements) {
    if (elements <= q8_secondary_workspace.elements) return true;
    const std::size_t capacity =
        (std::max(elements, q8_secondary_workspace.elements * 2) +
         kQ8BlockValues - 1) /
        kQ8BlockValues * kQ8BlockValues;
    const std::size_t scale_offset = (capacity + 3) & ~std::size_t{3};
    const std::size_t bytes =
        scale_offset + capacity / kQ8BlockValues * sizeof(float);
    if (q8_secondary_workspace.buffer != nullptr) {
        (void)cudaFree(q8_secondary_workspace.buffer);
    }
    q8_secondary_workspace = {};
    void* buffer = nullptr;
    if (cudaMalloc(&buffer, bytes) != cudaSuccess) return false;
    q8_secondary_workspace.buffer = buffer;
    q8_secondary_workspace.values = static_cast<int8_t*>(buffer);
    q8_secondary_workspace.scales =
        reinterpret_cast<float*>(static_cast<std::uint8_t*>(buffer) + scale_offset);
    q8_secondary_workspace.elements = capacity;
    return true;
}

inline std::uint64_t advance_q8_secondary_generation() {
    ++q8_secondary_workspace.generation;
    if (q8_secondary_workspace.generation == 0) {
        ++q8_secondary_workspace.generation;
    }
    return q8_secondary_workspace.generation;
}
}  // namespace instinct::kernel::cuda
