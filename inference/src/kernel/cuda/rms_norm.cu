#include "rms_norm.h"

#include "activation.cuh"
#include "launch.cuh"
#include "q8_workspace.cuh"
#include "reduction.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
// One block per row; wide rows get a wider block so a single-SM reduction is
// not latency-bound (hidden 5120 is ~3x faster than the 256-thread cap).
constexpr int kRmsMaxThreads = 1024;
// Decode is one row, so the fused producer below would use one SM of 114. The
// rows==1 path launches one 256-thread block per 1024-value segment (capped
// here), so on the deployed five-segment row every block also writes exactly
// one segment with all its warps.
constexpr int kRmsSplitBlocks = 5;
constexpr int kRmsSplitThreads = 256;
constexpr int kRmsHalfThreads = kRmsMaxThreads / 2;
static_assert(kRmsSplitThreads * 4 == kRmsMaxThreads,
              "the split producer gives each thread four virtual threads");
static_assert(kRmsHalfThreads * 2 == kRmsMaxThreads,
              "the two-block producer gives each thread two virtual threads");

template <bool WithGate>
__global__ void rms_norm_kernel(const float* x, const float* __restrict__ weight,
                                const float* gate, int size, int in_stride,
                                int out_stride, float eps, float* out) {
    chain_wait();
    const int row = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * in_stride;
    float* row_out = out + static_cast<std::size_t>(row) * out_stride;
    const int lane = static_cast<int>(threadIdx.x);

    if (size <= static_cast<int>(blockDim.x)) {
        const float value = lane < size ? row_x[lane] : 0.0f;
        float gate_value = 1.0f;
        if constexpr (WithGate) {
            if (lane < size) gate_value = silu_value(gate[row * out_stride + lane]);
        }
        const float scale =
            rsqrtf(block_sum(value * value) / static_cast<float>(size) + eps);
        if (lane < size) {
            row_out[lane] = value * scale * weight[lane] * gate_value;
        }
    } else {
        const float scale =
            rsqrtf(block_sum_sq(row_x, size) / static_cast<float>(size) + eps);
        for (int i = lane; i < size; i += blockDim.x) {
            float normalized = row_x[i] * scale * weight[i];
            if constexpr (WithGate) {
                normalized *= silu_value(gate[row * out_stride + i]);
            }
            row_out[i] = normalized;
        }
    }
    chain_trigger();
}

// Gate-norm epilogue producer: the decode width also fills the q8 workspace for
// the row it writes, and the prefill width fills a caller-owned f16 tile. The
// host gate admits only widths that are a whole number of 32-value blocks and
// no wider than kRmsMaxThreads, so every lane is active and a warp's 32 values
// are exactly one quantizer block. The f32 row uses the same expression as
// rms_norm_kernel's lane path, and each fill quantizes that register value: the
// q8 fill is bitwise with quantize_q8_rows over the written row (the warp's
// zero-seeded fmax tree finds the same block max as the eight-lane tree, fmax
// is exact and drops NaN, so an all-NaN block still collapses to scale 0, each
// lane stores its int8 byte at the lane-major offset the dp4a tiles read
// (q8_workspace.cuh), lane 0 writes the block scale, and the warp's integer
// reduction is the exact block sum the min-term plane carries), and the tile
// store is bitwise with the f32 -> f16 staging pass over the same rows.
template <int StaticSize = 0, int FillMode = 0>
__global__ void rms_norm_silu_mul_q8_kernel(
    const float* x, const float* __restrict__ weight, const float* gate,
    int size_arg, float eps, float* out, int8_t* __restrict__ q8,
    float* __restrict__ scales, float2* __restrict__ terms,
    __half* __restrict__ tile) {
    chain_wait();
    const int size = StaticSize != 0 ? StaticSize : size_arg;
    const int row = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * size;
    float* row_out =
        (FillMode == 1 || out != nullptr)
            ? out + static_cast<std::size_t>(row) * size
            : nullptr;
    const int lane = static_cast<int>(threadIdx.x);
    const float value = row_x[lane];
    const float gate_value = silu_value(gate[row * size + lane]);
    // One-barrier block reduction: each warp publishes its partial sum, then
    // every warp replays block_sum's final butterfly over those partials (the
    // result is identical in every lane, so no second barrier or broadcast is
    // needed). The read-only weight load is hoisted ahead of the barrier so its
    // latency overlaps the reduction.
    const int warp = lane >> 5;
    const int thread_lane = lane & 31;
    __shared__ float warp_partials[kRmsMaxThreads / 32];
    const float partial = warp_sum(value * value);
    if (thread_lane == 0) warp_partials[warp] = partial;
    const float weight_value = weight[lane];
    __syncthreads();
    const int warps = StaticSize != 0 ? StaticSize / 32
                                       : static_cast<int>(blockDim.x) >> 5;
    const float total =
        warp_sum(thread_lane < warps ? warp_partials[thread_lane] : 0.0f);
    const float scale =
        rsqrtf(total / static_cast<float>(size) + eps);
    const float result = value * scale * weight_value * gate_value;
    if (FillMode == 1 || row_out != nullptr) row_out[lane] = result;
    // The row's blocks are its warps in canonical value order, and byte
    // q8_group_offset(g) + j of a block holds canonical value 4g + j.
    const int block_lane = lane % kQ8BlockValues;
    const float qscale = q8_scale(q8_block_max(result));
    const float inv = q8_inv_scale(qscale);
    const int8_t quantized = q8_value(result, inv);
    if (FillMode == 1 || q8 != nullptr) {
        const std::size_t q8_base = static_cast<std::size_t>(row) * size +
                                    static_cast<std::size_t>(lane - block_lane);
        q8[q8_base + q8_group_offset(block_lane >> 2) + (block_lane & 3)] = quantized;
        int sum = quantized;
#pragma unroll
        for (int offset = kQ8BlockValues / 2; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (block_lane == 0) {
            const int block_index = row * (size / kQ8BlockValues) +
                                    lane / kQ8BlockValues;
            scales[block_index] = qscale;
            terms[block_index] = make_float2(qscale, static_cast<float>(sum));
        }
    }
    if constexpr (FillMode != 1) {
        if (tile != nullptr) {
            // The dequantized value the staging pass reconstructs from the q8
            // bytes, in canonical order.
            tile[row * size + lane] = q8_dequant_half(quantized, qscale);
        }
    }
    chain_trigger();
}

// Eight independent 128-value rows packed into one 1024-thread block (eight
// 128-thread groups, four warps each). Each group's warp_sum, four-entry shared
// publication and final warp_sum replay the exact 128-thread block_sum order
// above, so the norm scale, f32 rows, f16 tiles and q8 bytes stay bitwise with
// the one-row kernel. One shared barrier replaces the six barriers that eight
// one-row blocks would issue (two per row), and the grid shrinks eightfold.
constexpr int kSiluMulPackedRowSize = 128;
constexpr int kSiluMulPackedRows = 8;
static_assert(kSiluMulPackedRowSize * kSiluMulPackedRows == kRmsMaxThreads,
              "packed producer fills one 1024-thread block");
__global__ void rms_norm_silu_mul_q8_packed_kernel(
    const float* x, const float* __restrict__ weight, const float* gate, int size,
    float eps, float* out, int8_t* __restrict__ q8, float* __restrict__ scales,
    float2* __restrict__ terms, __half* __restrict__ tile) {
    chain_wait();
    const unsigned full_lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned group = warp >> 2;
    const unsigned warp_in_group = warp & 3u;
    const int row = static_cast<int>(blockIdx.x) * kSiluMulPackedRows +
                    static_cast<int>(group);
    const int lane = static_cast<int>(threadIdx.x & (kSiluMulPackedRowSize - 1));
    __shared__ float warp_sums[kSiluMulPackedRows][4];
    const float* row_x = x + static_cast<std::size_t>(row) * size;
    float* row_out =
        out != nullptr ? out + static_cast<std::size_t>(row) * size : nullptr;
    const float value = row_x[lane];
    const float gate_value = silu_value(gate[row * size + lane]);
    const float weight_value = weight[lane];
    const float partial = warp_sum(value * value);
    if (full_lane == 0) warp_sums[group][warp_in_group] = partial;
    __syncthreads();
    const float total =
        warp_sum(full_lane < 4u ? warp_sums[group][full_lane] : 0.0f);
    const float scale =
        rsqrtf(total / static_cast<float>(size) + eps);
    const float result = value * scale * weight_value * gate_value;
    if (row_out != nullptr) row_out[lane] = result;
    // The row's blocks are its warps in canonical value order, and byte
    // q8_group_offset(g) + j of a block holds canonical value 4g + j.
    const int block_lane = lane % kQ8BlockValues;
    const float qscale = q8_scale(q8_block_max(result));
    const float inv = q8_inv_scale(qscale);
    const int8_t quantized = q8_value(result, inv);
    if (q8 != nullptr) {
        const std::size_t q8_base = static_cast<std::size_t>(row) * size +
                                    static_cast<std::size_t>(lane - block_lane);
        q8[q8_base + q8_group_offset(block_lane >> 2) + (block_lane & 3)] = quantized;
        int sum = quantized;
#pragma unroll
        for (int offset = kQ8BlockValues / 2; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (block_lane == 0) {
            const int block_index = row * (size / kQ8BlockValues) +
                                    lane / kQ8BlockValues;
            scales[block_index] = qscale;
            terms[block_index] = make_float2(qscale, static_cast<float>(sum));
        }
    }
    if (tile != nullptr) {
        // The dequantized value the staging pass reconstructs from the q8
        // bytes, in canonical order.
        tile[row * size + lane] = q8_dequant_half(quantized, qscale);
    }
    chain_trigger();
}

// Normalizes one 4-value unit by the row scale and emits its f32 values. When
// the q8 workspace is requested it also quantizes the unit's eight-lane group
// into the lane-major q8 layout (q8_workspace.cuh) while the f32 row keeps the
// canonical order; when a caller-owned f16 tile is requested it writes the
// dequantized values in canonical order, bitwise with q8_to_f16_kernel over
// this fill. The max tree must run for every lane of the group, so `store` only
// guards the writes: the generic kernel's tail unit recomputes the last unit
// and discards it. The max starts from zero like quantize_q8_kernel and the
// per-value rounding matches it.
template <int FillMode = 0>
__device__ __forceinline__ void write_normalized_unit(
    const float4& xv, const float4& wv, float scale, int index, int unit,
    int lane_in_block, bool store, float* out, int8_t* q8, float* scales,
    __half* tile) {
    const float4 normalized = {xv.x * scale * wv.x, xv.y * scale * wv.y,
                               xv.z * scale * wv.z, xv.w * scale * wv.w};
    if (store) {
        *reinterpret_cast<float4*>(out + index) = normalized;
    }
    float max_abs = fmaxf(fmaxf(fabsf(normalized.x), fabsf(normalized.y)),
                          fmaxf(fabsf(normalized.z), fabsf(normalized.w)));
    // Seed zero like quantize_q8_kernel, so an all-NaN block collapses to
    // scale 0 and an all-zero (f16) tile instead of a NaN scale.
    max_abs = fmaxf(0.0f, max_abs);
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs,
                        __shfl_xor_sync(0xffffffffu, max_abs, offset, 8));
    }
    const float qscale = q8_scale(max_abs);
    const float inv = q8_inv_scale(qscale);
    const std::int8_t qx = q8_value(normalized.x, inv);
    const std::int8_t qy = q8_value(normalized.y, inv);
    const std::int8_t qz = q8_value(normalized.z, inv);
    const std::int8_t qw = q8_value(normalized.w, inv);
    if (store && (FillMode == 1 || q8 != nullptr)) {
        const int packed = (qx & 0xFF) | ((qy & 0xFF) << 8) |
                           ((qz & 0xFF) << 16) | ((qw & 0xFF) << 24);
        *reinterpret_cast<int*>(q8 + unit * kQ8BlockValues +
                                q8_group_offset(lane_in_block)) = packed;
        if (lane_in_block == 0) scales[unit] = qscale;
    }
    if constexpr (FillMode != 1) {
        if (store && tile != nullptr) {
            // The dequantized values the pair's staging pass reconstructs from
            // the q8 bytes, in canonical order: one 8-byte store per unit.
            alignas(8) __half converted[4] = {
                __float2half(qscale * static_cast<float>(qx)),
                __float2half(qscale * static_cast<float>(qy)),
                __float2half(qscale * static_cast<float>(qz)),
                __float2half(qscale * static_cast<float>(qw))};
            *reinterpret_cast<uint2*>(tile + index) =
                *reinterpret_cast<const uint2*>(converted);
        }
    }
}

// Fused RMS norm + Q4_0 activation quantization. One warp owns one 32-element
// block per iteration so the block max is a warp shuffle reduction and every
// lane writes one int8 value; the f32 output uses the same strided reduction
// as rms_norm_kernel's wide-row path, so it is bitwise identical there.
__global__ void rms_norm_q8_kernel(const float* x, const float* __restrict__ weight,
                                   int size, float eps, float* out,
                                   int8_t* __restrict__ q8,
                                   float* __restrict__ scales,
                                   __half* __restrict__ tile) {
    chain_wait();
    const int row = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * size;
    float* row_out = out + static_cast<std::size_t>(row) * size;
    int8_t* row_q8 =
        q8 != nullptr ? q8 + static_cast<std::size_t>(row) * size : nullptr;
    float* row_scales =
        scales != nullptr
            ? scales + static_cast<std::size_t>(row) * (size / kQ8BlockValues)
            : nullptr;
    __half* row_tile = tile != nullptr
                           ? tile + static_cast<std::size_t>(row) * size
                           : nullptr;
    const float scale =
        rsqrtf(block_sum_sq(row_x, size) / static_cast<float>(size) + eps);
    // Eight lanes per 32-element block, four contiguous elements each: float4
    // loads/stores, a three-step fmax shuffle tree, and one packed 4-byte int8
    // store per lane, placed at the lane-major offset the dp4a tiles read
    // (q8_workspace.cuh) while the f32 row keeps the canonical order. The max
    // and per-value rounding match quantize_q8_kernel.
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int subgroup = lane >> 3;
    const int lane_in_block = lane & 7;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int units = size / kQ8BlockValues;
    for (int base = warp * 4; base < units; base += warps * 4) {
        const int unit = base + subgroup;
        const int safe_unit = unit < units ? unit : units - 1;
        const int index = safe_unit * kQ8BlockValues + lane_in_block * 4;
        const float4 xv = *reinterpret_cast<const float4*>(row_x + index);
        const float4 wv = *reinterpret_cast<const float4*>(weight + index);
        write_normalized_unit(xv, wv, scale, index, safe_unit, lane_in_block,
                              unit < units, row_out, row_q8, row_scales,
                              row_tile);
    }
    chain_trigger();
}

// Prefill-width fused producer: rows > 1 with a 1024-multiple row would leave
// the single-block launch with one block per row, so each row is split across
// SplitBlocks kRmsHalfThreads-thread blocks (grid (SplitBlocks, rows)). Each
// block replays the exact 1024-thread block_sum_sq scale: physical thread tid
// owns virtual threads tid and tid + kRmsHalfThreads, so its two accumulators
// keep the original stride-1024 element order, its warp yields virtual warp
// sums p and p + 16 through warp_sum, and every warp replays the same 32-entry
// warp_sums butterfly (the result is identical in every lane, so one barrier
// suffices). The blocks then normalize and quantize disjoint parts of the
// size/32 units with the existing eight-lane write_normalized_unit mapping, so
// the f32 row, q8 bytes, scales and f16 tile stay bitwise with the single-block
// launch. Batch decode rows use eight blocks per row; wider rows keep the two.
template <int SplitBlocks>
__global__ void rms_norm_q8_two_block_kernel(
    const float* x, const float* __restrict__ weight, int size, float eps,
    float* out, int8_t* __restrict__ q8, float* __restrict__ scales,
    __half* __restrict__ tile) {
    chain_wait();
    constexpr int kVirtualThreads = kRmsMaxThreads;
    const int row = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * size;
    float* row_out = out + static_cast<std::size_t>(row) * size;
    int8_t* row_q8 =
        q8 != nullptr ? q8 + static_cast<std::size_t>(row) * size : nullptr;
    float* row_scales =
        scales != nullptr
            ? scales + static_cast<std::size_t>(row) * (size / kQ8BlockValues)
            : nullptr;
    __half* row_tile = tile != nullptr
                           ? tile + static_cast<std::size_t>(row) * size
                           : nullptr;
    __shared__ float warp_sums[kVirtualThreads / 32];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread & 31;
    const int warp = thread >> 5;
    float s0 = 0.0f;
    float s1 = 0.0f;
    if (size == 5120) {
        // Deployed hidden width: five passes cover the row exactly, so the
        // compiler schedules all ten loads ahead of the dependent adds while
        // preserving the per-stream virtual-thread accumulation order.
#pragma unroll
        for (int k = 0; k < 5; ++k) {
            const float a = row_x[thread + k * kVirtualThreads];
            const float b =
                row_x[thread + kRmsHalfThreads + k * kVirtualThreads];
            s0 += a * a;
            s1 += b * b;
        }
    } else {
        for (int i = thread; i < size; i += kVirtualThreads) {
            const float a = row_x[i];
            const float b = row_x[i + kRmsHalfThreads];
            s0 += a * a;
            s1 += b * b;
        }
    }
    const float sum0 = warp_sum(s0);
    const float sum1 = warp_sum(s1);
    if (lane == 0) {
        warp_sums[warp] = sum0;
        warp_sums[warp + kRmsHalfThreads / 32] = sum1;
    }
    // Issue the output loop's x and weight float4 loads before the reduction
    // barrier: every warp prefetches its first unit iteration and any warp
    // whose second iteration is in range also prefetches that one, so the
    // critical-path load latency is hidden under the block_sum butterfly.
    const int prefetch_subgroup = lane >> 3;
    const int prefetch_lane = lane & 7;
    const int prefetch_units = size / kQ8BlockValues;
    const int prefetch_part_units = prefetch_units / SplitBlocks;
    const int prefetch_begin = split * prefetch_part_units;
    constexpr int kPrefetchWarps = kRmsHalfThreads / 32;
    const int prefetch_base = warp * 4;
    const bool prefetch_valid = prefetch_base < prefetch_part_units;
    const int prefetch_unit =
        prefetch_begin + prefetch_base + prefetch_subgroup;
    const int prefetch_index =
        prefetch_unit * kQ8BlockValues + prefetch_lane * 4;
    float4 prefetched_xv = make_float4(0, 0, 0, 0);
    float4 prefetched_wv = make_float4(0, 0, 0, 0);
    if (prefetch_valid) {
        prefetched_xv = *reinterpret_cast<const float4*>(row_x + prefetch_index);
        prefetched_wv = *reinterpret_cast<const float4*>(weight + prefetch_index);
    }
    const int prefetch_base2 = prefetch_base + kPrefetchWarps * 4;
    const bool prefetch_valid2 = prefetch_base2 < prefetch_part_units;
    const int prefetch_unit2 =
        prefetch_begin + prefetch_base2 + prefetch_subgroup;
    const int prefetch_index2 =
        prefetch_unit2 * kQ8BlockValues + prefetch_lane * 4;
    float4 prefetched_xv2 = make_float4(0, 0, 0, 0);
    float4 prefetched_wv2 = make_float4(0, 0, 0, 0);
    if (prefetch_valid2) {
        prefetched_xv2 =
            *reinterpret_cast<const float4*>(row_x + prefetch_index2);
        prefetched_wv2 =
            *reinterpret_cast<const float4*>(weight + prefetch_index2);
    }
    __syncthreads();
    // Every warp replays block_sum's final butterfly over the 32 virtual-warp
    // sums; its lane result is the same in every thread, so the scale needs no
    // second barrier.
    const float total = warp_sum(warp_sums[lane]);
    const float scale =
        rsqrtf(total / static_cast<float>(size) + eps);
    const int subgroup = lane >> 3;
    const int lane_in_block = lane & 7;
    const int units = size / kQ8BlockValues;
    const int part_units = units / SplitBlocks;
    const int unit_begin = split * part_units;
    constexpr int kBlockWarps = kRmsHalfThreads / 32;
    for (int base = warp * 4; base < part_units; base += kBlockWarps * 4) {
        const int unit = unit_begin + base + subgroup;
        const int index = unit * kQ8BlockValues + lane_in_block * 4;
        float4 xv;
        float4 wv;
        if (base == prefetch_base) {
            xv = prefetched_xv;
            wv = prefetched_wv;
        } else if (base == prefetch_base2) {
            xv = prefetched_xv2;
            wv = prefetched_wv2;
        } else {
            xv = *reinterpret_cast<const float4*>(row_x + index);
            wv = *reinterpret_cast<const float4*>(weight + index);
        }
        write_normalized_unit(xv, wv, scale, index, unit, lane_in_block, true,
                              row_out, row_q8, row_scales, row_tile);
    }
    chain_trigger();
}

// Deployed batch-decode producer: size 5120 split across eight 512-thread
// blocks (grid (8, rows)). The row width, unit count (160), per-block part
// (20 units, one output unit per warp 0..4) and virtual-thread counts are
// constants, so only the first prefetch slot exists and the five-pass
// reduction and warp_sums replay are unchanged: the f32 row, q8 words/scales
// and f16 tile stay bitwise with the generic split producer.
template <int FillMode = 0>
__global__ void rms_norm_static_5120_split8_kernel(
    const float* x, const float* __restrict__ weight, float eps, float* out,
    int8_t* __restrict__ q8, float* __restrict__ scales,
    __half* __restrict__ tile) {
    chain_wait();
    constexpr int kSize = 5120;
    constexpr int kVirtualThreads = kRmsMaxThreads;
    constexpr int kUnits = kSize / kQ8BlockValues;
    constexpr int kSplitBlocks = 8;
    constexpr int kPartUnits = kUnits / kSplitBlocks;
    const int row = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * kSize;
    float* row_out = out + static_cast<std::size_t>(row) * kSize;
    int8_t* row_q8 =
        (FillMode == 1 || q8 != nullptr)
            ? q8 + static_cast<std::size_t>(row) * kSize
            : nullptr;
    float* row_scales =
        (FillMode == 1 || scales != nullptr)
            ? scales + static_cast<std::size_t>(row) * kUnits
            : nullptr;
    __half* row_tile =
        FillMode == 1
            ? nullptr
            : (tile != nullptr
                   ? tile + static_cast<std::size_t>(row) * kSize
                   : nullptr);
    __shared__ float warp_sums[kVirtualThreads / 32];
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread & 31;
    const int warp = thread >> 5;
    float s0 = 0.0f;
    float s1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const float a = row_x[thread + k * kVirtualThreads];
        const float b =
            row_x[thread + kRmsHalfThreads + k * kVirtualThreads];
        s0 += a * a;
        s1 += b * b;
    }
    const float sum0 = warp_sum(s0);
    const float sum1 = warp_sum(s1);
    if (lane == 0) {
        warp_sums[warp] = sum0;
        warp_sums[warp + kRmsHalfThreads / 32] = sum1;
    }
    const int subgroup = lane >> 3;
    const int lane_in_block = lane & 7;
    const int prefetch_base = warp * 4;
    const int prefetch_unit = split * kPartUnits + prefetch_base + subgroup;
    const int prefetch_index =
        prefetch_unit * kQ8BlockValues + lane_in_block * 4;
    float4 prefetched_xv = make_float4(0, 0, 0, 0);
    float4 prefetched_wv = make_float4(0, 0, 0, 0);
    if (prefetch_base < kPartUnits) {
        prefetched_xv = *reinterpret_cast<const float4*>(row_x + prefetch_index);
        prefetched_wv = *reinterpret_cast<const float4*>(weight + prefetch_index);
    }
    __syncthreads();
    const float total = warp_sum(warp_sums[lane]);
    const float scale = rsqrtf(total / static_cast<float>(kSize) + eps);
    if (warp < kPartUnits / 4) {
        write_normalized_unit<FillMode>(prefetched_xv, prefetched_wv, scale,
                                        prefetch_index, prefetch_unit,
                                        lane_in_block, true, row_out, row_q8,
                                        row_scales, row_tile);
    }
    chain_trigger();
}

// Decode-width fused producer: rows == 1 would run the kernel above on a single
// SM, so such rows are split into kRmsMaxThreads-value segments and launched as
// one 256-thread block per segment (up to kRmsSplitBlocks of them, strided for
// wider rows). Every block recomputes the exact 1024-thread scale of the
// single-block launch: four consecutive virtual threads per thread, one float4
// load per segment in the same increasing-index order as block_sum_sq, then
// block_sum's warp butterfly replayed straight from the registers (its three
// inter-thread steps are width-8 shuffles within the eight-lane group that
// holds each virtual warp, its two intra-thread steps are plain adds) and the
// same final butterfly. The RMS scale is therefore bitwise identical. Each
// block reads the whole row (the reduction needs every value) but reads the
// weights of and writes only its own segments; thread u holds elements
// 4u..4u+3 of a segment, which is exactly the eight-lane unit mapping, so the
// outputs stay disjoint and every bitwise contract of the single-block path is
// preserved. The weight pointer is left non-restrict so its prefetch stays
// before the reduction barrier instead of being rescheduled after it, where the
// load latency would be exposed.
template <int FillMode = 0>
__global__ void rms_norm_q8_split_kernel(const float* x, const float* weight,
                                         int size, float eps, float* out,
                                         int8_t* __restrict__ q8,
                                         float* __restrict__ scales,
                                         __half* __restrict__ tile) {
    chain_wait();
    constexpr int kVirtualThreads = kRmsMaxThreads;
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread & 31;
    const int lane_base = thread * 4;
    __shared__ float warp_sums[kVirtualThreads / 32];
    // Four consecutive virtual threads per thread, one float4 per 1024-value
    // segment, and four independent accumulators. The five-segment wide row is
    // the deployed shape, so the 5-wide unroll keeps every segment load in
    // flight and the pass costs one memory latency; each accumulator sees its
    // virtual thread's values in the increasing-index order block_sum_sq adds
    // them.
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
#pragma unroll 5
    for (int i = lane_base; i < size; i += kVirtualThreads) {
        const float4 xv = *reinterpret_cast<const float4*>(x + i);
        s0 += xv.x * xv.x;
        s1 += xv.y * xv.y;
        s2 += xv.z * xv.z;
        s3 += xv.w * xv.w;
    }
    // This block's first segment loads while the reduction runs.
    const int segments = size / kVirtualThreads;
    const int stride = static_cast<int>(gridDim.x);
    const int first_segment = static_cast<int>(blockIdx.x);
    const int first_index = first_segment * kVirtualThreads + lane_base;
    const float4 first_x = *reinterpret_cast<const float4*>(x + first_index);
    const float4 first_w = *reinterpret_cast<const float4*>(weight + first_index);
    // block_sum's warp butterfly for the virtual warp held by this eight-lane
    // group: offsets 16, 8 and 4 pair the group's threads, offsets 2 and 1 pair
    // the thread's own four values; lane 0's result is selected below.
    float a0 = s0 + __shfl_xor_sync(0xffffffffu, s0, 4, 8);
    float a1 = s1 + __shfl_xor_sync(0xffffffffu, s1, 4, 8);
    float a2 = s2 + __shfl_xor_sync(0xffffffffu, s2, 4, 8);
    float a3 = s3 + __shfl_xor_sync(0xffffffffu, s3, 4, 8);
    float b0 = a0 + __shfl_xor_sync(0xffffffffu, a0, 2, 8);
    float b1 = a1 + __shfl_xor_sync(0xffffffffu, a1, 2, 8);
    float b2 = a2 + __shfl_xor_sync(0xffffffffu, a2, 2, 8);
    float b3 = a3 + __shfl_xor_sync(0xffffffffu, a3, 2, 8);
    float c0 = b0 + __shfl_xor_sync(0xffffffffu, b0, 1, 8);
    float c1 = b1 + __shfl_xor_sync(0xffffffffu, b1, 1, 8);
    float c2 = b2 + __shfl_xor_sync(0xffffffffu, b2, 1, 8);
    float c3 = b3 + __shfl_xor_sync(0xffffffffu, b3, 1, 8);
    if ((thread & 7) == 0) {
        warp_sums[thread >> 3] = (c0 + c2) + (c1 + c3);
    }
    __syncthreads();
    // Every warp replays block_sum's final butterfly; its lane-0 result is the
    // same in all of them, so the scale needs one barrier and no broadcast
    // through shared memory.
    const float total = warp_sum(warp_sums[lane]);
    const float scale = rsqrtf(__shfl_sync(0xffffffffu, total, 0) /
                               static_cast<float>(size) + eps);
    const int unit_in_segment = thread >> 3;
    const int lane_in_block = thread & 7;
    for (int segment = first_segment; segment < segments; segment += stride) {
        const int index = segment * kVirtualThreads + lane_base;
        float4 xv;
        float4 wv;
        if (segment == first_segment) {
            xv = first_x;
            wv = first_w;
        } else {
            xv = *reinterpret_cast<const float4*>(x + index);
            wv = *reinterpret_cast<const float4*>(weight + index);
        }
        const int unit = segment * (kVirtualThreads / kQ8BlockValues) +
                         unit_in_segment;
        write_normalized_unit<FillMode>(xv, wv, scale, index, unit,
                                        lane_in_block, true, out, q8, scales,
                                        tile);
    }
    chain_trigger();
}
}  // namespace

namespace {
// gate rows use out_stride; the fused wrapper always passes out_stride == size.
template <bool WithGate>
Status launch_rms_norm(const float* x, const float* weight, const float* gate,
                       int rows, int size, int in_stride, int out_stride, float eps,
                       float* out) {
    if (x == nullptr || weight == nullptr || out == nullptr || rows <= 0 || size <= 0 ||
        in_stride < size || out_stride < size) {
        return Status::Error;
    }
    if constexpr (WithGate) {
        if (gate == nullptr) return Status::Error;
    }
    launch_chain(true, dim3(warp_threads<kRmsMaxThreads>(size)),
                 rms_norm_kernel<WithGate>, dim3(rows), x, weight, gate, size,
                 in_stride, out_stride, eps, out);
    return finish_launch();
}
}  // namespace

Status rms_norm_strided(const float* x, const float* weight, int rows, int size,
                        int in_stride, int out_stride, float eps, float* out) {
    return launch_rms_norm<false>(x, weight, nullptr, rows, size, in_stride,
                                  out_stride, eps, out);
}

Status rms_norm_silu_mul(const float* x, const float* weight, const float* gate,
                         int rows, int size, float eps, float* out) {
    return launch_rms_norm<true>(x, weight, gate, rows, size, size, size, eps, out);
}

bool rms_norm_silu_mul_q8_supported(int rows, int size) {
    // The fill's warp trees assume every lane of the row is active and 32
    // values per warp, so the width must be whole q8 blocks within the
    // one-value-per-lane launch.
    return rows > 0 && size > 0 && size % kQ8BlockValues == 0 &&
           size <= kRmsMaxThreads;
}

Status rms_norm_silu_mul_q8(const float* x, const float* weight, const float* gate,
                            int rows, int size, float eps, float* out,
                            std::uint64_t* generation) {
    if (generation == nullptr || x == nullptr || weight == nullptr ||
        gate == nullptr || out == nullptr ||
        !rms_norm_silu_mul_q8_supported(rows, size)) {
        return Status::Error;
    }
    if (!ensure_q8_workspace(static_cast<std::size_t>(rows) * size)) {
        return Status::Error;
    }
    // The pointers are taken after the ensure: a growing workspace moves them.
    if (size == 128) {
        launch_chain(true, dim3(128), rms_norm_silu_mul_q8_kernel<128, 1>,
                     dim3(rows), x, weight, gate, size, eps, out,
                     q8_workspace.values, q8_workspace.scales,
                     q8_workspace.min_terms, nullptr);
    } else {
        launch_chain(true, dim3(size), rms_norm_silu_mul_q8_kernel<0>, dim3(rows),
                     x, weight, gate, size, eps, out, q8_workspace.values,
                     q8_workspace.scales, q8_workspace.min_terms, nullptr);
    }
    const Status status = finish_launch();
    if (status == Status::Ok) *generation = advance_q8_generation();
    return status;
}

Status rms_norm_silu_mul_f16(const float* x, const float* weight, const float* gate,
                             int rows, int size, float eps, float* out, void* tile) {
    if (tile == nullptr || x == nullptr || weight == nullptr || gate == nullptr ||
        !rms_norm_silu_mul_q8_supported(rows, size)) {
        return Status::Error;
    }
    // The tile-only variant writes no q8 workspace and skips the f32 row store
    // when `out` is null: the same one-value-per-lane launch runs with the
    // workspace outputs disabled and the guarded row store, so both f32 and
    // f16 bytes stay the q8 fill's (only the workspace stores are skipped).
    if (size == kSiluMulPackedRowSize && rows >= 1024 &&
        rows % kSiluMulPackedRows == 0) {
        launch_chain(true, dim3(kRmsMaxThreads),
                     rms_norm_silu_mul_q8_packed_kernel,
                     dim3(rows / kSiluMulPackedRows), x, weight, gate, size,
                     eps, out, nullptr, nullptr, nullptr,
                     static_cast<__half*>(tile));
    } else if (size == 128) {
        launch_chain(true, dim3(128), rms_norm_silu_mul_q8_kernel<128>,
                     dim3(rows), x, weight, gate, size, eps, out, nullptr,
                     nullptr, nullptr, static_cast<__half*>(tile));
    } else {
        launch_chain(true, dim3(size), rms_norm_silu_mul_q8_kernel<0>,
                     dim3(rows), x, weight, gate, size, eps, out, nullptr,
                     nullptr, nullptr, static_cast<__half*>(tile));
    }
    return finish_launch();
}

Status rms_norm(const float* x, const float* weight, int rows, int size, float eps,
                float* out) {
    return rms_norm_strided(x, weight, rows, size, size, size, eps, out);
}

Status rms_norm_q4(const float* x, const float* weight, int rows, int size, float eps,
                   float* out, Q4Activation* activation, F16Activation* tile) {
    const bool fill_q8 = activation != nullptr;
    // A tile handle without a buffer names no tile; the caller keeps the buffer
    // alive and the pass only writes it.
    const void* tile_data = tile != nullptr ? tile->data : nullptr;
    __half* tile_out = static_cast<__half*>(const_cast<void*>(tile_data));
    if (!fill_q8 && tile_out == nullptr) {
        return rms_norm(x, weight, rows, size, eps, out);
    }
    if (x == nullptr || weight == nullptr || out == nullptr || rows <= 0 || size <= 0 ||
        size % kQ8BlockValues != 0) {
        return Status::Error;
    }
    if (fill_q8 && !ensure_q8_workspace(static_cast<std::size_t>(rows) * size)) {
        return Status::Error;
    }
    // The pointers are taken after the ensure: a growing workspace moves them.
    int8_t* q8 = fill_q8 ? q8_workspace.values : nullptr;
    float* scales = fill_q8 ? q8_workspace.scales : nullptr;
    // The split producer replays the 1024-thread reduction, so it only covers
    // widths that the single-block launch runs with 1024 threads.
    if (rows == 1 && size % kRmsMaxThreads == 0) {
        const int segments = size / kRmsMaxThreads;
        const int blocks = segments < kRmsSplitBlocks ? segments : kRmsSplitBlocks;
        if (q8 != nullptr && tile_out == nullptr) {
            launch_chain(true, dim3(kRmsSplitThreads),
                         rms_norm_q8_split_kernel<1>, dim3(blocks), x, weight,
                         size, eps, out, q8, scales, tile_out);
        } else {
            launch_chain(true, dim3(kRmsSplitThreads),
                         rms_norm_q8_split_kernel<0>, dim3(blocks), x, weight,
                         size, eps, out, q8, scales, tile_out);
        }
    } else if (rows > 1 && rows <= 8 && size == 5120) {
        if (q8 != nullptr && tile_out == nullptr) {
            launch_chain(true, dim3(kRmsHalfThreads),
                         rms_norm_static_5120_split8_kernel<1>, dim3(8, rows),
                         x, weight, eps, out, q8, scales, tile_out);
        } else {
            launch_chain(true, dim3(kRmsHalfThreads),
                         rms_norm_static_5120_split8_kernel<0>, dim3(8, rows),
                         x, weight, eps, out, q8, scales, tile_out);
        }
    } else if (rows > 1 && size % kRmsMaxThreads == 0 && rows <= 8) {
        launch_chain(true, dim3(kRmsHalfThreads),
                     rms_norm_q8_two_block_kernel<8>, dim3(8, rows), x, weight,
                     size, eps, out, q8, scales, tile_out);
    } else if (rows > 1 && size % kRmsMaxThreads == 0) {
        launch_chain(true, dim3(kRmsHalfThreads),
                     rms_norm_q8_two_block_kernel<2>, dim3(2, rows), x, weight,
                     size, eps, out, q8, scales, tile_out);
    } else {
        launch_chain(true, dim3(warp_threads<kRmsMaxThreads>(size)),
                     rms_norm_q8_kernel, dim3(rows), x, weight, size, eps, out,
                     q8, scales, tile_out);
    }
    const Status status = finish_launch();
    if (status == Status::Ok) {
        if (fill_q8) *activation = {rows, size, advance_q8_generation()};
        if (tile != nullptr) *tile = {rows, size, 0, tile_data};
    }
    return status;
}
}  // namespace instinct::kernel::cuda
