#include "megakernel.h"

#include "activation.cuh"
#include "epilogue.cuh"
#include "launch.cuh"
#include "q8_workspace.cuh"
#include "quant_units.cuh"
#include "reduction.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace instinct::kernel::cuda {
namespace {
constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kAttentionTile = 16;
constexpr int kMaxHead = 256;
constexpr int kNormFloats = 128;  // also holds argmax values and indices
constexpr int kGdnFloats = 2 * kThreads;
// Round-9 S-A: the Attention region also hosts the staged dp4a weight ring and the
// CTA-shared activation ring (see static_assert below).
constexpr int kAttentionFloats = 7176;
constexpr int kSeparateFloats = kNormFloats + kGdnFloats + kAttentionFloats;

__device__ float sum_block(float value, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    value = warp_sum(value);
    if (lane == 0) scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = warp_sum(lane < kWarps ? scratch[lane] : 0.0f);
        if (lane == 0) scratch[0] = value;
    }
    __syncthreads();
    return scratch[0];
}

template <typename Unit>
__device__ void embed(const MegaEmbedding& a, int task) {
    const int units = a.width / Unit::kSize;
    const int per_row = (units + kWarps - 1) / kWarps;
    const int row = task / per_row;
    const int unit = (task % per_row) * kWarps + (threadIdx.x >> 5);
    if (unit >= units) return;
    const int lane = threadIdx.x & 31;
    const auto* block = static_cast<const std::uint8_t*>(a.weight) +
        (static_cast<std::size_t>(a.tokens[row]) * units + unit) * Unit::kBytes;
    for (int group = 0; group < Unit::kSize / 32; ++group)
        a.out[static_cast<std::size_t>(row) * a.width + unit * Unit::kSize +
              group * 32 + lane] = Unit::warp_value(block, lane, group);
}

struct FloatUnit {
    static constexpr int kSize = 32, kBytes = 128;
    __device__ static float warp_value(const std::uint8_t* p, int lane, int) {
        return reinterpret_cast<const float*>(p)[lane];
    }
};
struct Q8Unit {
    static constexpr int kSize = 32, kBytes = 34;
    __device__ static float warp_value(const std::uint8_t* p, int lane, int) {
        return load_f16(p) * reinterpret_cast<const std::int8_t*>(p + 2)[lane];
    }
};

// Eight-lane groups: one 32-value block per group, four values per lane. The
// task covers a whole CTA of blocks so the quantizer keeps the spread fill's
// coalescing while staying inside the persistent grid.
constexpr int kQuantizeLanes = 8;
constexpr int kQuantizeUnitsPerTask = kThreads / kQuantizeLanes;
// Four lanes per 32-value unit, so a warp step covers eight units.
constexpr int kLinearUnitsPerWarp = 32 / kLinearLanesPerUnit;

// Device-side copies of the batch-tile policies: the exported host task counts
// own the rules, and the tile dispatchers must select exactly those tiles or a
// task would cover batch rows the plan never scheduled.
__host__ __device__ constexpr int linear_token_tile(int batch) {
    return batch <= 2 ? (batch < 1 ? 1 : batch) : 4;
}
__host__ __device__ constexpr int linear_dp4a_token_tile(int batch) {
    return batch <= 2 ? (batch < 1 ? 1 : batch) : (batch <= 4 ? 4 : 8);
}
constexpr bool tile_policy_matches(int batch) {
    return batch > 64 ||
           (linear_token_tile(batch) == mega_linear_token_tile(batch) &&
            linear_dp4a_token_tile(batch) == mega_linear_dp4a_token_tile(batch) &&
            tile_policy_matches(batch + 1));
}
static_assert(tile_policy_matches(1), "tile dispatch must match the exported policies");

// One packed int8 word per four activation values, rounded with the shared
// per-block rule.
__device__ __forceinline__ int pack_q8_quad(const float4& values, float inv) {
    const int q0 = q8_value(values.x, inv) & 0xFF;
    const int q1 = q8_value(values.y, inv) & 0xFF;
    const int q2 = q8_value(values.z, inv) & 0xFF;
    const int q3 = q8_value(values.w, inv) & 0xFF;
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// Byte of `element` (0..31) inside its 32-value block of the lane-major plane:
// the same permutation q8_group_offset gives the dp4a tiles, read element-wise.
__device__ __forceinline__ int q8_element_offset(int element) {
    const int group = element >> 2;
    return (group & 3) * kQ8LaneBytes + (group >> 2) * 4 + (element & 3);
}

// Scalar tile: one warp owns one output row and lane L takes element L of each
// 32-value group, the mapping the f32 and K-quant decoders use. With
// `Quantized` the activation is the int8 block plane, and scale * value is the
// same f32 product the fill would have stored, so those outputs stay bitwise.
template <typename Unit, int Tokens, bool Quantized>
__device__ __noinline__ void linear(const MegaLinear& a, int task) {
    const int row_blocks = (a.out_dim + kWarps - 1) / kWarps;
    const int first = task / row_blocks * Tokens;
    const int row = task % row_blocks * kWarps + (threadIdx.x >> 5);
    if (row >= a.out_dim) return;
    const int lane = threadIdx.x & 31;
    const int units = a.in_dim / Unit::kSize;
    const int groups = Unit::kSize / 32;
    const auto* weight = static_cast<const std::uint8_t*>(a.weight) +
        static_cast<std::size_t>(row) * units * Unit::kBytes;
    const auto* quantized = reinterpret_cast<const std::int8_t*>(a.x);
    const int scale_row = a.in_dim / 32;
    float sums[Tokens] = {};
    for (int unit = 0; unit < units; ++unit) {
        for (int group = 0; group < groups; ++group) {
            const float w = Unit::warp_value(weight + unit * Unit::kBytes, lane, group);
            const int column = unit * Unit::kSize + group * 32 + lane;
            const int block = unit * groups + group;
            const int quantized_column =
                unit * Unit::kSize + group * 32 + q8_element_offset(lane);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (first + t >= a.batch) continue;
                const std::size_t base = static_cast<std::size_t>(first + t) * a.in_dim;
                if constexpr (Quantized) {
                    const float value =
                        a.x_scales[static_cast<std::size_t>(first + t) * scale_row + block] *
                        static_cast<float>(quantized[base + quantized_column]);
                    sums[t] += w * value;
                } else {
                    sums[t] += w * a.x[base + column];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float total = warp_sum(sums[t]);
        if (lane == 0 && first + t < a.batch)
            store_epilogue(total, static_cast<std::size_t>(first + t) * a.out_dim + row,
                           row, a.epilogue, a.out);
    }
}

// Q4 dp4a weight staging. The tile reads weight bytes, not decoded values, so a
// row's 32-value blocks can be copied unchanged into shared memory and the same
// consumer can run on top of the copy: the integer nibble packs, the block
// scale and every address offset keep their meaning, so the staged path is
// bitwise with the direct one instead of merely within tolerance.
//
// One chunk is 32 consecutive blocks of one row (Q4_0 576 B, Q4_1 640 B), i.e.
// exactly four warp steps, and every warp owns a private ring of
// kStagedStages chunks. The ring lives in the Attention scratch region: a
// Linear instruction runs no Attention task and grid.sync separates
// instructions, so the two lifetimes never overlap (under Reuse the same bytes
// are also the norm and gdn scratch, for the same reason) and the arena size,
// the register count and the resident CTAs all stay where they are.
constexpr int kStagedUnits = 32;
// Four stages already overlap copy with compute on the dominant in_dim=5120
// rows (five chunks); six keep more bytes in flight on the wider ones.
constexpr int kStagedStages = 4;
constexpr int kStagedCopies = 16;  // bytes per cp.async.cg transaction
constexpr int kStagedMaxChunkBytes = kStagedUnits * static_cast<int>(kQ4_1BlockBytes);
static_assert(kStagedUnits % kLinearUnitsPerWarp == 0, "a chunk must tile whole warp steps");
static_assert(kQ4_0BlockBytes * kStagedUnits % kStagedCopies == 0 &&
                  kQ4_1BlockBytes * kStagedUnits % kStagedCopies == 0,
              "a chunk must be whole cp.async transactions");
// Round-9 S-A geometry: per-warp weight ring, then CTA-shared activation stages
// of eight tokens x (32 units of int8 + 32 f32 unit scales).
constexpr int kActivationTokens = 8;
constexpr int kActivationValueBytes = kStagedUnits * 32;
constexpr int kActivationScales = kStagedUnits;
constexpr int kActivationScaleOffset = kActivationTokens * kActivationValueBytes;
constexpr int kActivationStageBytes =
    kActivationScaleOffset + kActivationTokens * kActivationScales * static_cast<int>(sizeof(float));
constexpr int kActivationStages = 2;
constexpr int kStagedWeightBytes = kWarps * kStagedStages * kStagedMaxChunkBytes;
static_assert(kStagedWeightBytes % 16 == 0 && kActivationStageBytes % 16 == 0,
              "activation stages must keep 16-byte alignment");
static_assert(kStagedWeightBytes + kActivationStages * kActivationStageBytes + kStagedCopies <=
                  static_cast<int>(kAttentionFloats * sizeof(float)),
              "the staged rings must fit the Attention scratch region");
static_assert(kAttentionFloats >= kAttentionTile * kMaxHead + 32,
              "the Attention scratch region must keep its own footprint");

__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(src));
}
// L1-cacheable 16-byte copy: the four warps of a task read the same activation
// rows, so the activation stage stays in L1 traffic (cp.async.cg would bypass it).
__device__ __forceinline__ void cp_async_16_ca(void* dst, const void* src) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(src));
}
__device__ __forceinline__ void cp_async_8(void* dst, const void* src) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(address), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template <int Pending>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending));
}

// Copies one chunk of `Unit` blocks into `dst`. The row start and the chunk
// stride are 16-byte aligned for every q4 matrix that takes the staged path;
// the guards in the tile fall back to the direct path otherwise.
template <typename Unit>
__device__ __forceinline__ void stage_chunk(std::uint8_t* dst, const std::uint8_t* src,
                                            int lane) {
    constexpr int kCopies = kStagedUnits * Unit::kBytes / kStagedCopies;
#pragma unroll
    for (int copy = lane; copy < kCopies; copy += 32)
        cp_async_16(dst + copy * kStagedCopies, src + copy * kStagedCopies);
}

// int8 dp4a tile: one warp owns one output row and four lanes share one
// 32-value unit, so a warp step covers eight units and each lane's two dp4a
// consume the int2 the quantizer wrote at q8_lane_offset. Q4_0's signed lane
// pack makes the integer dot the whole product; Q4_1 stays unsigned and pays
// the block's min term with the lane's activation sum. Both fold the per-block
// activation scale in after the dot, so the accumulation stays f32.
//
// One warp step: `blocks` is the step's first 32-value block (global or the
// staged shared copy), `unit` its first unit index. Both weight paths call this
// so they execute the same arithmetic on the same bytes.
template <typename Unit, int Tokens>
__device__ __forceinline__ void dp4a_step(const std::uint8_t* blocks, int unit,
                                          const std::int8_t* quantized,
                                          const float* x_scales, int first, int batch,
                                          int scale_row, int in_dim, int lane_in_unit,
                                          int unit_slot, float* sums) {
    const std::uint8_t* block = blocks + unit_slot * Unit::kBytes;
    int packed_low = 0, packed_high = 0;
    float weight_scale = 0.0f, weight_min = 0.0f;
    if constexpr (Unit::kDp4aMin) {
        Unit::lane_int8_min(block, lane_in_unit, packed_low, packed_high, weight_scale,
                            weight_min);
    } else {
        Unit::lane_int8(block, lane_in_unit, packed_low, packed_high);
        weight_scale = load_f16(block);
    }
    const int column = q8_lane_offset(lane_in_unit);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (first + t >= batch) continue;
        const std::size_t base =
            static_cast<std::size_t>(first + t) * in_dim + unit * Unit::kSize + column;
        const int2 act = *reinterpret_cast<const int2*>(quantized + base);
        const float act_scale =
            x_scales[static_cast<std::size_t>(first + t) * scale_row + unit];
        const int dot = __dp4a(packed_low, act.x, __dp4a(packed_high, act.y, 0));
        if constexpr (Unit::kDp4aMin) {
            const int lane_sum = __dp4a(act.x, 0x01010101, __dp4a(act.y, 0x01010101, 0));
            sums[t] = fmaf(static_cast<float>(dot) * weight_scale +
                               static_cast<float>(lane_sum) * weight_min,
                           act_scale, sums[t]);
        } else {
            sums[t] = fmaf(static_cast<float>(dot), weight_scale * act_scale, sums[t]);
        }
    }
}

// Round-9 S-A: one warp step against the CTA-shared activation stage. The
// arithmetic is dp4a_step's, operand for operand: the int8 values and f32 unit
// scales are byte copies of the global plane, so the sums are bitwise.
template <typename Unit, int Tokens>
__device__ __forceinline__ void dp4a_step_staged(const std::uint8_t* blocks,
                                                 const std::uint8_t* acts, int local_unit,
                                                 int unit_slot, int lane_in_unit, int first,
                                                 int batch, float* sums) {
    static_assert(Unit::kSize == 32, "staged activations are indexed per 32-value unit");
    const std::uint8_t* block = blocks + unit_slot * Unit::kBytes;
    int packed_low = 0, packed_high = 0;
    float weight_scale = 0.0f, weight_min = 0.0f;
    if constexpr (Unit::kDp4aMin) {
        Unit::lane_int8_min(block, lane_in_unit, packed_low, packed_high, weight_scale,
                            weight_min);
    } else {
        Unit::lane_int8(block, lane_in_unit, packed_low, packed_high);
        weight_scale = load_f16(block);
    }
    const int column = q8_lane_offset(lane_in_unit);
    const auto* scales = reinterpret_cast<const float*>(acts + kActivationScaleOffset);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (first + t >= batch) continue;
        const int2 act = *reinterpret_cast<const int2*>(
            acts + t * kActivationValueBytes + local_unit * 32 + column);
        const float act_scale = scales[t * kActivationScales + local_unit];
        const int dot = __dp4a(packed_low, act.x, __dp4a(packed_high, act.y, 0));
        if constexpr (Unit::kDp4aMin) {
            const int lane_sum = __dp4a(act.x, 0x01010101, __dp4a(act.y, 0x01010101, 0));
            sums[t] = fmaf(static_cast<float>(dot) * weight_scale +
                               static_cast<float>(lane_sum) * weight_min,
                           act_scale, sums[t]);
        } else {
            sums[t] = fmaf(static_cast<float>(dot), weight_scale * act_scale, sums[t]);
        }
    }
}

// Copies chunk `chunk` of every valid token into one activation stage: 16-byte
// copies for the int8 values, 8-byte copies for the f32 unit scales. All CTA
// threads take part, because the four warps of one task share its token rows.
template <int Tokens>
__device__ __forceinline__ void stage_activations(std::uint8_t* stage,
                                                  const std::int8_t* quantized,
                                                  const float* x_scales, int first, int batch,
                                                  int in_dim, int scale_row, int chunk) {
    constexpr int kValueCopies = kActivationValueBytes / 16;
    constexpr int kScaleCopies = kActivationScales * static_cast<int>(sizeof(float)) / 8;
#pragma unroll
    for (int k = threadIdx.x; k < Tokens * kValueCopies; k += kThreads) {
        const int t = k / kValueCopies, copy = k % kValueCopies;
        if (first + t < batch)
            cp_async_16_ca(stage + t * kActivationValueBytes + copy * 16,
                        quantized + static_cast<std::size_t>(first + t) * in_dim +
                            chunk * kActivationValueBytes + copy * 16);
    }
    std::uint8_t* scale_stage = stage + kActivationScaleOffset;
#pragma unroll
    for (int k = threadIdx.x; k < Tokens * kScaleCopies; k += kThreads) {
        const int t = k / kScaleCopies, copy = k % kScaleCopies;
        if (first + t < batch)
            cp_async_8(scale_stage + t * kActivationScales * static_cast<int>(sizeof(float)) + copy * 8,
                       x_scales + static_cast<std::size_t>(first + t) * scale_row +
                           chunk * kActivationScales + copy * 2);
    }
}

template <typename Unit, int Tokens>
__device__ __noinline__ void linear_dp4a(const MegaLinear& a, int task,
                                         std::uint8_t* staged) {
    // Round-13 S1: loop-invariant fields are read once; the staged loops below
    // use these locals instead of re-loading them through `a` on every chunk.
    const int batch = a.batch;
    const int in_dim = a.in_dim;
    const int out_dim = a.out_dim;
    const float* x_scales = a.x_scales;
    const int row_blocks = (out_dim + kWarps - 1) / kWarps;
    const int first = task / row_blocks * Tokens;
    const int row = task % row_blocks * kWarps + (threadIdx.x >> 5);
    const bool active = row < out_dim;
    const int lane = threadIdx.x & 31;
    const int lane_in_unit = lane % kLinearLanesPerUnit;
    const int unit_slot = lane / kLinearLanesPerUnit;
    const int units = in_dim / Unit::kSize;
    const int scale_row = in_dim / 32;
    const int chunks = units / kStagedUnits;
    const auto* weight_base = static_cast<const std::uint8_t*>(a.weight);
    const auto* quantized = reinterpret_cast<const std::int8_t*>(a.x);
    // The path depends only on instruction-wide values, so every warp of the CTA
    // takes the same branch and the staged path's barriers are reached by all.
    const bool staged_path = chunks > 0 && units % kStagedUnits == 0 &&
        (units * Unit::kBytes) % kStagedCopies == 0 && scale_row % 2 == 0 &&
        (reinterpret_cast<std::uintptr_t>(weight_base) & (kStagedCopies - 1)) == 0 &&
        (reinterpret_cast<std::uintptr_t>(a.x) & (kStagedCopies - 1)) == 0 &&
        (reinterpret_cast<std::uintptr_t>(x_scales) & 7) == 0;
    const auto finish = [&](const float (&sums)[Tokens]) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float total = warp_sum(sums[t]);
            if (lane == 0 && first + t < batch)
                store_epilogue(total, static_cast<std::size_t>(first + t) * out_dim + row,
                               row, a.epilogue, a.out);
        }
    };
    if (!staged_path) {
        if (!active) return;
        const auto* weight = weight_base + static_cast<std::size_t>(row) * units * Unit::kBytes;
        float sums[Tokens] = {};
        for (int unit = unit_slot; unit < units; unit += kLinearUnitsPerWarp)
            dp4a_step<Unit, Tokens>(weight + (unit - unit_slot) * Unit::kBytes, unit,
                                    quantized, x_scales, first, batch, scale_row,
                                    in_dim, lane_in_unit, unit_slot, sums);
        finish(sums);
        return;
    }
    // Inactive warps (rows past out_dim) run the same copies and barriers with no
    // weight traffic and no arithmetic, so no CTA thread leaves the loop early.
    constexpr int kChunkBytes = kStagedUnits * Unit::kBytes;
    const auto* weight = weight_base + static_cast<std::size_t>(active ? row : 0) * units * Unit::kBytes;
    std::uint8_t* ring = staged + (threadIdx.x >> 5) * (kStagedStages * kChunkBytes);
    std::uint8_t* acts = staged + kStagedWeightBytes;
    // Each commit is issued unconditionally so the wait counts below stay fixed.
    // Groups: activation(c+1) then weight(c+3) per iteration, prologue A0 W0 W1 W2.
    const auto issue_activations = [&](int index) {
        if (index < chunks)
            stage_activations<Tokens>(acts + (index % kActivationStages) * kActivationStageBytes,
                                      quantized, x_scales, first, batch, in_dim,
                                      scale_row, index);
        cp_async_commit();
    };
    const auto issue_weights = [&](int index) {
        if (active && index < chunks)
            stage_chunk<Unit>(ring + (index % kStagedStages) * kChunkBytes,
                              weight + index * kChunkBytes, lane);
        cp_async_commit();
    };
    float sums[Tokens] = {};
    issue_activations(0);
    issue_weights(0);
    issue_weights(1);
    issue_weights(2);
    for (int c = 0; c < chunks; ++c) {
        // Chunk c's activation group (A(c)) and weight group (W(c)) are complete for
        // this thread; the newest one or two groups may still be in flight.
        if (c == 0) cp_async_wait<2>();
        else cp_async_wait<1>();
        // Orders every thread's copies before the reads, and proves all warps have
        // finished chunk c-1, so the stages refilled below are free.
        __syncthreads();
        issue_activations(c + 1);
        issue_weights(c + 3);
        if (active) {
            const std::uint8_t* chunk = ring + (c % kStagedStages) * kChunkBytes;
            const std::uint8_t* act = acts + (c % kActivationStages) * kActivationStageBytes;
#pragma unroll
            for (int step = 0; step < kStagedUnits / kLinearUnitsPerWarp; ++step) {
                const int slot = step * kLinearUnitsPerWarp;
                dp4a_step_staged<Unit, Tokens>(chunk + slot * Unit::kBytes, act, slot + unit_slot,
                                               unit_slot, lane_in_unit, first, batch, sums);
            }
        }
    }
    if (active) finish(sums);
}

// Both tiles dispatch on the batch tile the plan builder used for the task
// count, so mega_linear_token_tile and mega_linear_dp4a_token_tile stay the
// policy. The scalar tile keeps the narrow batch tile: its 8-row variant costs
// the whole executor its third resident CTA (measured 190 vs 168 registers).
// `staged` is the shared ring the q4 dp4a tile may use; the scalar tiles keep
// their signature and read weights directly.
template <typename Unit, bool Quantized>
__device__ void linear_scalar_tile(const MegaLinear& a, int task) {
    const int tile = linear_token_tile(a.batch);
    if (tile == 1) linear<Unit, 1, Quantized>(a, task);
    else if (tile == 2) linear<Unit, 2, Quantized>(a, task);
    else linear<Unit, 4, Quantized>(a, task);
}

template <typename Unit>
__device__ void linear_dp4a_tile(const MegaLinear& a, int task, std::uint8_t* staged) {
    const int tile = linear_dp4a_token_tile(a.batch);
    if (tile == 1) linear_dp4a<Unit, 1>(a, task, staged);
    else if (tile == 2) linear_dp4a<Unit, 2>(a, task, staged);
    else if (tile == 4) linear_dp4a<Unit, 4>(a, task, staged);
    else linear_dp4a<Unit, 8>(a, task, staged);
}

// Unit-level decode for the scalar K-quant tiles. A lane decodes all eight
// 32-value groups of one 256-value unit into registers, so the header bytes,
// the scale/min pairs and this lane's qs/qh bytes are read once per unit
// instead of once per group. Each w[group] is the same f32 expression that
// Q5_KBlock::warp_value and Q6_KBlock::warp_value evaluate for that group, so
// the decoded weights are bitwise the group-wise values.
template <typename Unit>
__device__ __forceinline__ void kquant_unit_values(const std::uint8_t* block, int lane,
                                                   float (&w)[8]);

template <>
__device__ __forceinline__ void kquant_unit_values<Q5_KBlock>(const std::uint8_t* block,
                                                              int lane, float (&w)[8]) {
    const float d = load_f16(block);
    const float minimum_scale = load_f16(block + 2);
    const std::uint8_t high_byte = block[16 + lane];
#pragma unroll
    for (int group = 0; group < 8; ++group) {
        int scale = 0;
        int minimum = 0;
        Q5_KBlock::scale_min(block + 4, group, scale, minimum);
        const std::uint8_t ql_byte = block[48 + (group >> 1) * 32 + lane];
        const int low = (group & 1) ? (ql_byte >> 4) : (ql_byte & 0x0F);
        const int high = (high_byte >> group) & 1;
        const int q = low | (high << 4);
        w[group] = d * static_cast<float>(scale) * static_cast<float>(q) -
                   minimum_scale * static_cast<float>(minimum);
    }
}

template <>
__device__ __forceinline__ void kquant_unit_values<Q6_KBlock>(const std::uint8_t* block,
                                                              int lane, float (&w)[8]) {
    const float d = load_f16(block + 208);
    const auto* scales = reinterpret_cast<const std::int8_t*>(block + 192);
#pragma unroll
    for (int group = 0; group < 8; ++group) {
        const int rem = group & 3;
        const int chunk = group >> 2;
        const std::uint8_t low_byte =
            chunk ? (block[64 + (rem & 1) * 32 + lane]) : (block[(rem & 1) * 32 + lane]);
        const std::uint8_t qh_byte = block[128 + chunk * 32 + lane];
        const int ql_nibble = (rem >> 1) ? (low_byte >> 4) : (low_byte & 0x0F);
        const int qh_bits = (qh_byte >> (2 * rem)) & 3;
        const int q = (ql_nibble | (qh_bits << 4)) - 32;
        const float scale = static_cast<float>(scales[group * 2 + (lane >> 4)]);
        w[group] = d * scale * static_cast<float>(q);
    }
}

// Scalar K-quant tile with unit-level decode reuse. The accumulation keeps the
// order of linear<>: units ascend, groups ascend within a unit, and each
// sums[t] takes the same products in the same sequence, so the output is
// bitwise the same. Only the integer row/token/element indexing is hoisted out
// of the inner loops. `Quantized` selects the same int8 activation plane as
// linear<>.
template <typename Unit, int Tokens, bool Quantized>
__device__ __noinline__ void linear_kquant(const MegaLinear& a, int task) {
    const int row_blocks = (a.out_dim + kWarps - 1) / kWarps;
    const int first = task / row_blocks * Tokens;
    const int row = task % row_blocks * kWarps + (threadIdx.x >> 5);
    if (row >= a.out_dim) return;
    const int lane = threadIdx.x & 31;
    const int units = a.in_dim / Unit::kSize;
    constexpr int kGroups = Unit::kSize / 32;
    static_assert(kGroups == 8, "the K-quant unit decoders assume eight groups");
    const auto* weight = static_cast<const std::uint8_t*>(a.weight) +
        static_cast<std::size_t>(row) * units * Unit::kBytes;
    const auto* quantized = reinterpret_cast<const std::int8_t*>(a.x);
    const int scale_row = a.in_dim / 32;
    // Per-token indices are loop invariant: computed once per task. They fit in
    // 32 bits (batch <= 64, in_dim <= a few 10^4), and 32-bit indices keep the
    // register budget of the persistent kernel.
    bool valid[Tokens];
    int base[Tokens], scale_base[Tokens];
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        valid[t] = first + t < a.batch;
        base[t] = (first + t) * a.in_dim;
        scale_base[t] = (first + t) * scale_row;
    }
    const int lane_offset = q8_element_offset(lane);
    float sums[Tokens] = {};
    for (int unit = 0; unit < units; ++unit) {
        float w[kGroups];
        kquant_unit_values<Unit>(weight + unit * Unit::kBytes, lane, w);
        // Round-15 K1: lane g fetches the block scale of group g for each token, once
        // per unit; the group loop broadcasts it with a shuffle. The eight uniform
        // scale loads per unit and token become one lane-dependent load.
        float scale_lane[Tokens];
        if constexpr (Quantized) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const bool fetch = valid[t] && lane < kGroups;
                scale_lane[t] = fetch ? a.x_scales[scale_base[t] + unit * kGroups + lane] : 0.0f;
            }
        }
#pragma unroll
        for (int group = 0; group < kGroups; ++group) {
            const int column = unit * Unit::kSize + group * 32 + lane;
            const int quantized_column = unit * Unit::kSize + group * 32 + lane_offset;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if constexpr (Quantized) {
                    const float scale = __shfl_sync(0xffffffffu, scale_lane[t], group);
                    if (!valid[t]) continue;
                    const float value =
                        scale * static_cast<float>(quantized[base[t] + quantized_column]);
                    sums[t] += w[group] * value;
                } else {
                    if (!valid[t]) continue;
                    sums[t] += w[group] * a.x[base[t] + column];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float total = warp_sum(sums[t]);
        if (lane == 0 && first + t < a.batch)
            store_epilogue(total, static_cast<std::size_t>(first + t) * a.out_dim + row,
                           row, a.epilogue, a.out);
    }
}

// Batch tile policy identical to linear_scalar_tile (1/2/4 tokens): the K-quant
// tile keeps the narrow batch tile for the same register reason.
template <typename Unit, bool Quantized>
__device__ void linear_kquant_tile(const MegaLinear& a, int task) {
    const int tile = linear_token_tile(a.batch);
    if (tile == 1) linear_kquant<Unit, 1, Quantized>(a, task);
    else if (tile == 2) linear_kquant<Unit, 2, Quantized>(a, task);
    else linear_kquant<Unit, 4, Quantized>(a, task);
}

__device__ void norm(const MegaNormArgs& a, int row, float* scratch) {
    const int groups = a.groups > 0 ? a.groups : a.rows;
    const std::size_t input = static_cast<std::size_t>(row / groups) * a.x_batch_stride +
                              static_cast<std::size_t>(row % groups) * a.x_stride;
    const std::size_t output = static_cast<std::size_t>(row / groups) * a.out_batch_stride +
                               static_cast<std::size_t>(row % groups) * a.out_stride;
    const float* x = a.x + input;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < a.width; d += kThreads) sum += x[d] * x[d];
    const float total = sum_block(sum, scratch);
    const float inv = rsqrtf((a.kind == MegaNorm::L2 ? total : total / a.width) + a.eps);
    for (int d = threadIdx.x; d < a.width; d += kThreads) {
        float v = x[d] * inv;
        if (a.weight != nullptr) v *= a.weight[d];
        if (a.kind == MegaNorm::RmsSilu)
            v *= silu_value(a.gate[static_cast<std::size_t>(row) * a.width + d]);
        a.out[output + d] = v;
    }
}

// Fills the int8 block planes a Quantize instruction wrote: one 32-value block
// per eight-lane group, one float4 load per lane, the eight-lane max tree of the
// shared quantizer, and the lane-major word store the dp4a tile reads. The
// block max is seeded at zero like the standalone quantizer, so an all-NaN
// block keeps a zero scale instead of poisoning the row. A tail task clamps to
// the last block rather than returning, because the width-8 max needs its whole
// group live.
__device__ void quantize(const MegaQuantize& a, int task) {
    const int blocks = a.elements / kQ8BlockValues;
    if (blocks <= 0) return;
    const int unit = task * kQuantizeUnitsPerTask + threadIdx.x / kQuantizeLanes;
    const int lane = threadIdx.x % kQuantizeLanes;
    const bool active = unit < blocks;
    const int block = active ? unit : blocks - 1;
    const float4 values = *reinterpret_cast<const float4*>(
        a.x + static_cast<std::size_t>(block) * kQ8BlockValues + lane * 4);
    float max_abs = 0.0f;
    max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                                   fmaxf(fabsf(values.z), fabsf(values.w))));
#pragma unroll
    for (int offset = kQuantizeLanes / 2; offset > 0; offset >>= 1)
        max_abs = fmaxf(max_abs,
                        __shfl_xor_sync(0xFFFFFFFFu, max_abs, offset, kQuantizeLanes));
    const float scale = q8_scale(max_abs);
    const int packed = pack_q8_quad(values, q8_inv_scale(scale));
    if (!active) return;
    *reinterpret_cast<int*>(a.out + static_cast<std::size_t>(block) * kQ8BlockValues +
                            q8_group_offset(lane)) = packed;
    if (lane == 0) a.scales[block] = scale;
}

__device__ void conv(const MegaConv& a, int task) {
    const int blocks = (a.channels + kThreads - 1) / kThreads;
    const int row = task / blocks;
    const int channel = task % blocks * kThreads + threadIdx.x;
    if (channel >= a.channels) return;
    const MegaSequence& state = a.states[row];
    int tap = (state.past + 1) % a.taps;
    float sum = 0.0f;
    for (int j = 0; j < a.taps; ++j) {
        const float v = j == a.taps - 1
            ? a.x[static_cast<std::size_t>(row) * a.channels + channel]
            : state.window[static_cast<std::size_t>(tap) * a.channels + channel];
        sum += a.weight[channel * a.taps + j] * v;
        if (++tap == a.taps) tap = 0;
    }
    a.out[static_cast<std::size_t>(row) * a.channels + channel] = silu_value(sum);
    state.window[static_cast<std::size_t>(state.past % a.taps) * a.channels + channel] =
        a.x[static_cast<std::size_t>(row) * a.channels + channel];
}

__device__ float sum_four(const float* s, int lane) {
    return (s[lane] + s[64 + lane]) + (s[32 + lane] + s[96 + lane]);
}

__device__ __noinline__ void gdn(const MegaGdn& a, int task, float* scratch) {
    const int columns = (a.value_dim + 31) / 32;
    const int row = task / (a.heads * columns);
    const int head = task / columns % a.heads;
    const int column = task % columns * 32 + (threadIdx.x & 31);
    const int chunk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int key_head = head % a.key_heads;
    const int q_dim = a.key_heads * a.key_dim;
    const int channels = 2 * q_dim + a.heads * a.value_dim;
    const float* q = a.qkv + static_cast<std::size_t>(row) * channels + key_head * a.key_dim;
    const float* k = q + q_dim;
    const float* v = a.qkv + static_cast<std::size_t>(row) * channels + 2 * q_dim;
    float* state = a.states[row].recurrent +
        static_cast<std::size_t>(head) * a.key_dim * a.value_dim + column;
    // The prototype accepts key_dim=128: four chunks of 32 resident cells.
    float cells[32], keys[32];
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int index = chunk * 32 + i;
        cells[i] = column < a.value_dim ? state[static_cast<std::size_t>(index) * a.value_dim] : 0.0f;
        keys[i] = k[index];
        dot += cells[i] * keys[i];
    }
    scratch[threadIdx.x] = dot;
    __syncthreads();
    const float decay = expf(a.alpha[row * a.heads + head]);
    const float delta = column < a.value_dim
        ? (v[head * a.value_dim + column] - decay * sum_four(scratch, lane)) *
              a.beta[row * a.heads + head] : 0.0f;
    float value = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int index = chunk * 32 + i;
        const float cell = cells[i] * decay + keys[i] * delta;
        if (column < a.value_dim) state[static_cast<std::size_t>(index) * a.value_dim] = cell;
        value += cell * q[index];
    }
    scratch[kThreads + threadIdx.x] = value;
    __syncthreads();
    if (chunk == 0 && column < a.value_dim)
        a.out[(static_cast<std::size_t>(row) * a.heads + head) * a.value_dim + column] =
            sum_four(scratch + kThreads, lane) / sqrtf(static_cast<float>(a.key_dim));
}

__device__ void rope(const MegaRope& a, int task) {
    const int pairs = a.heads * (a.rot / 2);
    const int blocks = (pairs + kThreads - 1) / kThreads;
    const int row = task / blocks;
    const int index = task % blocks * kThreads + threadIdx.x;
    if (index >= pairs) return;
    const int head = index / (a.rot / 2), i = index % (a.rot / 2);
    float* x = a.x + (static_cast<std::size_t>(row) * a.heads + head) * a.width;
    const int table = a.states[row].past * (a.rot / 2) + i;
    const float low = x[i], high = x[i + a.rot / 2];
    x[i] = low * a.cos[table] - high * a.sin[table];
    x[i + a.rot / 2] = low * a.sin[table] + high * a.cos[table];
}

__device__ void cache(const MegaCache& a, int task) {
    const int blocks = (a.width + kThreads - 1) / kThreads;
    const int row = task / blocks;
    const int col = task % blocks * kThreads + threadIdx.x;
    if (col >= a.width) return;
    const auto& s = a.states[row];
    const std::size_t dst = static_cast<std::size_t>(s.past) * a.width + col;
    const std::size_t src = static_cast<std::size_t>(row) * a.width + col;
    s.k[dst] = a.k[src];
    s.v[dst] = a.v[src];
}

__device__ __noinline__ void attention(const MegaAttention& a, int task, float* scratch) {
    const int row = task / a.heads, head = task % a.heads;
    const int kv_head = head / (a.heads / a.kv_heads);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const auto& state = a.states[row];
    const float* q = a.q + (static_cast<std::size_t>(row) * a.heads + head) * a.width;
    float* scores = scratch + kAttentionTile * kMaxHead;
    float* scalars = scores + kAttentionTile;
    float acc[2] = {};
    if (threadIdx.x == 0) { scalars[0] = -CUDART_INF_F; scalars[1] = 0.0f; }
    __syncthreads();
    for (int first = 0; first <= state.past; first += kAttentionTile) {
        const int count = min(kAttentionTile, state.past + 1 - first);
        for (int i = threadIdx.x; i < count * a.width; i += kThreads) {
            const int key = first + i / a.width, d = i % a.width;
            scratch[i] = state.k[(static_cast<std::size_t>(key) * a.kv_heads + kv_head) * a.width + d];
        }
        __syncthreads();
        for (int key = warp; key < count; key += kWarps) {
            float dot = 0.0f;
            for (int d = lane; d < a.width; d += 32) dot += q[d] * scratch[key * a.width + d];
            dot = warp_sum(dot);
            if (lane == 0) scores[key] = dot / sqrtf(static_cast<float>(a.width));
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float maximum = scalars[0];
            for (int key = 0; key < count; ++key) maximum = fmaxf(maximum, scores[key]);
            const float rescale = expf(scalars[0] - maximum);
            float denominator = scalars[1] * rescale;
            for (int key = 0; key < count; ++key) {
                scores[key] = expf(scores[key] - maximum);
                denominator += scores[key];
            }
            scalars[0] = maximum;
            scalars[1] = denominator;
            scalars[2] = rescale;
        }
        __syncthreads();
        // All K readers have finished. The same tile now holds V.
        for (int i = threadIdx.x; i < count * a.width; i += kThreads) {
            const int key = first + i / a.width, d = i % a.width;
            scratch[i] = state.v[(static_cast<std::size_t>(key) * a.kv_heads + kv_head) * a.width + d];
        }
        __syncthreads();
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int d = threadIdx.x + part * kThreads;
            if (d < a.width) {
                acc[part] *= scalars[2];
                for (int key = 0; key < count; ++key) acc[part] += scores[key] * scratch[key * a.width + d];
            }
        }
        __syncthreads();
    }
    for (int part = 0; part < 2; ++part) {
        const int d = threadIdx.x + part * kThreads;
        if (d < a.width) {
            const std::size_t offset = (static_cast<std::size_t>(row) * a.heads + head) * a.width;
            const float gate = a.qg[2 * offset + a.width + d];
            a.out[offset + d] = (acc[part] / scalars[1]) * sigmoid_value(gate);
        }
    }
}

__device__ void argmax(const MegaArgmax& a, int row, float* scratch) {
    float value = -CUDART_INF_F;
    int index = 0x7fffffff;
    bool bad = false;
    for (int i = threadIdx.x; i < a.width; i += kThreads) {
        const float v = a.x[static_cast<std::size_t>(row) * a.width + i];
        bad = bad || !isfinite(v);
        if (v > value || (v == value && i < index)) { value = v; index = i; }
    }
    const int invalid = __syncthreads_or(bad);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float v = __shfl_down_sync(0xffffffffu, value, offset);
        const int i = __shfl_down_sync(0xffffffffu, index, offset);
        if (v > value || (v == value && i < index)) { value = v; index = i; }
    }
    if ((threadIdx.x & 31) == 0) {
        scratch[threadIdx.x >> 5] = value;
        reinterpret_cast<int*>(scratch + 32)[threadIdx.x >> 5] = index;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        value = scratch[0]; index = reinterpret_cast<int*>(scratch + 32)[0];
        for (int w = 1; w < kWarps; ++w) {
            const int i = reinterpret_cast<int*>(scratch + 32)[w];
            if (scratch[w] > value || (scratch[w] == value && i < index)) {
                value = scratch[w]; index = i;
            }
        }
        a.ids[row] = invalid ? -1 : index;
    }
}

#define MEGA_QUANT_DISPATCH(TYPE, FN, ARGS, TASK) \
    switch (TYPE) { \
        case kTypeF32: FN<FloatUnit>(ARGS, TASK); break; \
        case kTypeQ4_0: FN<Q4_0Block>(ARGS, TASK); break; \
        case kTypeQ4_1: FN<Q4_1Block>(ARGS, TASK); break; \
        case kTypeQ5_K: FN<Q5_KBlock>(ARGS, TASK); break; \
        case kTypeQ6_K: FN<Q6_KBlock>(ARGS, TASK); break; \
        case kTypeQ8_0: FN<Q8Unit>(ARGS, TASK); break; \
    }

// Linear picks the tile by weight type: the two q4 units run the int8 dp4a
// tile over the quantized activation plane, Q5_K uses the unit-decode scalar
// K-quant tile over the same plane, Q6_K uses it over the activation buffer,
// and the f32/Q8_0 rows keep the group-wise scalar tile.
#define MEGA_LINEAR_DISPATCH(TYPE, ARGS, TASK, STAGE) \
    switch (TYPE) { \
        case kTypeQ4_0: linear_dp4a_tile<Q4_0Block>(ARGS, TASK, STAGE); break; \
        case kTypeQ4_1: linear_dp4a_tile<Q4_1Block>(ARGS, TASK, STAGE); break; \
        case kTypeQ5_K: linear_kquant_tile<Q5_KBlock, true>(ARGS, TASK); break; \
        case kTypeQ6_K: linear_kquant_tile<Q6_KBlock, false>(ARGS, TASK); break; \
        case kTypeF32: linear_scalar_tile<FloatUnit, false>(ARGS, TASK); break; \
        case kTypeQ8_0: linear_scalar_tile<Q8Unit, false>(ARGS, TASK); break; \
    }

__global__ void __launch_bounds__(kThreads, 4) persistent_decode(const MegaInstruction* program, int count, bool reuse) {
    extern __shared__ float arena[];
    float* norm_scratch = arena;
    float* gdn_scratch = arena + (reuse ? 0 : kNormFloats);
    float* attention_scratch = arena + (reuse ? 0 : kNormFloats + kGdnFloats);
    // Linear stages its q4 weight chunks over the Attention region, which no
    // Linear instruction uses; 16-byte alignment is what cp.async.cg needs. The
    // arena starts past the 1024-byte static block, so its offsets stay 16-byte
    // aligned without masking; masking through uintptr_t would drop the shared
    // address space, and the dp4a operand loads would become generic LD.
    std::uint8_t* const staged = reinterpret_cast<std::uint8_t*>(attention_scratch);
    for (int pc = 0; pc < count; ++pc) {
        const auto& instruction = program[pc];
        for (int task = blockIdx.x; task < instruction.tasks; task += gridDim.x) {
            switch (instruction.op) {
                case MegaOp::Embedding:
                    MEGA_QUANT_DISPATCH(instruction.embedding.type, embed, instruction.embedding, task);
                    break;
                case MegaOp::Linear:
                    MEGA_LINEAR_DISPATCH(instruction.linear.type, instruction.linear, task,
                                         staged);
                    break;
                case MegaOp::Norm: norm(instruction.norm, task, norm_scratch); break;
                case MegaOp::Quantize: quantize(instruction.quantize, task); break;
                case MegaOp::Conv: conv(instruction.conv, task); break;
                case MegaOp::Gdn: gdn(instruction.gdn, task, gdn_scratch); break;
                case MegaOp::Rope: rope(instruction.rope, task); break;
                case MegaOp::Cache: cache(instruction.cache, task); break;
                case MegaOp::Attention: attention(instruction.attention, task, attention_scratch); break;
                case MegaOp::Argmax: argmax(instruction.argmax, task, norm_scratch); break;
            }
            __syncthreads();
        }
        cooperative_groups::this_grid().sync();
    }
}
#undef MEGA_QUANT_DISPATCH
#undef MEGA_LINEAR_DISPATCH
}  // namespace

int mega_linear_tasks(int batch, int out_dim) {
    const int tile = mega_linear_token_tile(batch);
    return (out_dim + kWarps - 1) / kWarps * ((batch + tile - 1) / tile);
}

int mega_linear_dp4a_tasks(int batch, int out_dim) {
    const int tile = mega_linear_dp4a_token_tile(batch);
    return (out_dim + kWarps - 1) / kWarps * ((batch + tile - 1) / tile);
}

int mega_quantize_tasks(int elements) {
    const int blocks = elements / static_cast<int>(kQ8_0BlockSize);
    return (blocks + kQuantizeUnitsPerTask - 1) / kQuantizeUnitsPerTask;
}

bool mega_supports_type(int type) { return quant_block_size(type) != 0; }

Status launch_megakernel(const MegaInstruction* program, int count,
                        MegaArena arena, MegaLaunchInfo* info) {
    if (info != nullptr) *info = {};
    if (program == nullptr || count <= 0) return Status::Error;
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess) return Status::Error;
    if (!prop.cooperativeLaunch) return Status::Unsupported;
    bool reuse = arena == MegaArena::Reuse;
    const std::size_t shared = (reuse ? kAttentionFloats : kSeparateFloats) * sizeof(float);
    int resident = 0;
    cudaFuncAttributes attributes{};
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, persistent_decode,
                                                     kThreads, shared) != cudaSuccess ||
        cudaFuncGetAttributes(&attributes, persistent_decode) != cudaSuccess || resident == 0)
        return Status::Error;
    const int blocks = prop.multiProcessorCount * resident;
    void* args[] = {&program, &count, &reuse};
    if (cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(persistent_decode),
                                   dim3(blocks), dim3(kThreads), args, shared, nullptr) != cudaSuccess)
        return Status::Error;
    if (info != nullptr)
        *info = {count, 1, blocks, kThreads, attributes.numRegs, resident, shared};
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
