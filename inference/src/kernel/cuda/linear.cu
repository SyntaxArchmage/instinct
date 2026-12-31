#include "linear.h"

#include "kernel/plan.h"
#include "kernel/quant.h"
#include "activation.cuh"
#include "epilogue.cuh"
#include "launch.cuh"
#include "q8_workspace.cuh"
#include "quant_units.cuh"
#include "reduction.cuh"

#if defined(INSTINCT_WITH_CROQTILE)
#include "kernel/croqtile/linear_arm.h"
#endif

#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace instinct::kernel::cuda {
namespace {
constexpr int kMaxGridY = 65535;
constexpr int kWarpRowsPerBlock = 8;
constexpr int kThreadsPerBlock = kWarpRowsPerBlock * 32;
// The Rows=4 Tokens=4 decode tile runs four-warp blocks (16 rows per block):
// the 5120-output grids double to 320 blocks and fill the four-block-per-SM
// 128-register slot count in one wave, with every warp's tile unchanged.
constexpr int kQ4TileWarps = 4;
// The four-warp width-8 Rows=4 narrow tile covers 16 rows per block (320
// blocks for the 5120-row outputs), so three blocks/SM is the grid's residency
// ceiling and its 168-register budget fits the two-deep unit loop.
constexpr int kBlocksPerSmNarrowFull = 3;

constexpr int kBlocksPerSm = 4;
// Decode tiles are weight-bandwidth bound and care more about occupancy than
// about activation reuse; both q4 dp4a kernels use the same register budget.
constexpr int kBlocksPerSmDecode = 5;
// The one-token dp4a decode tile walks its unit, activation and scale streams
// by pointer, so it fits the 40-register budget of six blocks per SM and its
// 640-block 5120-row grids stay in one wave. The fused GDN pair_narrow launch
// also pins this bound: its Q4_0 rows are the same decode body and its narrow
// F32 leg is rolled to fit the 42-register budget. The one-token Q6_K lm_head
// tile pins it too, keeping two units in flight to fit the same budget.
constexpr int kBlocksPerSmQ4Decode = 6;
// The fused gate/up tile walks its four row bases by pointer, so its loop fits
// the 42-register budget of six blocks per SM, one more than the single-row dp4a
// tiles it shares its launch geometry with.
constexpr int kBlocksPerSmGateUpDecode = 6;
// The width-4 sequential gate/up full tile needs one accumulator set per pass,
// so it fits the 80-register budget of three blocks per SM (24 warps/SM).
constexpr int kBlocksPerSmGateUpFull4 = 3;
// The fused GDN prologue pair tile runs four-warp blocks (16 rows per block at
// Rows=4) on 1120 blocks, 2.46 waves at four blocks/SM; halving the wide tile
// to Rows=2 cuts its live accumulators and weight packs enough for five blocks
// per SM (<=102 registers, 20 warps/SM), trading the partial wave for more
// resident warps.
constexpr int kPairTileRows = 2;
constexpr int kBlocksPerSmPairTile = 5;
// The width-8 fused GDN prologue pair tile runs Rows=4 in four-warp blocks
// (16 rows per block) at three blocks/SM, a 168-register budget.
constexpr int kBlocksPerSmWidePairTile = 3;
// The fused GDN prologue triple tile runs four-warp blocks at four blocks/SM
// (128-register budget), the same 16 resident warps per SM as the eight-warp
// two-block launch with twice the CTA granularity.
constexpr int kBlocksPerSmTripleTile = 4;
// The Q5_K multi-token decode tile (Tokens<=2) carries two weight iterations
// in flight, which fits the 42-register budget of six blocks per SM and puts
// its 640-block 5120-row grid in one wave; four iterations land on 64
// registers and four blocks per SM, 1.4 waves. The one-token tile fits the
// same six-block bound, Tokens=5..7 keep four blocks per SM, Tokens=4 carries
// four unit iterations in flight at three blocks per SM, and the width-8 tile
// carries two unit iterations in flight at three blocks per SM (an 80-register
// budget).
constexpr int kBlocksPerSmQ5kDecode = 6;
constexpr int kBlocksPerSmQ5kWide = 3;
constexpr int kBlocksPerSmQ5kWide4 = 3;
// Row-tiled prefill tiles need 128 registers; two blocks per SM is the most
// occupancy that fits.
constexpr int kBlocksPerSmRows = 2;
// Output rows per warp in the full prefill tile.
constexpr int kRowsPerWarp = 4;
constexpr int kUnitsPerWarp = 32 / kLinearLanesPerUnit;
// Prefill tile: 8 tokens per weight load halves weight traffic.
constexpr int kTokensPerWarp = 8;
// Remainders 1..7 each run one compile-time tile, so a weight row is read
// once instead of once per 2/1 tail. The tail switch assumes this width.
static_assert(kTokensPerWarp == 8, "tail widths assume an 8-token tile");
constexpr int kMaxSeqChunk = kMaxGridY * kTokensPerWarp;
// Units whose linear path runs the int8 dp4a kernels and therefore needs the
// q8 activation workspace.
template <typename Unit>
constexpr bool kQ8Dp4a = std::is_same_v<Unit, Q4_0Block> ||
                         std::is_same_v<Unit, Q4_1Block> ||
                         std::is_same_v<Unit, Q5_KBlock>;
// Units that run the row-tiled q4 dp4a kernel; Q5_K's kernel is fixed at one
// row, so its capability lives with the unit rather than this predicate.
template <typename Unit>
constexpr bool kQ4Dp4a = std::is_same_v<Unit, Q4_0Block> ||
                         std::is_same_v<Unit, Q4_1Block>;
static_assert(kTokensPerWarp <= F32Tile::kLaneMaxTokens, "tile exceeds lane path");
static_assert(kTokensPerWarp <= Q4_0Block::kLaneMaxTokens, "tile exceeds lane path");

__device__ __forceinline__ float dot8(const float4& wl, const float4& wh,
                                      const float4& al, const float4& ah) {
    return wl.x * al.x + wl.y * al.y + wl.z * al.z + wl.w * al.w +
           wh.x * ah.x + wh.y * ah.y + wh.z * ah.z + wh.w * ah.w;
}

// The exact four-word integer dot for one lane of a two-lane Q4_1 unit (also
// used with all-ones weight words for the lane's 16-value activation sum).
__device__ __forceinline__ int q4_wide_dp4a(int w0, int w1, int w2, int w3,
                                            int a0, int a1, int a2, int a3) {
    int dot = __dp4a(w0, a0, 0);
    dot = __dp4a(w1, a1, dot);
    dot = __dp4a(w2, a2, dot);
    dot = __dp4a(w3, a3, dot);
    return dot;
}

// One lane's 16 activation bytes of a two-lane Q4 unit arrive as one
// 16-byte-aligned int4 at q8 byte 16*half (q8_workspace.cuh: the lane-major
// block stores the two-lane unit's words contiguously, unit stride 32 bytes and
// row stride a multiple of 32). The four words are the two int2 loads' words in
// the same order.
__device__ __forceinline__ int4 q4_wide_activation(const int8_t* ptr) {
    return *reinterpret_cast<const int4*>(ptr);
}

// Accumulates one 32-element unit for a lane of the linear mapping: eight units
// per warp, kLinearLanesPerUnit lanes per unit. One activation load is shared by
// `Rows` output rows, so the x traffic is amortized over Rows times the FMAs;
// Rows=1 is the decode shape. `row_base` is output row `o`'s unit `unit_index`;
// `rows_left` is out_dim - o, and rows past the end repeat the last weight row
// (their sums are dropped by the epilogue, which keeps the loop fully unrolled
// and the row values in registers instead of spilling to the stack).
template <typename Unit, int Tokens, int Rows>
__device__ __forceinline__ void accumulate_rows(const std::uint8_t* row_base,
                                                std::size_t row_bytes, int rows_left,
                                                int unit_index, int lane_in_unit,
                                                const float* source, int in_dim,
                                                float (&sums)[Rows][Tokens]) {
    float4 low_values[Rows];
    float4 high_values[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int row = min(r, rows_left - 1);
        Unit::lane_values(row_base + static_cast<std::size_t>(row) * row_bytes +
                              static_cast<std::size_t>(unit_index) * Unit::kBytes,
                          lane_in_unit, low_values[r], high_values[r]);
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float* row = source + static_cast<std::size_t>(t) * in_dim;
        const float4 low = *reinterpret_cast<const float4*>(row);
        const float4 high = *reinterpret_cast<const float4*>(row + Unit::kSize / 2);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            sums[r][t] += dot8(low_values[r], high_values[r], low, high);
        }
    }
}

// Writes the epilogue for one warp's [Rows, Tokens] tile. Every lane calls it
// because the reduction is a shuffle reduction, and moving the totals off
// lane 0 matters: a lane-0 store runs Rows*Tokens serialized load -> epilogue
// -> store chains and pays a full sector request per 4 B store. The tile is
// reduce-scattered in registers instead: a power-of-two padded warp
// reduce-scatter (XOR offsets 16, 8, 4, 2, 1 in warp_sum's tree order) leaves
// lane v * (32 / kSlots) with value v = row + Rows * token, so the active lanes
// run the epilogue once with the store index a compile-time mapping and no
// shared staging row or sync. A full 32-value tile needs no padding and takes
// the same path; a one-value tile is the decode shape, where the reduction is
// a single warp_sum and only lane 0 stores.
__host__ __device__ constexpr int next_power_of_two(int value) {
    int result = 1;
    while (result < value) result <<= 1;
    return result;
}

template <int Rows, int Tokens, bool ReduceScatter = true,
          bool FullOut = false>
__device__ __forceinline__ void write_tile(float (&sums)[Rows][Tokens], int o,
                                           int first, int out_dim,
                                           EpilogueArgs epilogue, int lane, float* y) {
    constexpr int kValues = Rows * Tokens;
    static_assert(kValues >= 1 && kValues <= 32,
                  "a warp tile holds at most one value per lane");
    if constexpr (kValues == 1) {
        const float total = warp_sum(sums[0][0]);
        if (lane == 0 && o < out_dim) {
            const std::size_t index = static_cast<std::size_t>(first) * out_dim + o;
            store_epilogue(total, index, o, epilogue, y);
        }
    } else if constexpr (!ReduceScatter) {
        // The Q6_K multi-token lm_head tiles keep the shared staged row: the
        // one-row widths sit at their 48-register cap, where the in-register
        // reduce-scatter makes ptxas rematerialize the weight-lane decode
        // inside the accumulation loop, and the two/four-row tiles share this
        // epilogue across all rows.
        __shared__ float staged[kMaxWarps][kValues];
        const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float total = warp_sum(sums[r][t]);
                if (lane == 0) staged[warp][r + Rows * t] = total;
            }
        }
        __syncwarp();
        if (lane < kValues) {
            const int row = o + lane % Rows;
            if (FullOut || row < out_dim) {
                const std::size_t index =
                    static_cast<std::size_t>(first + lane / Rows) * out_dim + row;
                store_epilogue(staged[warp][lane], index, row, epilogue, y);
            }
        }
    } else {
        constexpr int kSlots = next_power_of_two(kValues);
        constexpr int kLaneStride = 32 / kSlots;
        const auto store_reduced = [&](const float total) {
            if ((lane & (kLaneStride - 1)) == 0) {
                const int value = lane / kLaneStride;
                if (value < kValues) {
                    const int row = o + value % Rows;
                    if (FullOut || row < out_dim) {
                        const std::size_t index =
                            static_cast<std::size_t>(first + value / Rows) *
                                out_dim +
                            row;
                        store_epilogue(total, index, row, epilogue, y);
                    }
                }
            }
        };
        if constexpr (Rows == 1 && Tokens == kSlots) {
            // A one-row power-of-two tile already holds its values contiguous
            // in sums[0], so reduce it in place instead of holding a second
            // array live across the shuffles (the Q6_K lm_head tile sits at
            // its 48-register cap and cannot afford the copy).
            warp_reduce_scatter_values<Tokens>(sums[0], static_cast<unsigned>(lane));
            store_reduced(sums[0][0]);
        } else {
            float values[kSlots] = {};
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
#pragma unroll
                for (int t = 0; t < Tokens; ++t) values[r + Rows * t] = sums[r][t];
            }
            warp_reduce_scatter_values<kSlots>(values,
                                               static_cast<unsigned>(lane));
            store_reduced(values[0]);
        }
    }
}

// Tile/row mapping shared by the warp kernels: warp `warp` of the block owns
// output rows [o, o + Rows) for tokens [first, first + Tokens). Lanes of a unit
// are `LanesPerUnit` adjacent lanes (two for the Q4_1 tiles, four otherwise),
// so each warp covers 32 / LanesPerUnit units.
template <int Rows, int Tokens>
struct WarpTile {
    int lane;
    int lane_in_unit;
    int unit_slot;
    int o;
    int first;
};

template <int Rows, int Tokens, int LanesPerUnit = kLinearLanesPerUnit,
          int CtaWarps = 0>
__device__ __forceinline__ WarpTile<Rows, Tokens> warp_tile() {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps =
        CtaWarps != 0 ? CtaWarps : static_cast<int>(blockDim.x) >> 5;
    return {lane, lane % LanesPerUnit, lane / LanesPerUnit,
            (static_cast<int>(blockIdx.x) * warps + warp) * Rows,
            static_cast<int>(blockIdx.y) * Tokens};
}

// The q4 dp4a path: activations are quantized per 32-element block to int8 with
// one float scale per block; the weight nibbles become int8 in registers, so the
// inner loop is two dp4a per output row per token instead of eight
// dequantize+FMA steps. Q4_0 packs them signed (q - 8) and the dot is the whole
// product; Q4_1 keeps them unsigned and pays the per-block min term.
// Numerics differ from the f32 path by the activation quantization step
// (<= block_max / 254 per element); the tests pin a tolerance instead of
// bitwise equality.
__device__ __forceinline__ int pack_q8_quad(const float4& values, float inv) {
    const int q0 = q8_value(values.x, inv) & 0xFF;
    const int q1 = q8_value(values.y, inv) & 0xFF;
    const int q2 = q8_value(values.z, inv) & 0xFF;
    const int q3 = q8_value(values.w, inv) & 0xFF;
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// Fallback quantizer for block counts that do not divide into whole eight-lane
// groups: one thread per 32-element block, vectorized on both sides (a block is
// eight float4 loads and two int4 stores), so a warp touches contiguous
// 128-byte spans instead of 32 scattered sectors. The stores carry the
// lane-major word order the dp4a tiles read (q8_workspace.cuh): groups 0, 4, 1,
// 5 and then 2, 6, 3, 7, which keeps both stores full-width. A non-null `terms`
// also fills the block's min-term entry from the words this thread stores, so
// the one-token Q5_K tile can fetch the block sum instead of recomputing it in
// every output row's warp.
constexpr int kQuantizeThreads = 64;

__global__ void quantize_q8_kernel(const float* __restrict__ x, int blocks,
                                   int8_t* __restrict__ q, float* __restrict__ scales,
                                   float2* __restrict__ terms) {
    chain_wait();
    const int block = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
    if (block >= blocks) return;
    const float4* src = reinterpret_cast<const float4*>(
        x + static_cast<std::size_t>(block) * kQ8BlockValues);
    float4 values[kQ8BlockValues / 4];
    float max_abs = 0.0f;
#pragma unroll
    for (int i = 0; i < kQ8BlockValues / 4; ++i) {
        values[i] = src[i];
        max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(values[i].x), fabsf(values[i].y)),
                                       fmaxf(fabsf(values[i].z), fabsf(values[i].w))));
    }
    const float scale = q8_scale(max_abs);
    const float inv = q8_inv_scale(scale);
    const int p0 = pack_q8_quad(values[0], inv);
    const int p1 = pack_q8_quad(values[1], inv);
    const int p2 = pack_q8_quad(values[2], inv);
    const int p3 = pack_q8_quad(values[3], inv);
    const int p4 = pack_q8_quad(values[4], inv);
    const int p5 = pack_q8_quad(values[5], inv);
    const int p6 = pack_q8_quad(values[6], inv);
    const int p7 = pack_q8_quad(values[7], inv);
    int4* dst = reinterpret_cast<int4*>(
        q + static_cast<std::size_t>(block) * kQ8BlockValues);
    dst[0] = make_int4(p0, p4, p1, p5);
    dst[1] = make_int4(p2, p6, p3, p7);
    scales[block] = scale;
    chain_trigger();
    if (terms == nullptr) return;
    // The same exact integer sum the standalone pass derives, and a copy of the
    // scale the dot term already multiplies by.
    const int ones = 0x01010101;
    const int sum = __dp4a(p0, ones, __dp4a(p1, ones, 0)) +
                    __dp4a(p2, ones, __dp4a(p3, ones, 0)) +
                    __dp4a(p4, ones, __dp4a(p5, ones, 0)) +
                    __dp4a(p6, ones, __dp4a(p7, ones, 0));
    terms[block] = make_float2(scale, static_cast<float>(sum));
}

// The deployed quantizer: each 32-value block is one eight-lane group, the same
// mapping the fused RMS producer uses (rms_norm.cu's write_normalized_unit), so
// one float4 load per lane covers the block, the block max is a three-step
// width-8 fmax tree, and every lane stores one packed int word at its
// lane-major offset while lane 0 writes the scale. One thread per block leaves
// a decode token's blocks on 3-9 SMs; this launch covers eight blocks per
// 64-thread block (20/24/68 blocks for the deployed 5120/6144/17408 rows), so
// the same bytes ride the launch floor instead. The min-term entry is the exact
// eight-lane sum of the words just stored, byte for byte the one-thread
// kernel's entry. Block counts that do not fill whole groups keep that kernel.
constexpr int kQuantizeSpreadLanes = 8;
constexpr int kQuantizeUnitsPerBlock = kQuantizeThreads / kQuantizeSpreadLanes;

__global__ void quantize_q8_spread_kernel(const float* __restrict__ x,
                                          int8_t* __restrict__ q,
                                          float* __restrict__ scales,
                                          float2* __restrict__ terms) {
    chain_wait();
    const int unit = static_cast<int>(blockIdx.x) * kQuantizeUnitsPerBlock +
                     static_cast<int>(threadIdx.x) / kQuantizeSpreadLanes;
    const int lane_in_block = static_cast<int>(threadIdx.x) % kQuantizeSpreadLanes;
    const float4 values = *reinterpret_cast<const float4*>(
        x + static_cast<std::size_t>(unit) * kQ8BlockValues +
        lane_in_block * (kQ8BlockValues / kQuantizeSpreadLanes));
    // Seeded at zero like the one-thread kernel: fmaxf drops NaN, so an
    // all-NaN block keeps that kernel's scale-0 result instead of a NaN scale
    // the dp4a dots would spread over the whole row.
    float max_abs = 0.0f;
    max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                                   fmaxf(fabsf(values.z), fabsf(values.w))));
#pragma unroll
    for (int offset = kQuantizeSpreadLanes / 2; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, offset,
                                                 kQuantizeSpreadLanes));
    }
    const float scale = q8_scale(max_abs);
    const int packed = pack_q8_quad(values, q8_inv_scale(scale));
    *reinterpret_cast<int*>(q + static_cast<std::size_t>(unit) * kQ8BlockValues +
                            q8_group_offset(lane_in_block)) = packed;
    if (lane_in_block == 0) scales[unit] = scale;
    chain_trigger();
    if (terms == nullptr) return;
    int sum = __dp4a(packed, 0x01010101, 0);
#pragma unroll
    for (int offset = kQuantizeSpreadLanes / 2; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset, kQuantizeSpreadLanes);
    }
    if (lane_in_block == 0) {
        terms[unit] = make_float2(scale, static_cast<float>(sum));
    }
}

// One thread per 32-value block of the q8 workspace: the block's activation sum
// for the Q5_K min term, in .y, next to a copy of the block's q8 scale in .x.
// A multi-token tile would otherwise recompute that integer in every output
// row's warp (two dp4a per lane span), and it loads the scale for the dot term
// anyway, so one 8-byte load per (token, block) replaces a scale load plus the
// two dp4a the sum costs. The one-token width has the quantizer fill the same
// entry instead; the sum is exact in f32 (|sum| <= 127 * 32) either way.
constexpr int kMinTermThreads = 64;

__global__ void q5k_min_terms_kernel(const int8_t* __restrict__ xq,
                                     const float* __restrict__ xscale, int blocks,
                                     float2* __restrict__ terms) {
    chain_wait();
    const int block = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                      static_cast<int>(threadIdx.x);
    if (block >= blocks) return;
    // The block is four lane-major spans of eight int8, so two int4 loads cover
    // it and the four span sums add up to the block sum.
    const int4* spans = reinterpret_cast<const int4*>(
        xq + static_cast<std::size_t>(block) * kQ8BlockValues);
    const int4 low = spans[0];
    const int4 high = spans[1];
    const int ones = 0x01010101;
    const int sum = __dp4a(low.x, ones, __dp4a(low.y, ones, 0)) +
                    __dp4a(low.z, ones, __dp4a(low.w, ones, 0)) +
                    __dp4a(high.x, ones, __dp4a(high.y, ones, 0)) +
                    __dp4a(high.z, ones, __dp4a(high.w, ones, 0));
    terms[block] = make_float2(xscale[block], static_cast<float>(sum));
    chain_trigger();
}

// One-token decode row of the dp4a tile: one warp owns output row `tile.o`
// and advances the weight unit, activation and scale streams by pointer instead
// of re-deriving each unit's address from the generic tile's row arrays. The
// unit order, dp4a pair order and FMA sequence are the generic tile's, so the
// result stays bitwise with the Rows/Tokens tile and the fused launches.
template <typename Unit>
__device__ __forceinline__ void dp4a_decode_row(
    const std::uint8_t* __restrict__ weight, const int8_t* __restrict__ xq,
    const float* __restrict__ xscale, int out_dim, int in_dim,
    EpilogueArgs epilogue, float* __restrict__ y) {
    constexpr int kLanes = unit_lanes_per_unit<Unit>();
    constexpr int kUnits = unit_units_per_warp<Unit>();
    const WarpTile<1, 1> tile = warp_tile<1, 1, kLanes>();
    if (tile.o >= out_dim) return;
    const int units = in_dim / Unit::kSize;
    const std::size_t row_bytes =
        static_cast<std::size_t>(units) * Unit::kBytes;
    const int first_unit = tile.unit_slot;
    const std::uint8_t* unit =
        weight + static_cast<std::size_t>(tile.o) * row_bytes +
        static_cast<std::size_t>(first_unit) * Unit::kBytes;
    const int q8_offset =
        kQ4Dp4a<Unit> ? q8_lane_offset(2 * tile.lane_in_unit)
                      : q8_lane_offset(tile.lane_in_unit);
    const int8_t* act_ptr =
        xq + static_cast<std::size_t>(tile.first) * in_dim +
        static_cast<std::size_t>(first_unit) * Unit::kSize + q8_offset;
    const float* act_scale =
        xscale + static_cast<std::size_t>(tile.first) * units + first_unit;
    float sum = 0.0f;
    for (int remaining = units - first_unit; remaining > 0;
         remaining -= kUnits) {
        if constexpr (kQ4Dp4a<Unit>) {
            int w0;
            int w1;
            int w2;
            int w3;
            float weight_scale;
            float weight_min = 0.0f;
            if constexpr (Unit::kDp4aMin) {
                Q4_1Block::lane_int8_min_wide(unit, tile.lane_in_unit, w0, w1,
                                              w2, w3, weight_scale, weight_min);
            } else {
                Q4_0Block::lane_int8_wide(unit, tile.lane_in_unit, w0, w1, w2,
                                          w3, weight_scale);
            }
            // The lane's 16 activation bytes arrive as one aligned int4 at q8
            // byte 16*half (q8_workspace.cuh).
            const int4 act = q4_wide_activation(act_ptr);
            const float scale = *act_scale;
            const int dot =
                q4_wide_dp4a(w0, w1, w2, w3, act.x, act.y, act.z, act.w);
            if constexpr (Unit::kDp4aMin) {
                const int lane_sum = q4_wide_dp4a(
                    0x01010101, 0x01010101, 0x01010101, 0x01010101, act.x,
                    act.y, act.z, act.w);
                sum = fmaf(static_cast<float>(dot) * weight_scale +
                               static_cast<float>(lane_sum) * weight_min,
                           scale, sum);
            } else {
                sum = fmaf(static_cast<float>(dot), weight_scale * scale, sum);
            }
        } else {
            int packed_low;
            int packed_high;
            float weight_scale;
            float weight_min;
            if constexpr (Unit::kDp4aMin) {
                Unit::lane_int8_min(unit, tile.lane_in_unit, packed_low,
                                    packed_high, weight_scale, weight_min);
            } else {
                Unit::lane_int8(unit, tile.lane_in_unit, packed_low,
                                packed_high);
                weight_scale = load_f16(unit);
            }
            // Both of the lane's activation words arrive as one load; the
            // workspace stores them adjacent (q8_workspace.cuh).
            const int2 act = *reinterpret_cast<const int2*>(act_ptr);
            const float scale = *act_scale;
            int lane_sum = 0;
            if constexpr (Unit::kDp4aMin) {
                lane_sum = __dp4a(act.x, 0x01010101,
                                  __dp4a(act.y, 0x01010101, 0));
            }
            const int dot = __dp4a(packed_low, act.x,
                                   __dp4a(packed_high, act.y, 0));
            if constexpr (Unit::kDp4aMin) {
                sum = fmaf(static_cast<float>(dot) * weight_scale +
                               static_cast<float>(lane_sum) * weight_min,
                           scale, sum);
            } else {
                sum = fmaf(static_cast<float>(dot), weight_scale * scale, sum);
            }
        }
        unit += kUnits * Unit::kBytes;
        act_ptr += kUnits * Unit::kSize;
        act_scale += kUnits;
    }
    float sums[1][1] = {{sum}};
    write_tile<1, 1>(sums, tile.o, tile.first, out_dim, epilogue, tile.lane, y);
}

// The dp4a tile both q4 units share. Same tile/row mapping as
// linear_warp_kernel; `xq`/`xscale` cover the whole chunk (token row major,
// in_dim/32 scales per token row). One block's share of the output tile is
// factored out so the single-matrix kernel, the paired kernel and the fused
// arms kernel run the same arithmetic and cannot drift. The unit supplies the
// lane's weight pack: signed for Q4_0 (w = d * (q - 8), the dot is the product)
// or unsigned plus the block's (d, m) for Q4_1 (w = d * q + m, so the tile adds
// m * sum(a), the same int8 activation summed against ones).
template <typename Unit, int Tokens, int Rows, int UnitUnroll = 2,
          bool WalkRowPointers = false, int StaticInDim = 0,
          int StaticOutDim = 0, bool FullOut = false>
__device__ __forceinline__ void dp4a_tile_generic_tile(
    const std::uint8_t* __restrict__ weight, const int8_t* __restrict__ xq,
    const float* __restrict__ xscale, int out_dim_arg, int in_dim,
    EpilogueArgs epilogue, float* __restrict__ y,
    const WarpTile<Rows, Tokens>& tile) {
    // A non-zero StaticOutDim folds the deployed output width into the row
    // clamps, early return and store guard while keeping the signature intact.
    const int out_dim = StaticOutDim != 0 ? StaticOutDim : out_dim_arg;
    if (!FullOut && tile.o >= out_dim) return;
    constexpr int kUnits = unit_units_per_warp<Unit>();
    // A non-zero StaticInDim folds the hidden width into the unit count, row
    // bytes, activation token stride and scale stride.
    const int width = StaticInDim != 0 ? StaticInDim : in_dim;
    const int units = width / Unit::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(units) * Unit::kBytes;

    float sums[Rows][Tokens] = {};
    const std::uint8_t* row_base =
        weight + static_cast<std::size_t>(tile.o) * row_bytes;
    // The clamped row of each row step does not move with the unit index.
    std::size_t row_offset[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        row_offset[r] = FullOut
            ? static_cast<std::size_t>(r) * row_bytes
            : static_cast<std::size_t>(min(r, out_dim - 1 - tile.o)) * row_bytes;
    }
    const std::uint8_t* row_ptr[Rows];
    if constexpr (WalkRowPointers) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            row_ptr[r] =
                row_base + row_offset[r] +
                static_cast<std::size_t>(tile.unit_slot) * Unit::kBytes;
        }
    }
    // One unit iteration of the tile. Kept separate so the full tile can ask the
    // compiler for a two-deep unit loop while the decode tile is left to the
    // unroller it already chooses; pinning the decode tile to one iteration
    // costs it a fifth of its bandwidth.
    const auto accumulate_unit = [&](int unit_index) {
        if constexpr (kQ4Dp4a<Unit>) {
            int w[Rows][4];
            float weight_scale[Rows];
            float weight_min[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const std::uint8_t* unit;
                if constexpr (WalkRowPointers) {
                    unit = row_ptr[r];
                } else {
                    unit = row_base + row_offset[r] +
                           static_cast<std::size_t>(unit_index) * Unit::kBytes;
                }
                if constexpr (Unit::kDp4aMin) {
                    Q4_1Block::lane_int8_min_wide(
                        unit, tile.lane_in_unit, w[r][0], w[r][1], w[r][2],
                        w[r][3], weight_scale[r], weight_min[r]);
                } else {
                    Q4_0Block::lane_int8_wide(unit, tile.lane_in_unit, w[r][0],
                                              w[r][1], w[r][2], w[r][3],
                                              weight_scale[r]);
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const std::size_t base =
                    static_cast<std::size_t>(tile.first + t) * width +
                    static_cast<std::size_t>(unit_index) * Unit::kSize +
                    q8_lane_offset(2 * tile.lane_in_unit);
                // The lane's 16 activation bytes arrive as one aligned int4 at
                // q8 byte 16*half (q8_workspace.cuh).
                const int4 act = q4_wide_activation(xq + base);
                const float act_scale =
                    xscale[static_cast<std::size_t>(tile.first + t) * units +
                           unit_index];
                // The min term needs this lane's activation sum, and it does
                // not depend on the output row, so it is one dp4a chain per
                // (unit, token) amortized over Rows.
                int lane_sum = 0;
                if constexpr (Unit::kDp4aMin) {
                    lane_sum = q4_wide_dp4a(
                        0x01010101, 0x01010101, 0x01010101, 0x01010101, act.x,
                        act.y, act.z, act.w);
                }
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const int dot = q4_wide_dp4a(w[r][0], w[r][1], w[r][2],
                                                 w[r][3], act.x, act.y, act.z,
                                                 act.w);
                    if constexpr (Unit::kDp4aMin) {
                        sums[r][t] = fmaf(
                            static_cast<float>(dot) * weight_scale[r] +
                                static_cast<float>(lane_sum) * weight_min[r],
                            act_scale, sums[r][t]);
                    } else {
                        sums[r][t] = fmaf(static_cast<float>(dot),
                                          weight_scale[r] * act_scale,
                                          sums[r][t]);
                    }
                }
            }
        } else {
            int packed_low[Rows];
            int packed_high[Rows];
            float weight_scale[Rows];
            float weight_min[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const std::uint8_t* unit;
                if constexpr (WalkRowPointers) {
                    unit = row_ptr[r];
                } else {
                    unit = row_base + row_offset[r] +
                           static_cast<std::size_t>(unit_index) * Unit::kBytes;
                }
                if constexpr (Unit::kDp4aMin) {
                    Unit::lane_int8_min(unit, tile.lane_in_unit, packed_low[r],
                                        packed_high[r], weight_scale[r],
                                        weight_min[r]);
                } else {
                    Unit::lane_int8(unit, tile.lane_in_unit, packed_low[r],
                                    packed_high[r]);
                    weight_scale[r] = load_f16(unit);
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const std::size_t base =
                    static_cast<std::size_t>(tile.first + t) * width +
                    static_cast<std::size_t>(unit_index) * Unit::kSize +
                    q8_lane_offset(tile.lane_in_unit);
                // Both of the lane's activation words arrive as one load; the
                // workspace stores them adjacent (q8_workspace.cuh).
                const int2 act = *reinterpret_cast<const int2*>(xq + base);
                const float act_scale =
                    xscale[static_cast<std::size_t>(tile.first + t) * units +
                           unit_index];
                // The min term needs this lane's activation sum, and it does
                // not depend on the output row, so it is one dp4a pair per
                // (unit, token) amortized over Rows.
                int lane_sum = 0;
                if constexpr (Unit::kDp4aMin) {
                    lane_sum = __dp4a(act.x, 0x01010101,
                                      __dp4a(act.y, 0x01010101, 0));
                }
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const int dot = __dp4a(packed_low[r], act.x,
                                           __dp4a(packed_high[r], act.y, 0));
                    if constexpr (Unit::kDp4aMin) {
                        sums[r][t] = fmaf(
                            static_cast<float>(dot) * weight_scale[r] +
                                static_cast<float>(lane_sum) * weight_min[r],
                            act_scale, sums[r][t]);
                    } else {
                        sums[r][t] = fmaf(static_cast<float>(dot),
                                          weight_scale[r] * act_scale,
                                          sums[r][t]);
                    }
                }
            }
        }
        if constexpr (WalkRowPointers) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                row_ptr[r] += kUnits * Unit::kBytes;
            }
        }
    };
    if constexpr (UnitUnroll == 4) {
        // The narrow Rows=3 width-2 tile runs four unit iterations in flight:
        // the extra weight and activation loads cover the latency of the row's
        // unit chain at the same two-block launch bound.
#pragma unroll 4
        for (int unit_index = tile.unit_slot; unit_index < units;
             unit_index += kUnits) {
            accumulate_unit(unit_index);
        }
    } else if constexpr (UnitUnroll == 1) {
        // The narrow width-8 tile is over-unrolled at two deep under its
        // 168-register three-block bound; rolling the unit loop to one releases
        // registers and speeds both Q4 units.
#pragma unroll 1
        for (int unit_index = tile.unit_slot; unit_index < units;
             unit_index += kUnits) {
            accumulate_unit(unit_index);
        }
    } else if constexpr (Rows > 1) {
        // The full tile is the tile that lacks memory-level parallelism, so it
        // runs two unit iterations deep: the second iteration's weight and
        // activation loads issue while the first one's dp4a chain is still in
        // flight. The registers that fit under the two-block launch bound are
        // exactly what one extra iteration in flight needs.
#pragma unroll 2
        for (int unit_index = tile.unit_slot; unit_index < units;
             unit_index += kUnits) {
            accumulate_unit(unit_index);
        }
    } else {
        for (int unit_index = tile.unit_slot; unit_index < units;
             unit_index += kUnits) {
            accumulate_unit(unit_index);
        }
    }
    write_tile<Rows, Tokens, true, FullOut>(sums, tile.o, tile.first, out_dim,
                                            epilogue, tile.lane, y);
}

template <typename Unit, int Tokens, int Rows, int UnitUnroll = 2,
          bool WalkRowPointers = false, int StaticInDim = 0,
          int StaticOutDim = 0>
__device__ __forceinline__ void dp4a_tile_generic(
    const std::uint8_t* __restrict__ weight, const int8_t* __restrict__ xq,
    const float* __restrict__ xscale, int out_dim, int in_dim,
    EpilogueArgs epilogue, float* __restrict__ y) {
    constexpr int kLanes = unit_lanes_per_unit<Unit>();
    dp4a_tile_generic_tile<Unit, Tokens, Rows, UnitUnroll, WalkRowPointers,
                           StaticInDim, StaticOutDim>(
        weight, xq, xscale, out_dim, in_dim, epilogue, y,
        warp_tile<Rows, Tokens, kLanes>());
}

template <typename Unit, int Tokens, int Rows, int UnitUnroll = 2,
          bool WalkRowPointers = false, int StaticInDim = 0,
          int StaticOutDim = 0>
__device__ __forceinline__ void dp4a_tile(const std::uint8_t* __restrict__ weight,
                                          const int8_t* __restrict__ xq,
                                          const float* __restrict__ xscale,
                                          int out_dim, int in_dim,
                                          EpilogueArgs epilogue, float* __restrict__ y) {
    if constexpr (Rows == 1 && Tokens == 1) {
        dp4a_decode_row<Unit>(weight, xq, xscale, out_dim, in_dim, epilogue, y);
    } else {
        dp4a_tile_generic<Unit, Tokens, Rows, UnitUnroll, WalkRowPointers,
                          StaticInDim, StaticOutDim>(
            weight, xq, xscale, out_dim, in_dim, epilogue, y);
    }
}

template <typename Unit, int Tokens, int Rows,
          int CtaWarps = kWarpRowsPerBlock,
          int MinBlocks =
              (Rows == 1 && Tokens == 1
                   ? kBlocksPerSmQ4Decode
                   : (Rows == 1
                          ? ((std::is_same_v<Unit, Q4_1Block> &&
                              Tokens == kTokensPerWarp)
                                 ? 4
                                 : kBlocksPerSmDecode)
                          : kBlocksPerSmRows)),
          int UnitUnroll = 2, bool WalkRowPointers = false,
          int StaticInDim = 0, int StaticOutDim = 0>
__global__ void __launch_bounds__(CtaWarps * 32, MinBlocks)
    linear_q4_dp4a_kernel(const std::uint8_t* __restrict__ weight,
                          const int8_t* __restrict__ xq,
                          const float* __restrict__ xscale, int out_dim, int in_dim,
                          EpilogueArgs epilogue, float* y) {
    chain_wait();
    if constexpr (Tokens == kTokensPerWarp && Rows == kRowsPerWarp) {
        // Full prefill tile: the launch grid is transposed so the eight-token
        // tiles of one row block are consecutive block IDs and share that row
        // block in L2.
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int warps = static_cast<int>(blockDim.x) >> 5;
        constexpr int kLanes = unit_lanes_per_unit<Unit>();
        const WarpTile<Rows, Tokens> tile{
            lane, lane % kLanes, lane / kLanes,
            (static_cast<int>(blockIdx.y) * warps + warp) * Rows,
            static_cast<int>(blockIdx.x) * Tokens};
        dp4a_tile_generic_tile<Unit, Tokens, Rows, UnitUnroll,
                               WalkRowPointers, StaticInDim, StaticOutDim>(
            weight, xq, xscale, out_dim, in_dim, epilogue, y, tile);
    } else {
        dp4a_tile<Unit, Tokens, Rows, UnitUnroll, WalkRowPointers,
                  StaticInDim, StaticOutDim>(
            weight, xq, xscale, out_dim, in_dim, epilogue, y);
    }
    chain_trigger();
}

// Two plain Q4_0 matrices of one shape over a shared q8 activation: blockIdx.z
// picks the (weight, output) arm and both run the identical tile body, so each
// output is bitwise with its single-matrix kernel. The full prefill pair
// (Tokens=8, in_dim 5120) runs the static-width row-walking four-warp Rows=2
// configuration at a five-block bound; all other pair launches keep the generic
// template defaults.
template <int Tokens, int Rows,
          int CtaWarps = kWarpRowsPerBlock,
          int MinBlocks = (Rows == 1 ? kBlocksPerSmDecode : kBlocksPerSmRows),
          bool WalkRowPointers = false, int StaticInDim = 0>
__global__ void __launch_bounds__(CtaWarps * 32, MinBlocks)
    linear_q4_dp4a_pair_kernel(const std::uint8_t* __restrict__ weight0,
                               const std::uint8_t* __restrict__ weight1,
                               const int8_t* __restrict__ xq,
                               const float* __restrict__ xscale, int out_dim,
                               int in_dim, float* __restrict__ y0,
                               float* __restrict__ y1) {
    chain_wait();
    const bool second = blockIdx.z != 0;
    if constexpr (WalkRowPointers || StaticInDim != 0) {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        const int warps = static_cast<int>(blockDim.x) >> 5;
        constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
        const WarpTile<Rows, Tokens> tile{
            lane, lane % kLanes, lane / kLanes,
            (static_cast<int>(blockIdx.x) * warps + warp) * Rows,
            static_cast<int>(blockIdx.y) * Tokens};
        dp4a_tile_generic_tile<Q4_0Block, Tokens, Rows, 2, WalkRowPointers,
                               StaticInDim>(
            second ? weight1 : weight0, xq, xscale, out_dim, in_dim, {},
            second ? y1 : y0, tile);
    } else {
        dp4a_tile<Q4_0Block, Tokens, Rows>(second ? weight1 : weight0, xq,
                                           xscale, out_dim, in_dim, {},
                                           second ? y1 : y0);
    }
    chain_trigger();
}

// The sm_86 Q4_0 prefill tile on the int8 tensor pipe: two
// mma.sync.m16n8k32 s8 instructions per 32-value unit and per 16-row group
// cover 32 output rows x 32 tokens per warp. The unit's Q4_0 nibbles become
// signed int8 in the A fragment, the q8 workspace supplies the B fragment
// directly, and the per-32-block weight and activation scales multiply each
// int32 dot in registers before the f32 accumulate (no shared round trip).
// The fragment layout was probed on sm_86 (08 section 10(c)): with
// g = lane >> 2 and t = lane & 3, A carries rows g and g + 8 at k = 4t and
// 16 + 4t, B carries column g at the same k spans, and C carries rows g,
// g + 8 at columns 2t and 2t + 1. The second 16-row group reuses the same
// four B halves and activation scales, so one weight block load feeds four
// m16n8 tiles: the weight sector stream per token is halved against the
// 16-token tile.
constexpr int kMmaRows = 32;
constexpr int kMmaTokens = 32;
constexpr int kMmaWarps = 2;
// Both warps of a block own the same 32 output rows and split the token
// axis (warp w owns tokens blockIdx.x * kMmaBlockTokens + w * kMmaTokens +
// [0, kMmaTokens)), so one shared 32-row weight chunk serves 64 tokens
// instead of 32 and the weight cp.async stream is halved per token.
constexpr int kMmaRowsPerBlock = kMmaRows;
constexpr int kMmaBlockTokens = kMmaTokens * kMmaWarps;
constexpr int kBlocksPerSmMma = 6;
constexpr int kMaxMmaSeq = kMaxGridY * kMmaBlockTokens;
// K-chunk staging granularity: 16 Q4_0 units (512 values) of the block's 32
// weight rows, 288 bytes per row (16 blocks x 18 bytes), copied by both warps
// with coalesced 16-byte loads into one block-level shared tile (9216 B) and
// read back from shared for the mma loop. The weight scale stays folded into
// the f32 accumulator in registers; the staging only changes where the qs
// bytes come from within a unit.
constexpr int kMmaChunkUnits = 16;
constexpr int kMmaChunkRowBytes = kMmaChunkUnits * Q4_0Block::kBytes;
constexpr int kMmaChunkSegments = kMmaChunkRowBytes / 16;
static_assert(kMmaChunkRowBytes % 16 == 0,
              "a staged row span must be whole 16-byte segments");

__device__ __forceinline__ void mma_m16n8k32_s8(int& d0, int& d1, int& d2,
                                                int& d3, int a0, int a1, int a2,
                                                int a3, int b0, int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0),
          "r"(0), "r"(0));
#else
    // The arm only dispatches on sm_86 devices; pre-Ampere targets never run
    // this kernel.
    d0 = 0;
    d1 = 0;
    d2 = 0;
    d3 = 0;
#endif
}

// One 16-row group's unit: loads the row pair and returns the packed A
// fragments. The lane's 4-byte qs span sits at byte 2 + 4t of the 18-byte
// block, so a block starting at a 4-byte-aligned address loads as one word
// and the unaligned parity keeps load_q4_span's 16-bit pair. The same helper
// serves the global fallback path and the staged shared tile.
__device__ __forceinline__ void mma_load_a(const std::uint8_t* blk0,
                                           const std::uint8_t* blk1, int t,
                                           bool aligned, int& a0, int& a1,
                                           int& a2, int& a3, float& dw0,
                                           float& dw1) {
    std::uint32_t qs0;
    std::uint32_t qs1;
    if (aligned) {
        qs0 = *reinterpret_cast<const std::uint32_t*>(blk0 + 2 + 4 * t);
        qs1 = *reinterpret_cast<const std::uint32_t*>(blk1 + 2 + 4 * t);
    } else {
        qs0 = load_q4_span(blk0 + 2 + 4 * t);
        qs1 = load_q4_span(blk1 + 2 + 4 * t);
    }
    dw0 = load_f16(blk0);
    dw1 = load_f16(blk1);
    a0 = Q4_0Block::signed_nibbles(qs0);
    a1 = Q4_0Block::signed_nibbles(qs1);
    a2 = Q4_0Block::signed_nibbles(qs0 >> 4);
    a3 = Q4_0Block::signed_nibbles(qs1 >> 4);
}

template <int MinBlocks>
__global__ void __launch_bounds__(kMmaWarps * 32, MinBlocks)
    linear_q4_mma_sync_kernel(const std::uint8_t* __restrict__ weight,
                              const int8_t* __restrict__ xq,
                              const float* __restrict__ xscale, int seq,
                              int out_dim, int in_dim, EpilogueArgs epilogue,
                              float* __restrict__ y) {
    chain_wait();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    // blockIdx.x is the token tile (kMmaBlockTokens wide) and blockIdx.y the
    // 32-row block, so the token tiles of one row block are co-scheduled for
    // L2 weight reuse. Both warps own the same rows and split the tokens.
    const int block_row = static_cast<int>(blockIdx.y) * kMmaRowsPerBlock;
    if (block_row >= out_dim) {
        chain_trigger();
        return;
    }
    const int token_base =
        static_cast<int>(blockIdx.x) * kMmaBlockTokens + warp * kMmaTokens;
    const int units = in_dim / Q4_0Block::kSize;
    const std::size_t row_bytes =
        static_cast<std::size_t>(units) * Q4_0Block::kBytes;
    // Two 16-row groups: rows [r, r+16) and [r+16, r+32) per lane pair.
    const int rows[4] = {block_row + g,         block_row + g + 8,
                         block_row + 16 + g,    block_row + 24 + g};
    // Row offsets inside this warp's 32-row block (clamped for the last
    // partial block), shared by the staged copy and the direct path.
    int row_off[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        row_off[r] = min(rows[r], out_dim - 1) - block_row;
    }
    // B fragment column g is token token_base + 8*half + g for half 0..3
    // (four m16n8 tiles); activation scales are indexed by the output columns
    // 8*half + 2t and +1 instead. A partial last tile clamps these loads to
    // the last valid row because its columns are not stored. The pointers are
    // fixed at unit 0; the unit loop indexes them so the next unit's register
    // set can be loaded while the current one feeds the mma chain.
    const int8_t* act[4];
    const float* scale[4][2];
#pragma unroll
    for (int half = 0; half < 4; ++half) {
        const int b_tok = min(token_base + 8 * half + g, seq - 1);
        act[half] = xq + static_cast<std::size_t>(b_tok) * in_dim +
                    q8_lane_offset(t);
        scale[half][0] =
            xscale + static_cast<std::size_t>(
                         min(token_base + 8 * half + 2 * t, seq - 1)) *
                         units;
        scale[half][1] =
            xscale + static_cast<std::size_t>(
                         min(token_base + 8 * half + 2 * t + 1, seq - 1)) *
                         units;
    }
    // One unit's activation register set: the lane's four int2 B fragments
    // (one per 8-token half) and its eight f32 scales. The unit loop is
    // software-pipelined one unit ahead: the next unit's set is issued before
    // the current unit's mma + fmaf chain so its ~300-cycle global latency
    // overlaps the tensor math instead of stalling the first IMMA. The staged
    // path loads the scales cooperatively per chunk (span[8] + __shfl_sync)
    // and only prefetches the B fragments via load_b; the direct global path
    // keeps load_act's per-unit scalar scale loads.
    struct ActUnit {
        int2 b[4];
        float s[4][2];
    };
    const auto load_b = [&](int unit_index, int2 (&b)[4]) {
#pragma unroll
        for (int half = 0; half < 4; ++half) {
            b[half] = *reinterpret_cast<const int2*>(
                act[half] +
                static_cast<std::size_t>(unit_index) * Q4_0Block::kSize);
        }
    };
    const auto load_act = [&](int unit_index, ActUnit& out) {
        load_b(unit_index, out.b);
#pragma unroll
        for (int half = 0; half < 4; ++half) {
            out.s[half][0] = scale[half][0][unit_index];
            out.s[half][1] = scale[half][1][unit_index];
        }
    };
    // Two 16-row groups, each with four m16n8 tiles (tokens 0..31): acc[grp]
    // [half][4] holds C's (row g, g+8) x (col 2t, 2t+1) for token half.
    float acc[2][4][4] = {};
    // The mma block of one unit: consume the lane's already-loaded activation
    // set and fold each per-32-block weight scale into the f32 accumulator in
    // registers. The (grp, half) order is the unpipelined loop's, so results
    // stay bitwise.
    const auto accumulate = [&](const int2 (&b)[4], const float (&s)[4][2],
                                int a0[2], int a1[2], int a2[2], int a3[2],
                                const float dw0[2], const float dw1[2]) {
#pragma unroll
        for (int half = 0; half < 4; ++half) {
            const float s0 = s[half][0];
            const float s1 = s[half][1];
#pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                int d0;
                int d1;
                int d2;
                int d3;
                mma_m16n8k32_s8(d0, d1, d2, d3, a0[grp], a1[grp], a2[grp],
                                a3[grp], b[half].x, b[half].y);
                acc[grp][half][0] = fmaf(static_cast<float>(d0), dw0[grp] * s0,
                                         acc[grp][half][0]);
                acc[grp][half][1] = fmaf(static_cast<float>(d1), dw0[grp] * s1,
                                         acc[grp][half][1]);
                acc[grp][half][2] = fmaf(static_cast<float>(d2), dw1[grp] * s0,
                                         acc[grp][half][2]);
                acc[grp][half][3] = fmaf(static_cast<float>(d3), dw1[grp] * s1,
                                         acc[grp][half][3]);
            }
        }
    };
    // Staging is legal when the row stride keeps every chunk 16-byte aligned
    // (units % 8 == 0) and the weight buffer itself is 16-byte aligned; the
    // cooperative scale span load below also needs the q8 scale base 16-byte
    // aligned (the workspace base is 32-byte aligned, so this holds, and the
    // check keeps the guarantee local). Other shapes keep the direct global
    // path below.
    const bool staged =
        units % kMmaChunkUnits == 0 &&
        (reinterpret_cast<std::uintptr_t>(weight) & 15u) == 0 &&
        (reinterpret_cast<std::uintptr_t>(xscale) & 15u) == 0;
    if (staged) {
        // Block-level tile of this chunk's 32 rows, 288 bytes each (16 units:
        // 9216 B/block, still under the 6-block register-bound occupancy and
        // the same footprint as the per-warp 8-unit tile it replaces). Both
        // warps read the same 32-row chunk, so one chunk (and one barrier)
        // serves 64 tokens and the weight cp.async stream halves per token.
        __shared__ alignas(16) std::uint8_t tile[kMmaRows][kMmaChunkRowBytes];
        std::uint8_t* block_tile = tile[0];
        // Unit 0's B fragments are loaded before the chunk loop; each unit
        // issues the next unit's B loads before its mma chain (clamped to the
        // last valid unit so the prefetch never reads past the q8 row).
        int2 cur_b[4];
        int2 next_b[4];
        load_b(0, cur_b);
        for (int base_unit = 0; base_unit < units;
             base_unit += kMmaChunkUnits) {
            // Both warps read the shared chunk, so the turn-over uses a block
            // barrier: it orders the refill after every lane's reads and
            // publishes the cp.async copy to both warps. The copy covers 32
            // rows x 18 16-byte segments spread over all 64 threads
            // (consecutive threads cover consecutive segments of a row, so each
            // row's 288-byte span is read coalesced). Both sides are 16-byte
            // aligned (row stride and chunk offset are multiples of 288, tile
            // is alignas(16), segment stride 16).
            __syncthreads();
            const int chunk_offset = base_unit * Q4_0Block::kBytes;
#pragma unroll
            for (int idx = static_cast<int>(threadIdx.x);
                 idx < kMmaRows * kMmaChunkSegments;
                 idx += kMmaWarps * 32) {
                const int tile_row = idx / kMmaChunkSegments;
                const int seg = idx - tile_row * kMmaChunkSegments;
                const int grow = min(block_row + tile_row, out_dim - 1);
                __pipeline_memcpy_async(
                    block_tile + tile_row * kMmaChunkRowBytes + seg * 16,
                    weight + static_cast<std::size_t>(grow) * row_bytes +
                        chunk_offset + seg * 16,
                    16);
            }
            __pipeline_commit();
            __pipeline_wait_prior(0);
            __syncthreads();
            // Cooperative activation-scale load for this chunk: the
            // kMmaChunkUnits scales of a (token, chunk) are consecutive floats
            // at the token's row stride, so lane r loads token token_base + r's
            // span as float4s. Without this, every lane re-read the same
            // token's sector once per unit. Each lane then fetches its own
            // (half, 2t) and (half, 2t + 1) scales from the owning lane with
            // __shfl_sync, so the scale multiply stays the in-register FFMA.
            const int own_tok = min(token_base + lane, seq - 1);
            const float* span_ptr =
                xscale + static_cast<std::size_t>(own_tok) * units + base_unit;
            float span[kMmaChunkUnits];
#pragma unroll
            for (int v = 0; v < kMmaChunkUnits / 4; ++v) {
                const float4 vec =
                    *reinterpret_cast<const float4*>(span_ptr + 4 * v);
                span[4 * v + 0] = vec.x;
                span[4 * v + 1] = vec.y;
                span[4 * v + 2] = vec.z;
                span[4 * v + 3] = vec.w;
            }
#pragma unroll
            for (int ci = 0; ci < kMmaChunkUnits; ++ci) {
                const int unit = base_unit + ci;
                const std::uint8_t* sp[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    sp[r] = block_tile + row_off[r] * kMmaChunkRowBytes +
                            ci * Q4_0Block::kBytes;
                }
                int a0[2];
                int a1[2];
                int a2[2];
                int a3[2];
                float dw0[2];
                float dw1[2];
                // Chunk units alternate the 4-byte alignment of the qs span
                // (18 = 2 mod 4); an even chunk starts on the unaligned
                // parity, so odd units use the single word load.
                const bool aligned = (ci & 1) != 0;
                mma_load_a(sp[0], sp[1], t, aligned, a0[0], a1[0], a2[0],
                           a3[0], dw0[0], dw1[0]);
                mma_load_a(sp[2], sp[3], t, aligned, a0[1], a1[1], a2[1],
                           a3[1], dw0[1], dw1[1]);
                float s[4][2];
#pragma unroll
                for (int half = 0; half < 4; ++half) {
                    s[half][0] =
                        __shfl_sync(0xffffffffu, span[ci], 8 * half + 2 * t);
                    s[half][1] =
                        __shfl_sync(0xffffffffu, span[ci], 8 * half + 2 * t + 1);
                }
                load_b(min(unit + 1, units - 1), next_b);
                accumulate(cur_b, s, a0, a1, a2, a3, dw0, dw1);
#pragma unroll
                for (int h = 0; h < 4; ++h) cur_b[h] = next_b[h];
            }
        }
    } else {
        // Direct global path for shapes the staging alignment gate rejects.
        // A row's blocks stride 18 bytes (2 mod 4), so the 4-byte qs span at
        // blk + 2 + 4t alternates between one word load and the 16-bit pair
        // every unit. Rows g and g+8 have the same parity, so the whole warp
        // shares one alignment flag.
        const std::uint8_t* blk[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            blk[r] = weight +
                     static_cast<std::size_t>(block_row + row_off[r]) *
                         row_bytes;
        }
        bool aligned =
            (reinterpret_cast<std::uintptr_t>(blk[0] + 2) & 3u) == 0;
        ActUnit cur;
        ActUnit next;
        load_act(0, cur);
        for (int unit = 0; unit < units; ++unit) {
            int a0[2];
            int a1[2];
            int a2[2];
            int a3[2];
            float dw0[2];
            float dw1[2];
            mma_load_a(blk[0], blk[1], t, aligned, a0[0], a1[0], a2[0], a3[0],
                       dw0[0], dw1[0]);
            mma_load_a(blk[2], blk[3], t, aligned, a0[1], a1[1], a2[1], a3[1],
                       dw0[1], dw1[1]);
            load_act(min(unit + 1, units - 1), next);
            accumulate(cur.b, cur.s, a0, a1, a2, a3, dw0, dw1);
            cur = next;
            aligned = !aligned;
#pragma unroll
            for (int r = 0; r < 4; ++r) blk[r] += Q4_0Block::kBytes;
        }
    }
    const auto store = [&](int row, int col, float value) {
        if (row >= out_dim || col >= seq) return;
        const std::size_t index =
            static_cast<std::size_t>(col) * out_dim + row;
        store_epilogue(value, index, row, epilogue, y);
    };
    const int col0 = token_base + 2 * t;
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        const int r0 = rows[2 * grp];
        const int r1 = rows[2 * grp + 1];
#pragma unroll
        for (int half = 0; half < 4; ++half) {
            const int base = col0 + 8 * half;
            store(r0, base, acc[grp][half][0]);
            store(r0, base + 1, acc[grp][half][1]);
            store(r1, base, acc[grp][half][2]);
            store(r1, base + 1, acc[grp][half][3]);
        }
    }
    chain_trigger();
}

// The MLP gate/up pair at the one-token decode width: one warp owns output row
// o of both matrices, so the unit's weight pack of both matrices and the token
// row's single activation unit and scale are the loop's whole input. The two
// weight streams stay in flight together, and the SiluMul link is applied from
// the in-register gate sum, so the gate scratch round trip disappears. The unit
// order and warp_sum are the single-row dp4a tile's, so each output is bitwise
// with its single call. `gate_y` may be null: the deployed MLP consumes only
// the up tensor and the f16 handoff, and the gate store is skipped then.
__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSmGateUpDecode)
    linear_q4_dp4a_gate_up_kernel(const std::uint8_t* __restrict__ gate_weight,
                                  const std::uint8_t* __restrict__ up_weight,
                                  const int8_t* __restrict__ xq,
                                  const float* __restrict__ xscale, int out_dim,
                                  int in_dim, float* __restrict__ gate_y,
                                  float* __restrict__ up_y) {
    chain_wait();
    constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
    constexpr int kUnits = unit_units_per_warp<Q4_0Block>();
    const WarpTile<1, 1> tile = warp_tile<1, 1, kLanes>();
    if (tile.o >= out_dim) return;
    const int units = in_dim / Q4_0Block::kSize;
    const std::size_t row_offset =
        static_cast<std::size_t>(tile.o) * units * Q4_0Block::kBytes;
    const std::size_t first_unit =
        static_cast<std::size_t>(tile.unit_slot) * Q4_0Block::kBytes;
    const std::uint8_t* gate_unit = gate_weight + row_offset + first_unit;
    const std::uint8_t* up_unit = up_weight + row_offset + first_unit;
    // The four streams advance by a fixed stride each iteration, so the loop
    // body walks pointers instead of re-deriving a unit address per matrix.
    const int8_t* act_unit =
        xq + static_cast<std::size_t>(tile.first) * in_dim +
        static_cast<std::size_t>(tile.unit_slot) * Q4_0Block::kSize +
        q8_lane_offset(2 * tile.lane_in_unit);
    const float* act_scale =
        xscale + static_cast<std::size_t>(tile.first) * units + tile.unit_slot;

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    // Two unit iterations deep: the next iteration's loads issue while the
    // current dp4a chain retires, and six resident blocks still fit the bound.
#pragma unroll 2
    for (int unit_index = tile.unit_slot; unit_index < units;
         unit_index += kUnits) {
        // The lane's 16 activation bytes arrive as one aligned int4 at q8 byte
        // 16*half (q8_workspace.cuh).
        const int4 act = q4_wide_activation(act_unit);
        const float scale = *act_scale;
        int w0;
        int w1;
        int w2;
        int w3;
        float weight_scale;
        Q4_0Block::lane_int8_wide(gate_unit, tile.lane_in_unit, w0, w1, w2, w3,
                                  weight_scale);
        gate_sum = fmaf(static_cast<float>(q4_wide_dp4a(w0, w1, w2, w3, act.x,
                                                        act.y, act.z, act.w)),
                        weight_scale * scale, gate_sum);
        Q4_0Block::lane_int8_wide(up_unit, tile.lane_in_unit, w0, w1, w2, w3,
                                  weight_scale);
        up_sum = fmaf(static_cast<float>(q4_wide_dp4a(w0, w1, w2, w3, act.x,
                                                      act.y, act.z, act.w)),
                      weight_scale * scale, up_sum);
        gate_unit += kUnits * Q4_0Block::kBytes;
        up_unit += kUnits * Q4_0Block::kBytes;
        act_unit += kUnits * Q4_0Block::kSize;
        act_scale += kUnits;
    }
    const float gate_total = warp_sum(gate_sum);
    const float up_total = warp_sum(up_sum);
    if (tile.lane == 0) {
        const std::size_t index =
            static_cast<std::size_t>(tile.first) * out_dim + tile.o;
        if (gate_y != nullptr) gate_y[index] = gate_total;
        up_y[index] = up_total * silu_value(gate_total);
    }
    chain_trigger();
}

// The MLP gate/up pair at the multi-token decode widths (Tokens 2..4): one
// warp owns Rows output rows of BOTH matrices for the same Tokens-token tile.
// Each unit loads the gate and up row packs (2*Rows rows), then each token's
// q8 activation pair and scale once and updates both matrices' sums in
// registers, halving the activation load traffic and dropping the gate
// scratch round trip. The unit order and dp4a terms are dp4a_tile_generic's,
// and the epilogue reduces gate/up together through warp_sum's pairwise tree
// (one 32-value reduce-scatter plus a lane xor-1 pair exchange) before
// applying up * silu(gate) in register, so each output is bitwise with the two
// dispatches. `gate_y` may be null: the deployed MLP consumes only the up
// tensor and the f16 handoff and skips the gate store. When `q8_out` is
// non-null the swiglu values are staged into the shared row and quantized into
// `q8_out`/`q8_scales_out` (one 32-row block per blockIdx.x, Tokens eight-lane
// groups in warp 0 using quantize_q8_spread's tree) and the f32 `up_y` store
// is skipped.
template <int Tokens, int Rows>
__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSmRows)
    linear_q4_dp4a_gate_up_tile_kernel(const std::uint8_t* __restrict__ gate_weight,
                                       const std::uint8_t* __restrict__ up_weight,
                                       const int8_t* __restrict__ xq,
                                       const float* __restrict__ xscale,
                                       int out_dim, int in_dim,
                                       float* __restrict__ gate_y,
                                       float* __restrict__ up_y,
                                       int8_t* __restrict__ q8_out,
                                       float* __restrict__ q8_scales_out) {
    chain_wait();
    constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
    constexpr int kUnits = unit_units_per_warp<Q4_0Block>();
    const WarpTile<Rows, Tokens> tile = warp_tile<Rows, Tokens, kLanes>();
    if (tile.o >= out_dim) return;
    const int units = in_dim / Q4_0Block::kSize;
    const std::size_t row_bytes =
        static_cast<std::size_t>(units) * Q4_0Block::kBytes;

    float gate_sums[Rows][Tokens] = {};
    float up_sums[Rows][Tokens] = {};
    const std::uint8_t* gate_row_base =
        gate_weight + static_cast<std::size_t>(tile.o) * row_bytes;
    const std::uint8_t* up_row_base =
        up_weight + static_cast<std::size_t>(tile.o) * row_bytes;
    // The clamped row of each row step does not move with the unit index.
    std::size_t row_offset[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        row_offset[r] =
            static_cast<std::size_t>(min(r, out_dim - 1 - tile.o)) * row_bytes;
    }
    const auto accumulate_unit = [&](int unit_index) {
        int gate_w[Rows][4];
        int up_w[Rows][4];
        float gate_scale[Rows];
        float up_scale[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const std::size_t offset =
                static_cast<std::size_t>(unit_index) * Q4_0Block::kBytes;
            const std::uint8_t* gate_unit =
                gate_row_base + row_offset[r] + offset;
            const std::uint8_t* up_unit = up_row_base + row_offset[r] + offset;
            Q4_0Block::lane_int8_wide(gate_unit, tile.lane_in_unit,
                                      gate_w[r][0], gate_w[r][1], gate_w[r][2],
                                      gate_w[r][3], gate_scale[r]);
            Q4_0Block::lane_int8_wide(up_unit, tile.lane_in_unit, up_w[r][0],
                                      up_w[r][1], up_w[r][2], up_w[r][3],
                                      up_scale[r]);
        }
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const std::size_t base =
                static_cast<std::size_t>(tile.first + t) * in_dim +
                static_cast<std::size_t>(unit_index) * Q4_0Block::kSize +
                q8_lane_offset(2 * tile.lane_in_unit);
            // The lane's 16 activation bytes arrive as one aligned int4 at q8
            // byte 16*half (q8_workspace.cuh).
            const int4 act = q4_wide_activation(xq + base);
            const float act_scale =
                xscale[static_cast<std::size_t>(tile.first + t) * units +
                       unit_index];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const int gate_dot = q4_wide_dp4a(
                    gate_w[r][0], gate_w[r][1], gate_w[r][2], gate_w[r][3],
                    act.x, act.y, act.z, act.w);
                gate_sums[r][t] = fmaf(static_cast<float>(gate_dot),
                                       gate_scale[r] * act_scale, gate_sums[r][t]);
                const int up_dot = q4_wide_dp4a(
                    up_w[r][0], up_w[r][1], up_w[r][2], up_w[r][3], act.x,
                    act.y, act.z, act.w);
                up_sums[r][t] = fmaf(static_cast<float>(up_dot),
                                     up_scale[r] * act_scale, up_sums[r][t]);
            }
        }
    };
#pragma unroll 2
    for (int unit_index = tile.unit_slot; unit_index < units;
         unit_index += kUnits) {
        accumulate_unit(unit_index);
    }
    // Interleave the gate and up partials into one 32-value reduce-scatter:
    // the five halving steps keep warp_sum's pairwise tree so lane L ends with
    // value L's total, and an xor-1 exchange gives each even lane its gate/up
    // pair to apply SiluMul in register. Only even lanes store, so the shared
    // gate/up staging rows and their warp sync disappear; the q8 path still
    // stages the swiglu rows for the warp-0 quantizer.
    constexpr int kValues = Rows * Tokens;
    static_assert(kValues > 1 && kValues <= 16,
                  "gate/up pairs fit one 32-value reduce-scatter");
    __shared__ __align__(16) float staged_values[Tokens][kQ8BlockValues];
    float values[32] = {};
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int i = r + Rows * t;
            values[2 * i] = gate_sums[r][t];
            values[2 * i + 1] = up_sums[r][t];
        }
    }
    warp_reduce_scatter_step<16>(values, tile.lane);
    warp_reduce_scatter_step<8>(values, tile.lane);
    warp_reduce_scatter_step<4>(values, tile.lane);
    warp_reduce_scatter_step<2>(values, tile.lane);
    warp_reduce_scatter_step<1>(values, tile.lane);
    const float partner = __shfl_xor_sync(0xFFFFFFFFu, values[0], 1);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if ((tile.lane & 1) == 0) {
        const int i = static_cast<int>(tile.lane) >> 1;
        if (i < kValues) {
            const float gate_total = values[0];
            const float up_total = partner;
            const int local_row = i % Rows;
            const int token_in_tile = i / Rows;
            const int row = tile.o + local_row;
            if (row < out_dim) {
                const std::size_t index =
                    static_cast<std::size_t>(tile.first + token_in_tile) *
                        out_dim +
                    row;
                if (gate_y != nullptr) gate_y[index] = gate_total;
                const float swiglu = up_total * silu_value(gate_total);
                if (q8_out != nullptr) {
                    staged_values[token_in_tile][warp * Rows + local_row] =
                        swiglu;
                } else {
                    up_y[index] = swiglu;
                }
            }
        }
    }
    if (q8_out != nullptr) {
        // One warp quantizes all four token blocks with the exact
        // quantize_q8_spread kernel tree, so the secondary fill is bitwise
        // with a separate pass over the same swiglu rows.
        __syncthreads();
        if (warp == 0) {
            const int group =
                static_cast<int>(tile.lane) / kQuantizeSpreadLanes;
            const int lane_in_block =
                static_cast<int>(tile.lane) % kQuantizeSpreadLanes;
            const bool active = group < Tokens;
            float4 values = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                values = *reinterpret_cast<const float4*>(
                    &staged_values[group]
                                  [lane_in_block *
                                   (kQ8BlockValues / kQuantizeSpreadLanes)]);
            }
            float max_abs = 0.0f;
            max_abs =
                fmaxf(max_abs,
                      fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                            fmaxf(fabsf(values.z), fabsf(values.w))));
#pragma unroll
            for (int offset = kQuantizeSpreadLanes / 2; offset > 0; offset >>= 1) {
                max_abs = fmaxf(max_abs,
                                __shfl_xor_sync(0xffffffffu, max_abs, offset,
                                                kQuantizeSpreadLanes));
            }
            const float scale = q8_scale(max_abs);
            const int packed = pack_q8_quad(values, q8_inv_scale(scale));
            if (active) {
                const int blocks_per_row = out_dim / kQ8BlockValues;
                const int unit =
                    (tile.first + group) * blocks_per_row +
                    static_cast<int>(blockIdx.x);
                *reinterpret_cast<int*>(
                    q8_out + static_cast<std::size_t>(unit) * kQ8BlockValues +
                    q8_group_offset(lane_in_block)) = packed;
                if (lane_in_block == 0) q8_scales_out[unit] = scale;
            }
        }
    }
    chain_trigger();
}

// The sequential two-pass MLP gate/up full tile (Rows=4): one launch scores
// the gate matrix and the up matrix serially, reusing one accumulator set so
// the width-1/2 instantiations fit the three-block (80-register) budget and
// the width-8 instantiation the two-block (128-register) budget. Pass one
// reduce-scatters the gate rows into a shared 32-row tile per token; pass two
// reduces the up rows, applies up * silu(gate) against that tile, and stages
// the swiglu tile; eight-lane quantizer groups then write the down input's
// secondary q8 workspace and scales using quantize_q8_spread's tree. The unit
// order and reduce-scatter tree are the single-matrix full tile's, so gate,
// up/swiglu and the q8 fill stay bitwise with the separate dispatches. The
// route requires a full 32-row block grid, so every active lane owns a valid
// (row, token) value in both passes.
template <int Tokens, int UnitUnroll = 2, bool WalkRowPointers = false,
          int StaticInDim = 0, int StaticOutDim = 0>
__device__ __forceinline__ void linear_q4_dp4a_gate_up_sequential_body(
    const std::uint8_t* __restrict__ gate_weight,
    const std::uint8_t* __restrict__ up_weight, const int8_t* __restrict__ xq,
    const float* __restrict__ xscale, int out_dim_arg, int in_dim,
    float* __restrict__ gate_y, float* __restrict__ up_y,
    int8_t* __restrict__ q8_out, float* __restrict__ q8_scales_out) {
    constexpr int kTokens = Tokens;
    const int out_dim = StaticOutDim != 0 ? StaticOutDim : out_dim_arg;
    constexpr int kRows = kRowsPerWarp;
    constexpr int kBlockRows = (kThreadsPerBlock / 32) * kRows;
    constexpr bool kFullOut =
        StaticOutDim != 0 && (StaticOutDim % kBlockRows == 0);
    static_assert(kBlockRows == kQ8BlockValues,
                  "a block's output rows form one q8 quantization block");
    constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
    constexpr int kUnits = unit_units_per_warp<Q4_0Block>();
    const WarpTile<kRows, kTokens> tile = warp_tile<kRows, kTokens, kLanes>();
    // A non-zero StaticInDim folds the deployed hidden width into the unit
    // count, weight row stride, activation row stride and scale stride.
    const int width = StaticInDim != 0 ? StaticInDim : in_dim;
    const int units = width / Q4_0Block::kSize;
    const std::size_t row_bytes =
        static_cast<std::size_t>(units) * Q4_0Block::kBytes;
    // The clamped row of each row step does not move with the unit index.
    std::size_t row_offset[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        row_offset[r] = kFullOut
            ? static_cast<std::size_t>(r) * row_bytes
            : static_cast<std::size_t>(min(r, out_dim - 1 - tile.o)) * row_bytes;
    }
    const auto accumulate_weight = [&](const std::uint8_t* weight,
                                       float (&sums)[kRows][kTokens]) {
        const std::uint8_t* row_base =
            weight + static_cast<std::size_t>(tile.o) * row_bytes;
        const std::uint8_t* row_ptr[kRows];
        if constexpr (WalkRowPointers) {
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                row_ptr[r] =
                    row_base + row_offset[r] +
                    static_cast<std::size_t>(tile.unit_slot) * Q4_0Block::kBytes;
            }
        }
        const auto accumulate_unit = [&](int unit_index) {
            int w[kRows][4];
            float weight_scale[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const std::uint8_t* unit;
                if constexpr (WalkRowPointers) {
                    unit = row_ptr[r];
                } else {
                    unit = row_base + row_offset[r] +
                           static_cast<std::size_t>(unit_index) *
                               Q4_0Block::kBytes;
                }
                Q4_0Block::lane_int8_wide(unit, tile.lane_in_unit, w[r][0],
                                          w[r][1], w[r][2], w[r][3],
                                          weight_scale[r]);
            }
#pragma unroll
            for (int t = 0; t < kTokens; ++t) {
                const std::size_t base =
                    static_cast<std::size_t>(tile.first + t) * width +
                    static_cast<std::size_t>(unit_index) * Q4_0Block::kSize +
                    q8_lane_offset(2 * tile.lane_in_unit);
                // The lane's 16 activation bytes arrive as one aligned int4 at
                // q8 byte 16*half (q8_workspace.cuh).
                const int4 act = q4_wide_activation(xq + base);
                const float act_scale =
                    xscale[static_cast<std::size_t>(tile.first + t) * units +
                           unit_index];
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    const int dot = q4_wide_dp4a(w[r][0], w[r][1], w[r][2],
                                                 w[r][3], act.x, act.y, act.z,
                                                 act.w);
                    sums[r][t] = fmaf(static_cast<float>(dot),
                                      weight_scale[r] * act_scale, sums[r][t]);
                }
            }
            if constexpr (WalkRowPointers) {
#pragma unroll
                for (int r = 0; r < kRows; ++r) {
                    row_ptr[r] += kUnits * Q4_0Block::kBytes;
                }
            }
        };
        if constexpr (UnitUnroll == 4) {
#pragma unroll 4
            for (int unit_index = tile.unit_slot; unit_index < units;
                 unit_index += kUnits) {
                accumulate_unit(unit_index);
            }
        } else {
#pragma unroll 2
            for (int unit_index = tile.unit_slot; unit_index < units;
                 unit_index += kUnits) {
                accumulate_unit(unit_index);
            }
        }
    };
    constexpr int kValues = kRows * kTokens;
    constexpr int kSlots = next_power_of_two(kValues);
    const auto reduce_tile = [&](const float (&sums)[kRows][kTokens]) {
        float values[kSlots] = {};
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int t = 0; t < kTokens; ++t) {
                values[r + kRows * t] = sums[r][t];
            }
        }
        warp_reduce_scatter_values<kSlots>(values,
                                           static_cast<unsigned>(tile.lane));
        return values[0];
    };
    __shared__ __align__(16) float staged_values[kTokens][kQ8BlockValues];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    constexpr int kLaneStride = 32 / kSlots;
    const int value = static_cast<int>(tile.lane) / kLaneStride;
    const bool value_active =
        (static_cast<int>(tile.lane) & (kLaneStride - 1)) == 0 &&
        value < kValues;
    const int local_row = value % kRows;
    const int token_in_tile = value / kRows;
    const int block_row = warp * kRows + local_row;
    float gate_value = 0.0f;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const std::uint8_t* weight = pass == 0 ? gate_weight : up_weight;
        float sums[kRows][kTokens] = {};
        accumulate_weight(weight, sums);
        if (pass == 0) {
            const float gate_total = reduce_tile(sums);
            if (value_active) gate_value = gate_total;
        } else {
            const float up_total = reduce_tile(sums);
            if (value_active) {
                const float gate_total = gate_value;
                const int row = tile.o + local_row;
                if (kFullOut || row < out_dim) {
                    const std::size_t index =
                        static_cast<std::size_t>(tile.first + token_in_tile) *
                            out_dim +
                        row;
                    if (gate_y != nullptr) gate_y[index] = gate_total;
                    const float swiglu = up_total * silu_value(gate_total);
                    if (q8_out != nullptr) {
                        staged_values[token_in_tile][block_row] = swiglu;
                    } else {
                        up_y[index] = swiglu;
                    }
                }
            }
        }
    }
    if (q8_out != nullptr) {
        __syncthreads();
        constexpr int kUnitsPerQuantWarp = 32 / kQuantizeSpreadLanes;
        constexpr int kQuantWarps =
            (kTokens + kUnitsPerQuantWarp - 1) / kUnitsPerQuantWarp;
        if (warp < kQuantWarps) {
            const int group =
                warp * kUnitsPerQuantWarp +
                static_cast<int>(tile.lane) / kQuantizeSpreadLanes;
            const int lane_in_block =
                static_cast<int>(tile.lane) % kQuantizeSpreadLanes;
            const bool active = group < kTokens;
            float4 values = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (active) {
                values = *reinterpret_cast<const float4*>(
                    &staged_values[group]
                                  [lane_in_block *
                                   (kQ8BlockValues / kQuantizeSpreadLanes)]);
            }
            float max_abs = 0.0f;
            max_abs =
                fmaxf(max_abs,
                      fmaxf(fmaxf(fabsf(values.x), fabsf(values.y)),
                            fmaxf(fabsf(values.z), fabsf(values.w))));
#pragma unroll
            for (int offset = kQuantizeSpreadLanes / 2; offset > 0;
                 offset >>= 1) {
                max_abs = fmaxf(max_abs,
                                __shfl_xor_sync(0xffffffffu, max_abs, offset,
                                                kQuantizeSpreadLanes));
            }
            const float scale = q8_scale(max_abs);
            const int packed = pack_q8_quad(values, q8_inv_scale(scale));
            if (active) {
                const int blocks_per_row = out_dim / kQ8BlockValues;
                const int unit =
                    (tile.first + group) * blocks_per_row +
                    static_cast<int>(blockIdx.x);
                *reinterpret_cast<int*>(
                    q8_out + static_cast<std::size_t>(unit) * kQ8BlockValues +
                    q8_group_offset(lane_in_block)) = packed;
                if (lane_in_block == 0) q8_scales_out[unit] = scale;
            }
        }
    }
}

template <int StaticInDim = 0, int StaticOutDim = 0>
__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSmRows)
    linear_q4_dp4a_gate_up_full8_kernel(
        const std::uint8_t* __restrict__ gate_weight,
        const std::uint8_t* __restrict__ up_weight,
        const int8_t* __restrict__ xq, const float* __restrict__ xscale,
        int out_dim, int in_dim, float* __restrict__ gate_y,
        float* __restrict__ up_y, int8_t* __restrict__ q8_out,
        float* __restrict__ q8_scales_out) {
    chain_wait();
    linear_q4_dp4a_gate_up_sequential_body<kTokensPerWarp, 2, true,
                                            StaticInDim, StaticOutDim>(
        gate_weight, up_weight, xq, xscale, out_dim, in_dim, gate_y, up_y,
        q8_out, q8_scales_out);
    chain_trigger();
}

template <int StaticOutDim = 0>
__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSmRows)
    linear_q4_dp4a_gate_up_full2_kernel(
        const std::uint8_t* __restrict__ gate_weight,
        const std::uint8_t* __restrict__ up_weight,
        const int8_t* __restrict__ xq, const float* __restrict__ xscale,
        int out_dim, int in_dim, float* __restrict__ gate_y,
        float* __restrict__ up_y, int8_t* __restrict__ q8_out,
        float* __restrict__ q8_scales_out) {
    chain_wait();
    linear_q4_dp4a_gate_up_sequential_body<2, 4, false, 0, StaticOutDim>(
        gate_weight, up_weight, xq, xscale, out_dim, in_dim, gate_y, up_y,
        q8_out, q8_scales_out);
    chain_trigger();
}

__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSmGateUpFull4)
    linear_q4_dp4a_gate_up_full4_kernel(
        const std::uint8_t* __restrict__ gate_weight,
        const std::uint8_t* __restrict__ up_weight,
        const int8_t* __restrict__ xq, const float* __restrict__ xscale,
        int out_dim, int in_dim, float* __restrict__ gate_y,
        float* __restrict__ up_y, int8_t* __restrict__ q8_out,
        float* __restrict__ q8_scales_out) {
    chain_wait();
    linear_q4_dp4a_gate_up_sequential_body<4, 2, false>(
        gate_weight, up_weight, xq, xscale, out_dim, in_dim, gate_y, up_y,
        q8_out, q8_scales_out);
    chain_trigger();
}

// The width-1 sequential two-pass gate/up/q8 fusion: the same body the
// width-2/4/8 emit_q8 paths run, at a two-block (128-register) launch bound.
// With the two-lane Q4_0 unit the wide decode body doubled the loop's live
// registers: UnitUnroll 4 pushed the kernel to the 128-register cap and slowed
// the decode window by 1.7 ms; UnitUnroll 2 keeps it at 96 registers (120 with
// the row pointer walk below, still inside the two-block bound) and faster for
// both decode and prefill. The width-8 form's row pointer walk
// (WalkRowPointers, c5cd828) replaces the per-unit indexed address here too:
// row_ptr[kRows] is set once per pass and stepped by kUnits*kBytes. One
// accumulator set is live per pass (gate, then up); the per-row arithmetic
// order, the reduce-scatter tree and the eight-lane q8 tree are the tile's,
// so the up values and the secondary q8 bytes stay bitwise.
__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSmRows)
    linear_q4_dp4a_gate_up_full1_kernel(
        const std::uint8_t* __restrict__ gate_weight,
        const std::uint8_t* __restrict__ up_weight,
        const int8_t* __restrict__ xq, const float* __restrict__ xscale,
        int out_dim, int in_dim, float* __restrict__ gate_y,
        float* __restrict__ up_y, int8_t* __restrict__ q8_out,
        float* __restrict__ q8_scales_out) {
    chain_wait();
    linear_q4_dp4a_gate_up_sequential_body<1, 2, true>(
        gate_weight, up_weight, xq, xscale, out_dim, in_dim, gate_y, up_y,
        q8_out, q8_scales_out);
    chain_trigger();
}

// Quantizes `rows` activation rows into the shared q8 workspace. `fill_terms`
// also fills the block min-term plane for those rows; the pointer is taken after
// the ensure because a growing workspace reallocates and moves it.
bool quantize_q8_rows(const float* x, int rows, int in_dim,
                      bool fill_terms = false) {
    if (rows <= 0) return true;
    const int blocks = rows * (in_dim / kQ8BlockValues);
    if (!ensure_q8_workspace(static_cast<std::size_t>(rows) * in_dim)) return false;
    if (blocks % kQuantizeUnitsPerBlock == 0) {
        launch_chain(true, dim3(kQuantizeThreads), quantize_q8_spread_kernel,
                     dim3(blocks / kQuantizeUnitsPerBlock), x, q8_workspace.values,
                     q8_workspace.scales,
                     fill_terms ? q8_workspace.min_terms : nullptr);
        return true;
    }
    const int quantize_blocks = (blocks + kQuantizeThreads - 1) / kQuantizeThreads;
    launch_chain(true, dim3(kQuantizeThreads), quantize_q8_kernel,
                 dim3(quantize_blocks), x, blocks, q8_workspace.values,
                 q8_workspace.scales, fill_terms ? q8_workspace.min_terms : nullptr);
    return true;
}

// Q5_K x int8 activations, dp4a: one lane group (4 lanes) owns one 32-element
// sub-block of a 256-element block. The 5-bit weight becomes int8 (0..31); the
// block formula d*s*q - dmin*m splits into an int dot and a quantized-activation
// sum term scaled by the per-sub-block min. Every output row's warp needs the
// same two per-(token, block) values, the q8 scale and the block's activation
// sum, so both widths read them from the workspace plane (q8_workspace.cuh) as
// one 8-byte load: the multi-token widths' own pass (q5k_min_terms_kernel)
// builds it, the one-token width has the quantizer fill it, where the extra
// store rides along and a pass would cost more than the two dp4a it saves. Both
// producers derive the same exact int8 sum and copy the same scale, so a batched
// call and a one-token call stay bitwise.
template <int Tokens, bool TwoLane = false, bool EvenBlocks = false,
          int StaticInDim = 0>
__global__ void __launch_bounds__(
    kThreadsPerBlock,
    Tokens == kTokensPerWarp
        ? kBlocksPerSmQ5kWide
        : (Tokens == 4 ? kBlocksPerSmQ5kWide4
                       : (Tokens <= 4 ? kBlocksPerSmQ5kDecode : kBlocksPerSm)))
    linear_q5k_dp4a_kernel(const std::uint8_t* __restrict__ weight,
                           const int8_t* __restrict__ xq,
                           const float2* __restrict__ min_terms, int out_dim,
                           int in_dim, EpilogueArgs epilogue, float* y) {
    chain_wait();
    if constexpr (TwoLane) {
        // Single-tile decode mapping: each 32-value sub-block sits on two
        // adjacent lanes (half 0/1) covering 16 values each, so the warp's 16
        // unit slots process two consecutive 256-value blocks per iteration
        // (slot = lane >> 1: high bit = block parity, group = slot & 7). Each
        // lane reads its two qs words per region and one aligned int4 of q8
        // activations (byte 16*half); the min term is still carried once per
        // sub-block by half 0. The block-pair loop guards an odd block count
        // by clamping the out-of-range half's loads to block 0 and dropping its
        // update; the even-block specialization used by the decode widths
        // drops that guard because every lane's block is in range.
        const WarpTile<1, Tokens> tile = warp_tile<1, Tokens>();
        if (tile.o >= out_dim) return;
        // A non-zero StaticInDim folds the deployed hidden width into the unit
        // count, row bytes, activation row stride and min-term token stride.
        const int width = StaticInDim != 0 ? StaticInDim : in_dim;
        const int units = width / Q5_KBlock::kSize;
        const int units32 = width / kQ8BlockValues;
        const std::size_t row_bytes =
            static_cast<std::size_t>(units) * Q5_KBlock::kBytes;
        const int lane = static_cast<int>(tile.lane);
        const int half = lane & 1;
        const int slot = lane >> 1;  // 0..15: two blocks x eight sub-blocks
        const int block_in_pair = slot >> 3;
        const int group = slot & 7;
        const int nibble_shift = (group & 1) ? 4 : 0;
        const int qoff = 8 * half;
        const unsigned header_selector =
            0x4440u | static_cast<unsigned>(group & 3);
        const bool lower_group = group < 4;
        const unsigned header_shift = lower_group ? 0u : 2u;
        const std::uint32_t header_mask = lower_group ? 0x3Fu : 0x30u;
        const std::uint32_t top_mask = lower_group ? 0u : 0x0Fu;
        const std::uint8_t* row_base =
            weight + static_cast<std::size_t>(tile.o) * row_bytes;
        const std::size_t act_base =
            static_cast<std::size_t>(tile.first) * width +
            static_cast<std::size_t>(group) * 32 +
            static_cast<std::size_t>(16 * half);
        const std::size_t term_base =
            static_cast<std::size_t>(tile.first) * units32 + group;
        float sums[1][Tokens] = {};
        // Widths 2 and 4 fit four block pairs in flight under their register
        // bounds; the other widths keep the rolled loop (four deep would
        // spill).
#pragma unroll((Tokens == 2 || Tokens == 4) ? 4 : 1)
        for (int bp = 0; bp < units; bp += 2) {
            const int b = bp + block_in_pair;
            bool valid = true;
            int block_index = b;
            if constexpr (!EvenBlocks) {
                valid = b < units;
                block_index = valid ? b : 0;
            }
            const std::uint8_t* block =
                row_base +
                static_cast<std::size_t>(block_index) * Q5_KBlock::kBytes;
            const uint4 header = *reinterpret_cast<const uint4*>(block);
            const float2 dm =
                __half22float2(*reinterpret_cast<const __half2*>(&header.x));
            const std::uint32_t low_byte =
                __byte_perm(header.y, 0u, header_selector);
            const std::uint32_t mid_byte =
                __byte_perm(header.z, 0u, header_selector);
            const std::uint32_t top_byte =
                __byte_perm(header.w, 0u, header_selector);
            const int scale = static_cast<int>(
                ((low_byte >> header_shift) & header_mask) |
                (top_byte & top_mask));
            const int minimum = static_cast<int>(
                ((mid_byte >> header_shift) & header_mask) |
                ((top_byte >> 4) & top_mask));
            float alpha;
            if constexpr (EvenBlocks) {
                alpha = dm.x * static_cast<float>(scale);
            } else {
                alpha = valid ? dm.x * static_cast<float>(scale) : 0.0f;
            }
            const float beta = dm.y * static_cast<float>(minimum);
            const std::uint8_t* ql = block + 48 + (group >> 1) * 32;
            const std::uint32_t ql_low0 =
                *reinterpret_cast<const std::uint32_t*>(ql + qoff);
            const std::uint32_t ql_low1 =
                *reinterpret_cast<const std::uint32_t*>(ql + qoff + 4);
            const std::uint32_t ql_hi0 =
                *reinterpret_cast<const std::uint32_t*>(ql + 16 + qoff);
            const std::uint32_t ql_hi1 =
                *reinterpret_cast<const std::uint32_t*>(ql + 20 + qoff);
            const std::uint32_t qh_low0 =
                *reinterpret_cast<const std::uint32_t*>(block + 16 + qoff);
            const std::uint32_t qh_low1 =
                *reinterpret_cast<const std::uint32_t*>(block + 20 + qoff);
            const std::uint32_t qh_hi0 =
                *reinterpret_cast<const std::uint32_t*>(block + 32 + qoff);
            const std::uint32_t qh_hi1 =
                *reinterpret_cast<const std::uint32_t*>(block + 36 + qoff);
            const int p0 =
                static_cast<int>((ql_low0 >> nibble_shift) & 0x0F0F0F0Fu) |
                static_cast<int>(((qh_low0 >> group) & 0x01010101u) << 4);
            const int p1 =
                static_cast<int>((ql_hi0 >> nibble_shift) & 0x0F0F0F0Fu) |
                static_cast<int>(((qh_hi0 >> group) & 0x01010101u) << 4);
            const int p2 =
                static_cast<int>((ql_low1 >> nibble_shift) & 0x0F0F0F0Fu) |
                static_cast<int>(((qh_low1 >> group) & 0x01010101u) << 4);
            const int p3 =
                static_cast<int>((ql_hi1 >> nibble_shift) & 0x0F0F0F0Fu) |
                static_cast<int>(((qh_hi1 >> group) & 0x01010101u) << 4);
            const std::size_t act_off =
                act_base +
                static_cast<std::size_t>(block_index) * Q5_KBlock::kSize;
            const std::size_t term_off =
                term_base +
                static_cast<std::size_t>(block_index) * Q5_KBlock::kSubBlocks;
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const int4 act = *reinterpret_cast<const int4*>(
                    xq + act_off + static_cast<std::size_t>(t) * width);
                const float2 entry =
                    min_terms[term_off + static_cast<std::size_t>(t) * units32];
                const float ascale = entry.x;
                const float block_sum = entry.y;
                int dot = __dp4a(p0, act.x, 0);
                dot = __dp4a(p1, act.y, dot);
                dot = __dp4a(p2, act.z, dot);
                dot = __dp4a(p3, act.w, dot);
                const float min_term = half == 0 ? -beta : 0.0f;
                if constexpr (EvenBlocks) {
                    sums[0][t] +=
                        (alpha * static_cast<float>(dot) +
                         min_term * block_sum) * ascale;
                } else if (valid) {
                    sums[0][t] +=
                        (alpha * static_cast<float>(dot) +
                         min_term * block_sum) * ascale;
                }
            }
        }
        write_tile<1, Tokens>(sums, tile.o, tile.first, out_dim, epilogue,
                              tile.lane, y);
    } else {
        const WarpTile<1, Tokens> tile = warp_tile<1, Tokens>();
        if (tile.o >= out_dim) return;
        static_assert(kUnitsPerWarp == Q5_KBlock::kSubBlocks,
                      "Q5_K sub-blocks must match the warp unit stride");
        const int units = in_dim / Q5_KBlock::kSize;
        const int units32 = in_dim / kQ8BlockValues;
        const std::size_t row_bytes =
            static_cast<std::size_t>(units) * Q5_KBlock::kBytes;
        const int group = tile.unit_slot;  // 0..7: sub-block inside the 256 block
        const int nibble_shift = (group & 1) ? 4 : 0;
        const int weight_offset = 4 * tile.lane_in_unit;
        const unsigned header_selector =
            0x4440u | static_cast<unsigned>(group & 3);
        const bool lower_group = group < 4;
        const unsigned header_shift = lower_group ? 0u : 2u;
        const std::uint32_t header_mask = lower_group ? 0x3Fu : 0x30u;
        const std::uint32_t top_mask = lower_group ? 0u : 0x0Fu;
        const std::uint8_t* block =
            weight + static_cast<std::size_t>(tile.o) * row_bytes;
        // The block, activation and min-term streams advance by fixed strides, so
        // the loop walks offsets instead of re-deriving an address per unit and
        // token; that keeps the multi-token decode tile inside the six-block
        // register budget.
        std::size_t act_off = static_cast<std::size_t>(tile.first) * in_dim +
                              static_cast<std::size_t>(group) * 32 +
                              static_cast<std::size_t>(q8_lane_offset(tile.lane_in_unit));
        std::size_t term_off = static_cast<std::size_t>(tile.first) * units32 + group;

        float sums[1][Tokens] = {};
        // Narrow decode tiles (Tokens<=3) keep two iterations in flight, the depth
        // their six-block bound fits; the width-4 tile runs four deep at its
        // three-block bound, the width-8 tile two deep, and widths 5..7 are rolled.
    #pragma unroll(Tokens == 4 ? 4 : (Tokens <= 4 ? 2 : (Tokens == kTokensPerWarp ? 2 : 1)))
        for (int b = 0; b < units; ++b) {
            // Bytes 0..15 of each 176-byte block are the header: f16 d at 0, f16 dmin
            // at 2 and the 12 scale/min bytes at 4..15. 176 and every row stride are
            // multiples of 16 and the weight base is at least 16-byte aligned, so one
            // aligned 16-byte load returns every metadata byte; the lane extracts the
            // same d/dmin floats and integer scale/min as Q5_KBlock::scale_min with
            // per-lane byte/bit masks (groups 0..3 take low/mid & 0x3F; groups 4..7
            // take the packed top nibble | low/mid bits 6..7 shifted into 4..5)
            // instead of the separate half/byte loads.
            const uint4 header = *reinterpret_cast<const uint4*>(block);
            const float2 dm =
                __half22float2(*reinterpret_cast<const __half2*>(&header.x));
            const std::uint32_t low_byte =
                __byte_perm(header.y, 0u, header_selector);
            const std::uint32_t mid_byte =
                __byte_perm(header.z, 0u, header_selector);
            const std::uint32_t top_byte =
                __byte_perm(header.w, 0u, header_selector);
            const int scale = static_cast<int>(
                ((low_byte >> header_shift) & header_mask) |
                (top_byte & top_mask));
            const int minimum = static_cast<int>(
                ((mid_byte >> header_shift) & header_mask) |
                ((top_byte >> 4) & top_mask));
            const float alpha = dm.x * static_cast<float>(scale);
            const float beta = dm.y * static_cast<float>(minimum);
            const std::uint8_t* ql = block + 48 + (group >> 1) * 32;
            const std::uint32_t ql_low =
                *reinterpret_cast<const std::uint32_t*>(ql + weight_offset);
            const std::uint32_t ql_high =
                *reinterpret_cast<const std::uint32_t*>(ql + 16 + weight_offset);
            const std::uint32_t qh_low =
                *reinterpret_cast<const std::uint32_t*>(block + 16 + weight_offset);
            const std::uint32_t qh_high =
                *reinterpret_cast<const std::uint32_t*>(block + 32 + weight_offset);
            const int packed_low =
                static_cast<int>((ql_low >> nibble_shift) & 0x0F0F0F0Fu) |
                static_cast<int>(((qh_low >> group) & 0x01010101u) << 4);
            const int packed_high =
                static_cast<int>((ql_high >> nibble_shift) & 0x0F0F0F0Fu) |
                static_cast<int>(((qh_high >> group) & 0x01010101u) << 4);
    #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                // The lane's two activation words are adjacent, so they are one
                // load (q8_workspace.cuh).
                const int2 pair = *reinterpret_cast<const int2*>(
                    xq + act_off + static_cast<std::size_t>(t) * in_dim);
                // The min term needs the whole 32-value block's activation sum and
                // pays it once per unit, so lane 0 of the unit carries it. The plane
                // also carries the block's q8 scale, so one 8-byte load replaces the
                // scale load and the block sum every output row's warp would
                // otherwise recompute.
                const float2 entry =
                    min_terms[term_off + static_cast<std::size_t>(t) * units32];
                const float ascale = entry.x;
                const float block_sum = entry.y;
                const int dot = __dp4a(packed_low, pair.x,
                                       __dp4a(packed_high, pair.y, 0));
                // Lanes 1-3 add exactly zero, so the block sum is counted once.
                const float min_term = tile.lane_in_unit == 0 ? -beta : 0.0f;
                sums[0][t] +=
                    (alpha * static_cast<float>(dot) + min_term * block_sum) * ascale;
            }
            block += Q5_KBlock::kBytes;
            act_off += Q5_KBlock::kSize;
            term_off += Q5_KBlock::kSubBlocks;
        }
        write_tile<1, Tokens>(sums, tile.o, tile.first, out_dim, epilogue,
                              tile.lane, y);
    }
    chain_trigger();
}

// Multi-row warp tile for the deployed Q5_K ssm_out decode (even 256-value
// blocks): each warp owns Rows adjacent output rows, so the per-block-pair
// activation int4 and min-term float2 entry load once and feed every row while
// each row decodes its own block header and qs words in the one-row block
// order. Widths 4 and 8 run three rows per warp at a two-block launch bound;
// width 2 keeps two rows at three blocks, and the one-token 9B ssm_out
// (StaticInDim 4096, 16 units) runs two rows at three blocks. The static width
// folds the unit count, row bytes and strides; the clamp covers trailing rows
// through the shared epilogue's row guard.
template <int Tokens, int Rows = 2, int MinBlocks = 3, int StaticInDim = 6144>
__global__ void __launch_bounds__(kThreadsPerBlock, MinBlocks)
    linear_q5k_dp4a_rows2_kernel(const std::uint8_t* __restrict__ weight,
                                 const int8_t* __restrict__ xq,
                                 const float2* __restrict__ min_terms,
                                 int out_dim, int in_dim,
                                 EpilogueArgs epilogue, float* y) {
    chain_wait();
    constexpr int kWidth = StaticInDim;
    constexpr int kUnits = kWidth / Q5_KBlock::kSize;
    constexpr int kUnits32 = kWidth / kQ8BlockValues;
    constexpr std::size_t kRowBytes =
        static_cast<std::size_t>(kUnits) * Q5_KBlock::kBytes;
    constexpr int kRows = Rows;
    const WarpTile<kRows, Tokens> tile = warp_tile<kRows, Tokens>();
    if (tile.o >= out_dim) return;
    const int rows_left = out_dim - tile.o;
    const std::uint8_t* row_base[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        row_base[r] =
            weight +
            static_cast<std::size_t>(tile.o + min(r, rows_left - 1)) *
                kRowBytes;
    }
    const int lane = static_cast<int>(tile.lane);
    const int half = lane & 1;
    const int slot = lane >> 1;  // 0..15: two blocks x eight sub-blocks
    const int block_in_pair = slot >> 3;
    const int group = slot & 7;
    const int nibble_shift = (group & 1) ? 4 : 0;
    const int qoff = 8 * half;
    const unsigned header_selector =
        0x4440u | static_cast<unsigned>(group & 3);
    const bool lower_group = group < 4;
    const unsigned header_shift = lower_group ? 0u : 2u;
    const std::uint32_t header_mask = lower_group ? 0x3Fu : 0x30u;
    const std::uint32_t top_mask = lower_group ? 0u : 0x0Fu;
    const std::size_t act_base =
        static_cast<std::size_t>(tile.first) * kWidth +
        static_cast<std::size_t>(group) * 32 +
        static_cast<std::size_t>(16 * half);
    const std::size_t term_base =
        static_cast<std::size_t>(tile.first) * kUnits32 + group;
    float sums[kRows][Tokens] = {};
#pragma unroll((Tokens == 2 || Tokens == 4) ? 4 : 1)
    for (int bp = 0; bp < kUnits; bp += 2) {
        const int b = bp + block_in_pair;
        int p[kRows][4];
        float alpha[kRows];
        float beta[kRows];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const std::uint8_t* block =
                row_base[r] + static_cast<std::size_t>(b) * Q5_KBlock::kBytes;
            const uint4 header = *reinterpret_cast<const uint4*>(block);
            const float2 dm =
                __half22float2(*reinterpret_cast<const __half2*>(&header.x));
            const std::uint32_t low_byte =
                __byte_perm(header.y, 0u, header_selector);
            const std::uint32_t mid_byte =
                __byte_perm(header.z, 0u, header_selector);
            const std::uint32_t top_byte =
                __byte_perm(header.w, 0u, header_selector);
            const int scale = static_cast<int>(
                ((low_byte >> header_shift) & header_mask) |
                (top_byte & top_mask));
            const int minimum = static_cast<int>(
                ((mid_byte >> header_shift) & header_mask) |
                ((top_byte >> 4) & top_mask));
            alpha[r] = dm.x * static_cast<float>(scale);
            beta[r] = dm.y * static_cast<float>(minimum);
            // The eight ql/qh word loads of the one-row loop collapse into
            // four 8-byte-aligned 64-bit loads with the same packed words.
            Q5_KBlock::lane_int8_words(block, qoff, group, nibble_shift,
                                       p[r]);
        }
        const std::size_t act_off =
            act_base + static_cast<std::size_t>(b) * Q5_KBlock::kSize;
        const std::size_t term_off =
            term_base + static_cast<std::size_t>(b) * Q5_KBlock::kSubBlocks;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const int4 act = *reinterpret_cast<const int4*>(
                xq + act_off + static_cast<std::size_t>(t) * kWidth);
            const float2 entry =
                min_terms[term_off + static_cast<std::size_t>(t) * kUnits32];
            const float ascale = entry.x;
            const float block_sum = entry.y;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                int dot = __dp4a(p[r][0], act.x, 0);
                dot = __dp4a(p[r][1], act.y, dot);
                dot = __dp4a(p[r][2], act.z, dot);
                dot = __dp4a(p[r][3], act.w, dot);
                const float min_term = half == 0 ? -beta[r] : 0.0f;
                sums[r][t] +=
                    (alpha[r] * static_cast<float>(dot) +
                     min_term * block_sum) * ascale;
            }
        }
    }
    write_tile<kRows, Tokens>(sums, tile.o, tile.first, out_dim, epilogue,
                              tile.lane, y);
    (void)in_dim;
    chain_trigger();
}

// One warp per Rows output elements, tiled over exactly Tokens consecutive
// tokens so the weight unit and the activation loads are shared across the
// whole tile. Each remainder width (1..7) gets its own compile-time tile, so
// every launch reads each weight row once and needs no per-token guard.
//
// Prefill tiles process four output rows per warp (Rows=4): the x loads are
// then amortized over 4 * Tokens FMAs instead of Tokens, which is worth ~2.8x
// on the 27B prefill shapes. That costs 128 registers, so those tiles run two
// blocks per SM; decode tiles keep one row per warp except the packed Q6_K
// batch widths, which pair two output rows for Tokens=2 and four output rows
// for Tokens=4/8 so each token's x float4 feeds all its rows. The one-token
// Q6_K tile rolls its unit loop to two iterations so it runs six blocks per
// SM; the one-row multi-token Q6_K tails (3/5/6/7) keep five blocks per SM so
// the packed decode_phase weight stream stays in registers, while the packed
// Q6_K decode tiles run four-warp blocks: the width-2 two-row tile takes eight
// blocks per SM (64-register cap) and the width-4/8 four-row tiles take four
// (128-register cap), so their grids double and the per-SM block counts double
// to 8/6/4 for the same resident warps. The epilogue is a runtime value
// applied once per value by the lane that owns it in the cooperative store,
// outside the accumulation loop. Register budget per launch shape: full
// row-tiled prefill tiles take 4 blocks/SM, one-token Q6_K takes 6, four-warp
// packed Q6_K decode tiles take 8 (two-row Tokens=2), 6 (two-row Tokens=4) or
// 4 (four-row Tokens=4/8), other decode tails keep 5, and row-tiled prefill
// tiles take 2.
constexpr int kBlocksPerSmQ6kWide = 3;
constexpr int kBlocksPerSmQ6kRows2Tok2 = 4;
constexpr int kBlocksPerSmQ6kRows2Tok4 = 3;
constexpr int kBlocksPerSmQ6kRows2Tok8 = 2;
constexpr int kQ6kTileWarps = 4;
constexpr int kBlocksPerSmQ6kW4Rows2Tok2 = 8;
constexpr int kBlocksPerSmQ6kW4Rows2Tok4 = 6;
constexpr int kBlocksPerSmQ6kW4Rows4 = 4;

template <typename Unit, int Tokens, int Rows,
          int CtaWarps = kWarpRowsPerBlock>
constexpr int warp_blocks_per_sm() {
    if constexpr (std::is_same_v<Unit, Q6_KBlock> &&
                  CtaWarps == kQ6kTileWarps) {
        if constexpr (Rows == 2) {
            if constexpr (Tokens == 2) return kBlocksPerSmQ6kW4Rows2Tok2;
            if constexpr (Tokens == 4) return kBlocksPerSmQ6kW4Rows2Tok4;
            return kBlocksPerSmQ6kRows2Tok8;
        }
        return kBlocksPerSmQ6kW4Rows4;
    }
    if constexpr (std::is_same_v<Unit, Q6_KBlock> && Rows == 2) {
        if constexpr (Tokens == 2) return kBlocksPerSmQ6kRows2Tok2;
        if constexpr (Tokens == 4) return kBlocksPerSmQ6kRows2Tok4;
        return kBlocksPerSmQ6kRows2Tok8;
    }
    if constexpr (std::is_same_v<Unit, Q6_KBlock> && Rows == 4) {
        return kBlocksPerSmRows;
    }
    if constexpr (Rows > 1) return kBlocksPerSmRows;
    if constexpr (std::is_same_v<Unit, Q6_KBlock>) {
        if constexpr (Tokens == 1) return kBlocksPerSmQ4Decode;
        if constexpr (Tokens == 4) return kBlocksPerSm;
        if constexpr (Tokens == kTokensPerWarp) return kBlocksPerSmQ6kWide;
        return kBlocksPerSmDecode;
    }
    if constexpr (Tokens == kTokensPerWarp) return kBlocksPerSm;
    return kBlocksPerSmDecode;
}

template <typename Unit, int Tokens, int Rows,
          int CtaWarps = kWarpRowsPerBlock>
__global__ void __launch_bounds__(CtaWarps * 32,
                                 warp_blocks_per_sm<Unit, Tokens, Rows,
                                                    CtaWarps>())
    linear_warp_kernel(const std::uint8_t* __restrict__ weight,
                       const float* __restrict__ x, int out_dim, int in_dim,
                       EpilogueArgs epilogue, float* y) {
    static_assert(CtaWarps > 0 && CtaWarps <= kMaxWarps,
                  "CTA warps must fit the staged epilogue");
    static_assert(Unit::kSize % 32 == 0, "warp units must be multiples of 32");
    static_assert(Rows == 1 || Tokens == kTokensPerWarp ||
                      (std::is_same_v<Unit, Q6_KBlock> &&
                       ((Rows == 2 && (Tokens == 2 || Tokens == 4)) ||
                        (Rows == 4 && Tokens == 4))),
                  "row tiling only pays off on full prefill tiles or the "
                  "two/four-row Q6_K decode widths");
    static_assert(Rows == 1 || Tokens <= Unit::kLaneMaxTokens ||
                      (std::is_same_v<Unit, Q6_KBlock> &&
                       (Rows == 2 || Rows == 4)),
                  "row tiling needs the lane path or the packed Q6_K row tile");
    chain_wait();
    constexpr int kTileWarps =
        std::is_same_v<Unit, Q6_KBlock> && Tokens == kTokensPerWarp &&
                Rows == kRowsPerWarp
            ? CtaWarps
            : 0;
    const WarpTile<Rows, Tokens> tile =
        warp_tile<Rows, Tokens, kLinearLanesPerUnit, kTileWarps>();
    if (tile.o >= out_dim) return;
    const int units = in_dim / Unit::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(units) * Unit::kBytes;

    float sums[Rows][Tokens] = {};
    // The f32 lane path covers token tiles up to kLaneMaxTokens; wider tiles
    // (Q6_K/Q8_0) use the warp_value branch below. Every row-per-warp Q6_K
    // token width takes the packed lane path instead: four consecutive
    // positions per lane across two 32-value groups, so each phase reads
    // ql/qh as two 16-bit words, one scale byte and each token's activation as
    // one float4. The token loop sits inside the phase loop and shares the
    // weight products, so every Tokens width accumulates a token in the same
    // phase/position order and batch decode stays bitwise with serial decode.
    if constexpr (std::is_same_v<Unit, Q6_KBlock> && Rows == 1) {
        const std::uint8_t* unit =
            weight + static_cast<std::size_t>(tile.o) * row_bytes;
        const Q6_KBlock::DecodeLane lane = Q6_KBlock::decode_lane(tile.lane);
        const float* x_lane =
            x + static_cast<std::size_t>(tile.first) * in_dim + 4 * tile.lane;
        // The one-token tile keeps two units in flight: four hold enough
        // registers live to cap the kernel at five blocks per SM, while two
        // fit the 42-register budget of six blocks without spilling.
#pragma unroll(Tokens == 1 ? 2 : 1)
        for (int b = 0; b < units; ++b) {
            const float d = load_f16(unit + 208);
#pragma unroll
            for (int phase = 0; phase < 2; ++phase) {
                const float4 w = Q6_KBlock::decode_phase(unit, lane, phase, d);
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const float4 xv = *reinterpret_cast<const float4*>(
                        x_lane + static_cast<std::size_t>(t) * in_dim +
                        phase * 128);
                    sums[0][t] = fmaf(w.x, xv.x, sums[0][t]);
                    sums[0][t] = fmaf(w.y, xv.y, sums[0][t]);
                    sums[0][t] = fmaf(w.z, xv.z, sums[0][t]);
                    sums[0][t] = fmaf(w.w, xv.w, sums[0][t]);
                }
            }
            unit += Unit::kBytes;
            x_lane += Unit::kSize;
        }
    } else if constexpr (std::is_same_v<Unit, Q6_KBlock> && Rows > 1) {
        // The packed Q6_K decode tile's Rows output rows (two for width 2,
        // four for widths 4/8) share every token's x float4: per unit decode both
        // phases of all clamped rows into weight registers, then load each
        // token's phase-0 and phase-1 activation float4 once and accumulate
        // every row in the one-row phase/position order so outputs stay
        // bitwise with the Rows=1 tile.
        const Q6_KBlock::DecodeLane lane = Q6_KBlock::decode_lane(tile.lane);
        const float* x_lane =
            x + static_cast<std::size_t>(tile.first) * in_dim + 4 * tile.lane;
        const int rows_left = out_dim - tile.o;
        const std::uint8_t* unit[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            unit[r] = weight +
                      static_cast<std::size_t>(tile.o + min(r, rows_left - 1)) *
                          row_bytes;
        }
#pragma unroll 1
        for (int b = 0; b < units; ++b) {
            float4 w[Rows][2];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float d = load_f16(unit[r] + 208);
#pragma unroll
                for (int phase = 0; phase < 2; ++phase) {
                    w[r][phase] =
                        Q6_KBlock::decode_phase(unit[r], lane, phase, d);
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float* x_token =
                    x_lane + static_cast<std::size_t>(t) * in_dim;
                const float4 x0 = *reinterpret_cast<const float4*>(x_token);
                const float4 x1 = *reinterpret_cast<const float4*>(x_token + 128);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    sums[r][t] = fmaf(w[r][0].x, x0.x, sums[r][t]);
                    sums[r][t] = fmaf(w[r][0].y, x0.y, sums[r][t]);
                    sums[r][t] = fmaf(w[r][0].z, x0.z, sums[r][t]);
                    sums[r][t] = fmaf(w[r][0].w, x0.w, sums[r][t]);
                    sums[r][t] = fmaf(w[r][1].x, x1.x, sums[r][t]);
                    sums[r][t] = fmaf(w[r][1].y, x1.y, sums[r][t]);
                    sums[r][t] = fmaf(w[r][1].z, x1.z, sums[r][t]);
                    sums[r][t] = fmaf(w[r][1].w, x1.w, sums[r][t]);
                }
            }
#pragma unroll
            for (int r = 0; r < Rows; ++r) unit[r] += Unit::kBytes;
            x_lane += Unit::kSize;
        }
    } else if constexpr (Tokens <= Unit::kLaneMaxTokens) {
        const float* first_token_row =
            x + static_cast<std::size_t>(tile.first) * in_dim;
        const std::uint8_t* row_base =
            weight + static_cast<std::size_t>(tile.o) * row_bytes;
        // Unroll only the Rows=1, Tokens=1 decode shape, where one row per warp
        // leaves too few outstanding weight loads to cover HBM latency. Prefill
        // Rows=4 tiles sit at their 128-register budget.
#pragma unroll(Rows == 1 && Tokens == 1 ? 4 : 1)
        for (int unit_index = tile.unit_slot; unit_index < units;
             unit_index += kUnitsPerWarp) {
            const std::size_t offset =
                static_cast<std::size_t>(unit_index) * Unit::kSize +
                Unit::kLaneStride * tile.lane_in_unit;
            static_assert(Unit::kBytes % 2 == 0, "lane path needs aligned qs words");
            accumulate_rows<Unit, Tokens, Rows>(
                row_base, row_bytes, out_dim - tile.o, unit_index,
                tile.lane_in_unit, first_token_row + offset, in_dim, sums);
        }
    } else {
        const std::uint8_t* row =
            weight + static_cast<std::size_t>(tile.o) * row_bytes;
        // Unit-level unroll on the one-token decode shape (the lm_head): four
        // units' weight-byte loads are issued before the dependent FMA chain.
        // Per-row accumulation order is unchanged, so the output is bitwise.
#pragma unroll(Rows == 1 && Tokens == 1 ? 4 : 1)
        for (int b = 0; b < units; ++b) {
            const std::uint8_t* unit =
                row + static_cast<std::size_t>(b) * Unit::kBytes;
            float partial[Tokens] = {};
#pragma unroll
            for (int group = 0; group < Unit::kSize / 32; ++group) {
                const float weight_value = Unit::warp_value(unit, tile.lane, group);
                const std::size_t offset =
                    static_cast<std::size_t>(b) * Unit::kSize + group * 32 + tile.lane;
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    partial[t] +=
                        weight_value *
                        x[static_cast<std::size_t>(tile.first + t) * in_dim + offset];
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) sums[0][t] += partial[t];
        }
    }
    constexpr bool kReduceScatterTile =
        !(std::is_same_v<Unit, Q6_KBlock> &&
          ((Rows == 1 && Tokens > 1 && Tokens < kTokensPerWarp) ||
           Rows > 1));
    write_tile<Rows, Tokens, kReduceScatterTile>(
        sums, tile.o, tile.first, out_dim, epilogue, tile.lane, y);
    chain_trigger();
}

// Grid for a tile launch: (out_dim / rows per block, tokens / Tokens). Warps
// defaults to the full 8-warp block; the Rows=4 Tokens=4 Q4 dp4a decode tile
// and the packed Q6_K decode tiles pass four warps.
template <int Tokens, int Rows, int Warps = kWarpRowsPerBlock>
dim3 tile_grid(int tokens, int out_dim) {
    const int rows_per_block = Warps * Rows;
    return dim3(
        static_cast<unsigned>((out_dim + rows_per_block - 1) / rows_per_block),
        static_cast<unsigned>(tokens / Tokens));
}

// The 4-row full tile amortizes the activation read over four output rows but
// needs at least kMinFullTileBlocks row blocks to pay off; below that the
// padded 32-row blocks repeat the last weight row and leave too few blocks
// (08 section 10). The one-row fallback keeps the per-row reduction order, so
// the switch stays bitwise.
constexpr int kMinFullTileBlocks = 16;

// The narrow-grid Rows=3 decode tile holds the 5120-row outputs (at most 160
// eight-warp Rows=4 blocks) at 48 rows/SM; wider outputs keep Rows=4 for the
// width-2 tail.
constexpr int kRows3MaxBlocks = 160;

bool narrow_rows3(int out_dim) {
    const int rows_per_block = kWarpRowsPerBlock * kRowsPerWarp;
    return (out_dim + rows_per_block - 1) / rows_per_block <= kRows3MaxBlocks;
}

int full_tile_rows(int out_dim) {
    const dim3 grid =
        tile_grid<kTokensPerWarp, kRowsPerWarp>(kTokensPerWarp, out_dim);
    return grid.x < kMinFullTileBlocks ? 1 : kRowsPerWarp;
}

template <typename Unit, int Tokens, int Rows, int CtaWarps, int MinBlocks,
          int UnitUnroll, bool WalkRowPointers, int StaticInDim,
          int StaticOutDim = 0>
void launch_q4_dp4a_kernel_config(const void* weight, const int8_t* xq,
                                  const float* xscale, const dim3 grid,
                                  int out_dim, int in_dim,
                                  EpilogueArgs epilogue, float* y) {
    launch_chain(true, dim3(CtaWarps * 32),
        linear_q4_dp4a_kernel<Unit, Tokens, Rows, CtaWarps, MinBlocks,
                              UnitUnroll, WalkRowPointers, StaticInDim,
                              StaticOutDim>,
        grid, static_cast<const std::uint8_t*>(weight), xq, xscale, out_dim,
        in_dim, epilogue, y);
}

template <typename Unit, int Tokens, int Rows>
void launch_q4_dp4a_tile(const void* weight, const int8_t* xq, const float* xscale,
                         int tokens, int out_dim, int in_dim, EpilogueArgs epilogue,
                         float* y) {
    // Rows=3 is the four-warp narrow-grid decode tile at width 4 and the
    // Q4_1 width-2 tail: each block covers 12 rows so the 5120-row grid (427
    // blocks) fits the four-block register slots. Narrow Q4_0 width 2 runs
    // Rows=4 in a four-warp block (320 blocks) with four units in flight; the
    // Rows=4 width-4 tile takes the same four-warp launch.
    constexpr int kWarps =
        (Rows == 3 && (Tokens == 4 || Tokens == 2)) || (Tokens == 4 && Rows == 4)
            ? kQ4TileWarps
            : kWarpRowsPerBlock;
    if constexpr (Tokens == kTokensPerWarp && Rows == kRowsPerWarp) {
        // Transposed grid: token tiles on blockIdx.x, row blocks on blockIdx.y,
        // so the token tiles of one row block are co-scheduled for L2 reuse.
        // Narrow 5120-row outputs run a sixteen-warp Rows=3 static-width tile
        // (48 rows/block, one block per SM) for the Q4_0 down and attention
        // out rows and the Q4_1 down rows; the 5120-width narrow rows keep the
        // four-warp transposed tile at the three-block bound.
        if (narrow_rows3(out_dim)) {
            const dim3 narrow =
                tile_grid<Tokens, Rows, kQ4TileWarps>(tokens, out_dim);
            constexpr bool kWalkRowPointers =
                std::is_same_v<Unit, Q4_0Block>;
            const dim3 grid(narrow.y, narrow.x);
            if constexpr (std::is_same_v<Unit, Q4_0Block>) {
                if (in_dim == 17408) {
                    // The 5120-row down matrix runs a three-row tile with two
                    // units in flight on a 48-row block grid (107 blocks), one
                    // block per SM on the sixteen-warp CTA; only that deployed
                    // 5120-row shape pins out_dim, other narrow widths keep the
                    // runtime out_dim.
                    const dim3 rows3 = tile_grid<Tokens, 3, 16>(tokens, out_dim);
                    if (out_dim == 5120) {
                        launch_q4_dp4a_kernel_config<
                            Unit, Tokens, 3, 16, 1, 2, false, 17408, 5120>(
                            weight, xq, xscale, rows3, out_dim, in_dim, epilogue,
                            y);
                    } else {
                        launch_q4_dp4a_kernel_config<
                            Unit, Tokens, 3, 16, 1, 2, false, 17408>(
                            weight, xq, xscale, rows3, out_dim, in_dim, epilogue,
                            y);
                    }
                } else if (in_dim == 5120) {
                    launch_q4_dp4a_kernel_config<
                        Unit, Tokens, Rows, kQ4TileWarps,
                        kBlocksPerSmNarrowFull, 1, kWalkRowPointers, 5120>(
                        weight, xq, xscale, grid, out_dim, in_dim, epilogue, y);
                } else if (in_dim == 6144 && tokens == Tokens) {
                    // The 5120-row attention-output matrix (in_dim 6144) runs
                    // the same sixteen-warp three-row static-width tile for a
                    // single decode token tile; multi-tile prefill keeps the
                    // generic path so the registered seq-16 CroqTile arm guard
                    // stays clear.
                    const dim3 rows3 = tile_grid<Tokens, 3, 16>(tokens, out_dim);
                    launch_q4_dp4a_kernel_config<
                        Unit, Tokens, 3, 16, 1, 2, false, 6144>(
                        weight, xq, xscale, rows3, out_dim, in_dim, epilogue, y);
                } else {
                    launch_q4_dp4a_kernel_config<
                        Unit, Tokens, Rows, kQ4TileWarps,
                        kBlocksPerSmNarrowFull, 1, kWalkRowPointers, 0>(
                        weight, xq, xscale, grid, out_dim, in_dim, epilogue, y);
                }
            } else {
                if (in_dim == 17408) {
                    // The Q4_1 5120-row down matrix takes the same sixteen-warp
                    // three-row static-width tile as its Q4_0 sibling.
                    const dim3 rows3 = tile_grid<Tokens, 3, 16>(tokens, out_dim);
                    launch_q4_dp4a_kernel_config<
                        Unit, Tokens, 3, 16, 1, 2, false, 17408>(
                        weight, xq, xscale, rows3, out_dim, in_dim, epilogue, y);
                } else {
                    launch_q4_dp4a_kernel_config<
                        Unit, Tokens, Rows, kQ4TileWarps,
                        kBlocksPerSmNarrowFull, 1, kWalkRowPointers, 0>(
                        weight, xq, xscale, grid, out_dim, in_dim, epilogue, y);
                }
            }
        } else {
            const dim3 grid = tile_grid<Tokens, Rows, kWarps>(tokens, out_dim);
            launch_chain(true, dim3(kWarps * 32),
                linear_q4_dp4a_kernel<Unit, Tokens, Rows>, dim3(grid.y, grid.x),
                static_cast<const std::uint8_t*>(weight), xq, xscale, out_dim,
                in_dim, epilogue, y);
        }
    } else {
        const dim3 grid = tile_grid<Tokens, Rows, kWarps>(tokens, out_dim);
        if constexpr (Rows == 3 && Tokens == 2) {
            // Width 2 selects Rows=3 only on the narrow 5120-row grids, so
            // the Q4_0 tile walks its row pointers there.
            if constexpr (std::is_same_v<Unit, Q4_1Block>) {
                if (in_dim == 17408) {
                    launch_q4_dp4a_kernel_config<
                        Unit, Tokens, Rows, kWarpRowsPerBlock, kBlocksPerSmRows,
                        4, false, 17408>(
                        weight, xq, xscale, grid, out_dim, in_dim, epilogue, y);
                } else {
                    launch_q4_dp4a_kernel_config<
                        Unit, Tokens, Rows, kWarpRowsPerBlock, kBlocksPerSmRows,
                        4, false, 0>(
                        weight, xq, xscale, grid, out_dim, in_dim, epilogue, y);
                }
            } else {
                launch_q4_dp4a_kernel_config<
                    Unit, Tokens, Rows, kWarpRowsPerBlock, kBlocksPerSmRows, 4,
                    std::is_same_v<Unit, Q4_0Block>, 0>(
                    weight, xq, xscale, grid, out_dim, in_dim, epilogue, y);
            }
        } else if constexpr (Rows == 3 && Tokens == 4 &&
                             std::is_same_v<Unit, Q4_0Block>) {
            if (narrow_rows3(out_dim)) {
                launch_chain(true, dim3(kWarps * 32),
                    linear_q4_dp4a_kernel<Unit, Tokens, Rows, kWarpRowsPerBlock,
                                          kBlocksPerSmRows, 2, true>,
                    grid, static_cast<const std::uint8_t*>(weight), xq, xscale,
                    out_dim, in_dim, epilogue, y);
            } else {
                launch_chain(true, dim3(kWarps * 32),
                    linear_q4_dp4a_kernel<Unit, Tokens, Rows>, grid,
                    static_cast<const std::uint8_t*>(weight), xq, xscale,
                    out_dim, in_dim, epilogue, y);
            }
        } else if constexpr (Rows == 3 && Tokens == 4 &&
                             std::is_same_v<Unit, Q4_1Block>) {
            if (in_dim == 17408) {
                launch_q4_dp4a_kernel_config<
                    Unit, Tokens, Rows, kWarpRowsPerBlock, kBlocksPerSmRows, 2,
                    false, 17408>(
                    weight, xq, xscale, grid, out_dim, in_dim, epilogue, y);
            } else {
                launch_q4_dp4a_kernel_config<
                    Unit, Tokens, Rows, kWarpRowsPerBlock, kBlocksPerSmRows, 2,
                    false, 0>(
                    weight, xq, xscale, grid, out_dim, in_dim, epilogue, y);
            }
        } else if constexpr (Tokens == 2 && Rows == 4 &&
                             std::is_same_v<Unit, Q4_0Block>) {
            if (narrow_rows3(out_dim)) {
                const dim3 narrow =
                    tile_grid<Tokens, Rows, kQ4TileWarps>(tokens, out_dim);
                launch_chain(true, dim3(kQ4TileWarps * 32),
                    linear_q4_dp4a_kernel<Unit, Tokens, Rows, kQ4TileWarps,
                                          4, 4, true>,
                    narrow, static_cast<const std::uint8_t*>(weight), xq,
                    xscale, out_dim, in_dim, epilogue, y);
            } else {
                launch_chain(true, dim3(kWarps * 32),
                    linear_q4_dp4a_kernel<Unit, Tokens, Rows>, grid,
                    static_cast<const std::uint8_t*>(weight), xq, xscale,
                    out_dim, in_dim, epilogue, y);
            }
        } else {
            launch_chain(true, dim3(kWarps * 32),
                linear_q4_dp4a_kernel<Unit, Tokens, Rows>, grid,
                static_cast<const std::uint8_t*>(weight), xq, xscale, out_dim,
                in_dim, epilogue, y);
        }
    }
}

template <int Tokens, int Rows>
void launch_q4_dp4a_pair_tile(const void* weight0, const void* weight1,
                              const int8_t* xq, const float* xscale, int tokens,
                              int out_dim, int in_dim, float* y0, float* y1) {
    if constexpr (Tokens == kTokensPerWarp && Rows == kRowsPerWarp) {
        if (in_dim == 5120) {
            constexpr int kWarps = kQ4TileWarps;
            constexpr int kRows = 2;
            const int rows_per_block = kWarps * kRows;
            const dim3 grid(
                (out_dim + rows_per_block - 1) / rows_per_block,
                tokens / Tokens, 2u);
            launch_chain(true, dim3(kWarps * 32),
                linear_q4_dp4a_pair_kernel<Tokens, kRows, kWarps,
                                           kBlocksPerSmPairTile, true, 5120>,
                grid, static_cast<const std::uint8_t*>(weight0),
                static_cast<const std::uint8_t*>(weight1), xq, xscale, out_dim,
                in_dim, y0, y1);
            return;
        }
    }
    const dim3 grid = tile_grid<Tokens, Rows>(tokens, out_dim);
    launch_chain(true, kThreadsPerBlock,
        linear_q4_dp4a_pair_kernel<Tokens, Rows>, dim3(grid.x, grid.y, 2u),
        static_cast<const std::uint8_t*>(weight0),
        static_cast<const std::uint8_t*>(weight1), xq, xscale, out_dim, in_dim,
        y0, y1);
}

// One token row, one row per warp of both matrices: the decode shape's gate/up
// fuse. The grid is the single-row tile's, so the row guard and the block count
// match the two singles it replaces.
void launch_q4_dp4a_gate_up(const void* gate_weight, const void* up_weight,
                            const int8_t* xq, const float* xscale, int out_dim,
                            int in_dim, float* gate_y, float* up_y) {
    launch_chain(true, kThreadsPerBlock,
        linear_q4_dp4a_gate_up_kernel, tile_grid<1, 1>(1, out_dim),
        static_cast<const std::uint8_t*>(gate_weight),
        static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim, in_dim,
        gate_y, up_y);
}

// Multi-token decode widths: one dual-matrix tile serves gate and up over the
// shared q8 activation, with the same Rows=4 grid the two dispatches use.
template <int Tokens, int Rows>
void launch_q4_dp4a_gate_up_tile(const void* gate_weight, const void* up_weight,
                                 const int8_t* xq, const float* xscale,
                                 int tokens, int out_dim, int in_dim,
                                 float* gate_y, float* up_y, int8_t* q8_out,
                                 float* q8_scales_out) {
    launch_chain(true, kThreadsPerBlock,
        linear_q4_dp4a_gate_up_tile_kernel<Tokens, Rows>,
        tile_grid<Tokens, Rows>(tokens, out_dim),
        static_cast<const std::uint8_t*>(gate_weight),
        static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim, in_dim,
        gate_y, up_y, q8_out, q8_scales_out);
}

// The width-8 full-tile gate/up/q8 fusion: one eight-warp 32-row grid block
// serves gate, up and the down input's secondary q8 fill.
void launch_q4_dp4a_gate_up_full8(const void* gate_weight, const void* up_weight,
                                  const int8_t* xq, const float* xscale,
                                  int out_dim, int in_dim, float* gate_y,
                                  float* up_y, int8_t* q8_out,
                                  float* q8_scales_out) {
    if (in_dim == 5120 && out_dim == 17408) {
        launch_chain(true, kThreadsPerBlock,
            linear_q4_dp4a_gate_up_full8_kernel<5120, 17408>,
            tile_grid<kTokensPerWarp, kRowsPerWarp>(kTokensPerWarp, out_dim),
            static_cast<const std::uint8_t*>(gate_weight),
            static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim,
            in_dim, gate_y, up_y, q8_out, q8_scales_out);
    } else if (in_dim == 5120) {
        launch_chain(true, kThreadsPerBlock,
            linear_q4_dp4a_gate_up_full8_kernel<5120>,
            tile_grid<kTokensPerWarp, kRowsPerWarp>(kTokensPerWarp, out_dim),
            static_cast<const std::uint8_t*>(gate_weight),
            static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim,
            in_dim, gate_y, up_y, q8_out, q8_scales_out);
    } else {
        launch_chain(true, kThreadsPerBlock,
            linear_q4_dp4a_gate_up_full8_kernel<0>,
            tile_grid<kTokensPerWarp, kRowsPerWarp>(kTokensPerWarp, out_dim),
            static_cast<const std::uint8_t*>(gate_weight),
            static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim,
            in_dim, gate_y, up_y, q8_out, q8_scales_out);
    }
}

// The width-2 sequential full-tile gate/up/q8 fusion. The deployed 5120/17408
// shape pins out_dim so its full 32-row block grid folds the row clamps and
// store guard; other shapes keep the runtime kernel.
void launch_q4_dp4a_gate_up_full2(const void* gate_weight, const void* up_weight,
                                  const int8_t* xq, const float* xscale,
                                  int out_dim, int in_dim, float* gate_y,
                                  float* up_y, int8_t* q8_out,
                                  float* q8_scales_out) {
    if (in_dim == 5120 && out_dim == 17408) {
        launch_chain(true, kThreadsPerBlock,
            linear_q4_dp4a_gate_up_full2_kernel<17408>,
            tile_grid<2, kRowsPerWarp>(2, out_dim),
            static_cast<const std::uint8_t*>(gate_weight),
            static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim,
            in_dim, gate_y, up_y, q8_out, q8_scales_out);
    } else {
        launch_chain(true, kThreadsPerBlock,
            linear_q4_dp4a_gate_up_full2_kernel<0>,
            tile_grid<2, kRowsPerWarp>(2, out_dim),
            static_cast<const std::uint8_t*>(gate_weight),
            static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim,
            in_dim, gate_y, up_y, q8_out, q8_scales_out);
    }
}

// The width-4 sequential full-tile gate/up/q8 fusion at its three-block bound.
void launch_q4_dp4a_gate_up_full4(const void* gate_weight, const void* up_weight,
                                  const int8_t* xq, const float* xscale,
                                  int out_dim, int in_dim, float* gate_y,
                                  float* up_y, int8_t* q8_out,
                                  float* q8_scales_out) {
    launch_chain(true, kThreadsPerBlock,
        linear_q4_dp4a_gate_up_full4_kernel,
        tile_grid<4, kRowsPerWarp>(4, out_dim),
        static_cast<const std::uint8_t*>(gate_weight),
        static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim, in_dim,
        gate_y, up_y, q8_out, q8_scales_out);
}

// The width-1 sequential two-pass gate/up/q8 fusion: the same three-block
// bound and 384-block grid (out_dim/32 blocks) as the width-4 tile.
void launch_q4_dp4a_gate_up_full1(const void* gate_weight, const void* up_weight,
                                  const int8_t* xq, const float* xscale,
                                  int out_dim, int in_dim, float* gate_y,
                                  float* up_y, int8_t* q8_out,
                                  float* q8_scales_out) {
    launch_chain(true, kThreadsPerBlock,
        linear_q4_dp4a_gate_up_full1_kernel,
        tile_grid<1, kRowsPerWarp>(1, out_dim),
        static_cast<const std::uint8_t*>(gate_weight),
        static_cast<const std::uint8_t*>(up_weight), xq, xscale, out_dim, in_dim,
        gate_y, up_y, q8_out, q8_scales_out);
}

void launch_q4_dp4a_gate_up_width(int seq, const void* gate_weight,
                                  const void* up_weight, const int8_t* xq,
                                  const float* xscale, int out_dim, int in_dim,
                                  float* gate_y, float* up_y, int8_t* q8_out,
                                  float* q8_scales_out) {
    switch (seq) {
        case 2:
            launch_q4_dp4a_gate_up_tile<2, kRowsPerWarp>(
                gate_weight, up_weight, xq, xscale, seq, out_dim, in_dim, gate_y,
                up_y, q8_out, q8_scales_out);
            break;
        case 3:
            launch_q4_dp4a_gate_up_tile<3, kRowsPerWarp>(
                gate_weight, up_weight, xq, xscale, seq, out_dim, in_dim, gate_y,
                up_y, q8_out, q8_scales_out);
            break;
        default:
            launch_q4_dp4a_gate_up_tile<4, kRowsPerWarp>(
                gate_weight, up_weight, xq, xscale, seq, out_dim, in_dim, gate_y,
                up_y, q8_out, q8_scales_out);
            break;
    }
}

// `min_terms` is this launch's first token row in the plane (q8_workspace.cuh);
// both producers index it the same way, so a tail launch passes its own base.
template <int Tokens>
void launch_q5k_dp4a_tile(const void* weight, const int8_t* xq, const float* xscale,
                          float2* min_terms, int tokens, int out_dim, int in_dim,
                          EpilogueArgs epilogue, float* y, bool terms_ready) {
    // Only the multi-token widths amortize the pass: their tiles read each
    // token's block sums once per output row, while a one-token launch reads
    // them once and finds them in the plane the quantizer already filled. A
    // term-filled prepared handle already carries the plane, so the pass is
    // skipped for the multi-token widths too.
    if constexpr (Tokens > 1) {
        if (!terms_ready) {
            const int blocks = tokens * (in_dim / kQ8BlockValues);
            launch_chain(true, dim3(kMinTermThreads), q5k_min_terms_kernel,
                         dim3((blocks + kMinTermThreads - 1) / kMinTermThreads),
                         xq, xscale, blocks, min_terms);
        }
    }
    // A single-token-tile launch (the decode widths, 1..8) uses the two-lane
    // per-subblock map; multi-tile prefill chunks (tokens > Tokens) keep the
    // four-lane body so their launch timings and accumulation order stay put.
    // The deployed decode widths have an even block count, so they run the
    // unguarded even-block specialization; odd counts keep the guard. The
    // one-token width folds the 9B ssm_out in_dim 4096 (16 units) into the
    // rows2 tile's static width (two rows per warp, like the 6144 width-2 path).
    if (tokens == Tokens) {
        if constexpr (Tokens == 2 || Tokens == 4 ||
                      Tokens == kTokensPerWarp) {
            if (in_dim == 6144) {
                if constexpr (Tokens >= 4) {
                    launch_chain(true, kThreadsPerBlock,
                        linear_q5k_dp4a_rows2_kernel<Tokens, 3, 2>,
                        tile_grid<Tokens, 3>(tokens, out_dim),
                        static_cast<const std::uint8_t*>(weight), xq, min_terms,
                        out_dim, in_dim, epilogue, y);
                } else {
                    launch_chain(true, kThreadsPerBlock,
                        linear_q5k_dp4a_rows2_kernel<Tokens>,
                        tile_grid<Tokens, 2>(tokens, out_dim),
                        static_cast<const std::uint8_t*>(weight), xq, min_terms,
                        out_dim, in_dim, epilogue, y);
                }
            } else if ((in_dim / Q5_KBlock::kSize) % 2 == 0) {
                launch_chain(true, kThreadsPerBlock,
                    linear_q5k_dp4a_kernel<Tokens, true, true>,
                    tile_grid<Tokens, 1>(tokens, out_dim),
                    static_cast<const std::uint8_t*>(weight), xq, min_terms,
                    out_dim, in_dim, epilogue, y);
            } else {
                launch_chain(true, kThreadsPerBlock,
                    linear_q5k_dp4a_kernel<Tokens, true>,
                    tile_grid<Tokens, 1>(tokens, out_dim),
                    static_cast<const std::uint8_t*>(weight), xq, min_terms,
                    out_dim, in_dim, epilogue, y);
            }
        } else if constexpr (Tokens == 1) {
            const auto launch = [&](auto kernel, dim3 grid) {
                launch_chain(true, kThreadsPerBlock, kernel, grid,
                    static_cast<const std::uint8_t*>(weight), xq, min_terms,
                    out_dim, in_dim, epilogue, y);
            };
            if (in_dim == 4096) {
                // The 9B ssm_out: two rows per warp halve the grid (512 -> 256
                // blocks on the 46-SM 3070; the 64-register rows2 tile fits
                // four blocks/SM, so 1.86 -> 1.39 waves) and share the
                // activation/min-term loads, the same row tile widths 2/4/8
                // run at 6144.
                launch(linear_q5k_dp4a_rows2_kernel<1, 2, 3, 4096>,
                       tile_grid<1, 2>(tokens, out_dim));
            } else if ((in_dim / Q5_KBlock::kSize) % 2 == 0) {
                launch(linear_q5k_dp4a_kernel<1, true, true>,
                       tile_grid<1, 1>(tokens, out_dim));
            } else {
                launch(linear_q5k_dp4a_kernel<1, true>,
                       tile_grid<1, 1>(tokens, out_dim));
            }
        } else {
            launch_chain(true, kThreadsPerBlock,
                linear_q5k_dp4a_kernel<Tokens, true>,
                tile_grid<Tokens, 1>(tokens, out_dim),
                static_cast<const std::uint8_t*>(weight), xq, min_terms,
                out_dim, in_dim, epilogue, y);
        }
    } else {
        launch_chain(true, kThreadsPerBlock,
            linear_q5k_dp4a_kernel<Tokens, false>,
            tile_grid<Tokens, 1>(tokens, out_dim),
            static_cast<const std::uint8_t*>(weight), xq, min_terms, out_dim,
            in_dim, epilogue, y);
    }
}

// Row-split lane path: one block per output row with every warp splitting the
// reduction. The warp-per-row tile leaves out_dim=48 with only six blocks and
// one warp per row, so the row's 5120-element reduction is a serial latency
// chain; this keeps the four-lane unit mapping but puts 8x the warps in flight.
// The reduction order differs from the warp tile, so results move within the
// f32 tolerance, not bitwise, against the old kernel; batch and single calls
// use the same order and stay bitwise with each other.
//
// The path is a capability (a lane unit with the 32-element mapping), not a
// shape; Q4_1 now rides the dp4a tile instead. The out_dim envelope is the measured one; the
// planned 96-row beta+alpha merge must widen it AND add Rows>1 to actually cut
// the x-load stream (one block per row re-reads the same x tile per row; the
// 08 §10 entry records this).
template <typename Unit>
constexpr bool kRowSplitLanePath = std::is_same_v<Unit, F32Tile>;
constexpr int kNarrowRowMaxOutDim = 64;

template <typename Unit>
constexpr bool row_split_lane_path(int out_dim) {
    return kRowSplitLanePath<Unit> && out_dim <= kNarrowRowMaxOutDim;
}

// One narrow-out_dim block: `Rows` consecutive rows of the weight matrix over
// the token tile that starts at `first`. Each lane loads a unit of the
// activation once and multiplies it into every row's accumulator (the
// accumulate_rows pattern the warp-tile kernels use), so one x pass serves Rows
// rows and the dominant stream is paid once; each row still owns kWarps warp
// partials and the same sequential combine, so the result is bitwise with the
// one-row block. Shared by the single-matrix kernel (Rows = 1) and the paired
// kernel, so their per-block arithmetic cannot drift.
template <typename Unit, int Tokens, int Rows, int Unroll = (Tokens <= 2 ? 2 : 1),
          int PhysicalWarps = kThreadsPerBlock / 32>
__device__ __forceinline__ void row_split_block(
    const std::uint8_t* __restrict__ weight, const float* __restrict__ x,
    int out_dim, int in_dim, EpilogueArgs epilogue, float* __restrict__ y,
    int row_block, int first) {
    constexpr int kWarps = kThreadsPerBlock / 32;
    constexpr int kPartialsPerWarp = kWarps / PhysicalWarps;
    static_assert(kWarps % PhysicalWarps == 0,
                  "physical warps must divide the logical partial set");
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane_in_unit = lane % kLinearLanesPerUnit;
    const int unit_group = lane / kLinearLanesPerUnit;
    const int units = in_dim / Unit::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(units) * Unit::kBytes;
    const std::uint8_t* row_base =
        weight + static_cast<std::size_t>(row_block) * row_bytes;
    // Warp-major, then token, then row: at each fixed w the result lanes
    // (result = token * Rows + row) read consecutive entries, so each warp's
    // access uses distinct banks; the tile size and w summation order stay
    // unchanged.
    __shared__ float partial[kWarps][Tokens][Rows];
    // With fewer physical warps than logical partials, each physical warp
    // replays the logical warps of its stripe in order, writing the same
    // partial slots and values the eight-warp block would.
#pragma unroll
    for (int v = 0; v < kPartialsPerWarp; ++v) {
        const int logical_warp = warp + v * PhysicalWarps;
        float sums[Rows][Tokens] = {};
        // Out_dim=48 leaves each lane group only 2-3 unit iterations; the decode
        // shapes (<=2 tokens) unroll a pair so the loop exposes two rounds of load
        // latency instead of one. Wide token tiles already carry 20 loads per unit.
        // The fused pair_narrow launch overrides Unroll to 1 for its F32 sigmoid
        // and softplus legs, whose pair unroll pushed that kernel past the
        // six-block register budget while the 96 narrow blocks hide under the Q4
        // row stream.
#pragma unroll(Unroll)
        for (int unit_index = unit_group + kUnitsPerWarp * logical_warp;
             unit_index < units; unit_index += kUnitsPerWarp * kWarps) {
            const std::size_t offset =
                static_cast<std::size_t>(unit_index) * Unit::kSize +
                Unit::kLaneStride * lane_in_unit;
            accumulate_rows<Unit, Tokens, Rows>(
                row_base, row_bytes, out_dim - row_block, unit_index,
                lane_in_unit,
                x + static_cast<std::size_t>(first) * in_dim + offset, in_dim,
                sums);
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const float total = warp_sum(sums[r][t]);
                if (lane == 0) partial[logical_warp][t][r] = total;
            }
        }
    }
    __syncthreads();
    // One thread per (row, token) of the block combines that row's kWarps warp
    // partials and writes the epilogue. Up to 64 results use the block's first
    // two warps (result = warp * 32 + lane), one result per lane; each result
    // still sums its row's kWarps partials in the same order, so the wider row
    // tiles are bitwise with the one-row block's combine.
    constexpr int kResults = Rows * Tokens;
    static_assert(kResults <= 64, "two warps combine the block's results");
    const int result = warp * 32 + lane;
    if (result < kResults) {
        // Result = token * Rows + row, so both indices are shifts (or folds).
        const int r = result % Rows;
        const int t = result / Rows;
        const int row = row_block + r;
        if (row < out_dim) {
            float total = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                total += partial[w][t][r];
            }
            const std::size_t index =
                static_cast<std::size_t>(first + t) * out_dim + row;
            store_epilogue(total, index, row, epilogue, y);
        }
    }
}

template <typename Unit, int Tokens>
__global__ void __launch_bounds__(kThreadsPerBlock)
    linear_row_split_kernel(const std::uint8_t* __restrict__ weight,
                            const float* __restrict__ x, int out_dim, int in_dim,
                            EpilogueArgs epilogue, float* __restrict__ y) {
    row_split_block<Unit, Tokens, 1>(weight, x, out_dim, in_dim, epilogue, y,
                                     static_cast<int>(blockIdx.x),
                                     static_cast<int>(blockIdx.y) * Tokens);
}

// Q8_0 has no four-lane lane mapping (a block is one 32-value group and eh_proj
// only decodes), so its narrow rows cannot ride row_split_block; the generic
// warp tile leaves out_dim=32 with one warp per row and four blocks. This block
// is the same one-block-per-row split over Q8_0Block::warp_value: eight warps
// stride the unit stream, one warp_sum per warp and token, a shared
// eight-partial combine, and the shared epilogue store. The reduction order
// differs from the warp tile (the F32 row split's tradeoff); batch and single
// calls use the same order and stay bitwise with each other.
template <int Tokens>
__device__ __forceinline__ void q8_row_split_block(
    const std::uint8_t* __restrict__ weight, const float* __restrict__ x,
    int out_dim, int in_dim, EpilogueArgs epilogue, float* __restrict__ y,
    int row, int first) {
    constexpr int kWarps = kThreadsPerBlock / 32;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int units = in_dim / Q8_0Block::kSize;
    const std::size_t row_bytes =
        static_cast<std::size_t>(units) * Q8_0Block::kBytes;
    const std::uint8_t* row_base =
        weight + static_cast<std::size_t>(row) * row_bytes;
    const float* x_lane =
        x + static_cast<std::size_t>(first) * in_dim + lane;
    __shared__ float partial[kWarps][Tokens];
    float sums[Tokens] = {};
    // Unroll the one-token decode shape so four unit loads are in flight; the
    // wider token tiles already carry Tokens activation loads per unit.
#pragma unroll(Tokens == 1 ? 4 : 1)
    for (int unit_index = warp; unit_index < units; unit_index += kWarps) {
        const float weight_value = Q8_0Block::warp_value(
            row_base + static_cast<std::size_t>(unit_index) * Q8_0Block::kBytes,
            lane, 0);
        const float* x_unit =
            x_lane + static_cast<std::size_t>(unit_index) * Q8_0Block::kSize;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            sums[t] += weight_value * x_unit[static_cast<std::size_t>(t) * in_dim];
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float total = warp_sum(sums[t]);
        if (lane == 0) partial[warp][t] = total;
    }
    __syncthreads();
    if (warp == 0 && lane < Tokens) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) total += partial[w][lane];
        const std::size_t index =
            static_cast<std::size_t>(first + lane) * out_dim + row;
        store_epilogue(total, index, row, epilogue, y);
    }
}

template <int Tokens>
__global__ void __launch_bounds__(kThreadsPerBlock)
    linear_q8_row_split_kernel(const std::uint8_t* __restrict__ weight,
                               const float* __restrict__ x, int out_dim,
                               int in_dim, EpilogueArgs epilogue,
                               float* __restrict__ y) {
    q8_row_split_block<Tokens>(weight, x, out_dim, in_dim, epilogue, y,
                               static_cast<int>(blockIdx.x),
                               static_cast<int>(blockIdx.y) * Tokens);
}

// Two matrices of the same shape over one token tile in a single launch:
// blockIdx.y picks the (weight, epilogue, output) triple, blockIdx.z the tile.
// Both branches run the identical block body, so each output is bitwise with
// the single-matrix kernel. A block carries Rows rows of one matrix at the
// single-row block's 256 threads, so the block shape and its barrier are the
// ones the one-row path was tuned with and only the rows per block change.
template <typename Unit, int Tokens, int Rows>
__global__ void __launch_bounds__(kThreadsPerBlock)
    linear_row_split_pair_kernel(const std::uint8_t* __restrict__ weight0,
                                 const std::uint8_t* __restrict__ weight1,
                                 const float* __restrict__ x, int out_dim,
                                 int in_dim, EpilogueArgs epilogue0,
                                 EpilogueArgs epilogue1, float* __restrict__ y0,
                                 float* __restrict__ y1) {
    chain_wait();
    const int row_block = static_cast<int>(blockIdx.x) * Rows;
    const int first = static_cast<int>(blockIdx.z) * Tokens;
    if (blockIdx.y == 0) {
        row_split_block<Unit, Tokens, Rows>(weight0, x, out_dim, in_dim, epilogue0,
                                            y0, row_block, first);
    } else {
        row_split_block<Unit, Tokens, Rows>(weight1, x, out_dim, in_dim, epilogue1,
                                            y1, row_block, first);
    }
    chain_trigger();
}

template <int Tokens, int Rows>
void launch_row_split_pair(const void* weight0, const void* weight1, const float* x,
                           int out_dim, int in_dim, EpilogueArgs epilogue0,
                           EpilogueArgs epilogue1, float* y0, float* y1,
                           int row_blocks, int tiles) {
    launch_chain(true, kThreadsPerBlock,
        linear_row_split_pair_kernel<F32Tile, Tokens, Rows>,
        dim3(static_cast<unsigned>(row_blocks), 2u,
             static_cast<unsigned>(tiles)),
        static_cast<const std::uint8_t*>(weight0),
        static_cast<const std::uint8_t*>(weight1), x, out_dim, in_dim, epilogue0,
        epilogue1, y0, y1);
}

// One warp of the GDN prologue's Q4_0 blocks: the single-row dp4a tile's body
// for row `o` of `row`. The fused grid lays the two matrices' row blocks end
// to end, so the row arrives here instead of being derived from blockIdx; the
// unit order and warp_sum are the single-row tile's, so the row is bitwise
// with the call this launch replaces.
__device__ __forceinline__ void q4_row_dp4a(
    const std::uint8_t* __restrict__ row, const int8_t* __restrict__ xq,
    const float* __restrict__ xscale, int units, int lane,
    float* __restrict__ y, int o) {
    constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
    constexpr int kUnits = unit_units_per_warp<Q4_0Block>();
    const int lane_in_unit = lane % kLanes;
    float sum = 0.0f;
    for (int unit_index = lane / kLanes; unit_index < units;
         unit_index += kUnits) {
        const std::uint8_t* unit =
            row + static_cast<std::size_t>(unit_index) * Q4_0Block::kBytes;
        int w0;
        int w1;
        int w2;
        int w3;
        float scale;
        Q4_0Block::lane_int8_wide(unit, lane_in_unit, w0, w1, w2, w3, scale);
        // The lane's 16 activation bytes arrive as one aligned int4 at q8 byte
        // 16*half (q8_workspace.cuh).
        const std::int8_t* act_lane =
            xq + static_cast<std::size_t>(unit_index) * Q4_0Block::kSize +
            q8_lane_offset(2 * lane_in_unit);
        const int4 act = q4_wide_activation(act_lane);
        const float act_scale = xscale[unit_index];
        const int dot =
            q4_wide_dp4a(w0, w1, w2, w3, act.x, act.y, act.z, act.w);
        sum = fmaf(static_cast<float>(dot), scale * act_scale, sum);
    }
    const float total = warp_sum(sum);
    if (lane == 0) y[o] = total;
}

// The GDN projection prologue at the one-token decode width: two plain Q4_0
// matrices of different heights and the narrow sigmoid/softplus pair over the
// same activation, in one launch. The 2*narrow_out narrow row blocks ride the
// head of the grid -- they are latency-limited (96 blocks for the deployed
// 48-row F32 pair, 64 blocks for the 9B's 32-row Q8_0 pair) and hide under the
// wide Q4_0 stream instead of serializing ahead of it -- and each runs the same
// narrow row-split block the single-matrix kernel launches: row_split_block
// for F32 (rolled decode loop) or q8_row_split_block for Q8_0, so the fused
// kernel's outputs stay bitwise with the calls it replaces. The Q4_0 row
// blocks follow, one row per warp of a single matrix, the first matrix's
// blocks then the second's: every Q4_0 block then owns the same number of rows
// and takes the same time, so the grid packs into whole waves instead of a
// 2:1 mix of single-row and paired blocks.
template <bool NarrowQ8>
__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSmQ4Decode)
    linear_q4_pair_narrow_pair_kernel(
        const std::uint8_t* __restrict__ wide_weight,
        const std::uint8_t* __restrict__ second_weight,
        const std::uint8_t* __restrict__ sigmoid_weight,
        const std::uint8_t* __restrict__ softplus_weight,
        const float* __restrict__ x, const int8_t* __restrict__ xq,
        const float* __restrict__ xscale, int wide_out, int second_out,
        int narrow_out, int in_dim, EpilogueArgs softplus_args,
        float* __restrict__ wide_y, float* __restrict__ second_y,
        float* __restrict__ sigmoid_y, float* __restrict__ softplus_y) {
    chain_wait();
    const int block = static_cast<int>(blockIdx.x);
    const int narrow_blocks = 2 * narrow_out;
    if (block < narrow_blocks) {
        const bool softplus = block >= narrow_out;
        const std::uint8_t* narrow_weight =
            softplus ? softplus_weight : sigmoid_weight;
        const EpilogueArgs narrow_args =
            softplus ? softplus_args
                     : EpilogueArgs{Epilogue::Sigmoid, nullptr, nullptr, nullptr};
        float* narrow_y = softplus ? softplus_y : sigmoid_y;
        const int row = block - (softplus ? narrow_out : 0);
        if constexpr (NarrowQ8) {
            q8_row_split_block<1>(narrow_weight, x, narrow_out, in_dim,
                                  narrow_args, narrow_y, row, 0);
        } else {
            row_split_block<F32Tile, 1, 1, 1>(narrow_weight, x, narrow_out, in_dim,
                                              narrow_args, narrow_y, row, 0);
        }
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int units = in_dim / Q4_0Block::kSize;
    const std::size_t row_bytes =
        static_cast<std::size_t>(units) * Q4_0Block::kBytes;
    const int wide_blocks =
        (wide_out + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock;
    if (block < narrow_blocks + wide_blocks) {
        const int o = (block - narrow_blocks) * kWarpRowsPerBlock + warp;
        if (o < wide_out) {
            q4_row_dp4a(
                wide_weight + static_cast<std::size_t>(o) * row_bytes, xq,
                xscale, units, lane, wide_y, o);
        }
        return;
    }
    const int o =
        (block - narrow_blocks - wide_blocks) * kWarpRowsPerBlock + warp;
    if (o < second_out) {
        q4_row_dp4a(second_weight + static_cast<std::size_t>(o) * row_bytes,
                    xq, xscale, units, lane, second_y, o);
    }
    chain_trigger();
}

// The grid heads with the 2*narrow_out narrow row blocks, then one block per
// kWarpRowsPerBlock rows of the wide matrix, then one per row block of the
// second matrix.
template <bool NarrowQ8>
void launch_q4_pair_narrow_pair(
    const void* wide_weight, const void* second_weight,
    const void* sigmoid_weight, const void* softplus_weight, const float* x,
    const int8_t* xq, const float* xscale, int wide_out, int second_out,
    int narrow_out, int in_dim, EpilogueArgs softplus_args, float* wide_y,
    float* second_y, float* sigmoid_y, float* softplus_y) {
    const int narrow_blocks = 2 * narrow_out;
    const int wide_blocks =
        (wide_out + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock;
    const int second_blocks =
        (second_out + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock;
    launch_chain(true, kThreadsPerBlock,
        linear_q4_pair_narrow_pair_kernel<NarrowQ8>,
        dim3(static_cast<unsigned>(narrow_blocks + wide_blocks + second_blocks)),
        static_cast<const std::uint8_t*>(wide_weight),
        static_cast<const std::uint8_t*>(second_weight),
        static_cast<const std::uint8_t*>(sigmoid_weight),
        static_cast<const std::uint8_t*>(softplus_weight), x, xq, xscale, wide_out,
        second_out, narrow_out, in_dim, softplus_args, wide_y, second_y, sigmoid_y,
        softplus_y);
}

// The same three-way GDN prologue grid at the multi-token decode widths
// (Tokens 2..4 and the batch width 8): widths 2 and 3 keep the 2*narrow_out F32
// row blocks at the grid head with the Q4 wide wqkv and second z row tiles
// after them; widths 4 and 8 put the Q4 wide/second blocks first and the narrow
// F32 blocks last, so the partial final wave of the width-8 grid is not filled
// with long Q4 blocks. Each narrow block runs row_split_block<F32Tile, Tokens,
// 1, 1, kQ4TileWarps> with the rolled decode loop (four physical warps replay
// eight logical warp partials); each Q4 block runs the shared
// dp4a_tile_generic_tile body over Tokens tokens in four-warp blocks (Rows=2,
// eight rows/block, for widths 2/3/4; Rows=3, twelve rows/block, for width 8)
// under a five-block launch bound (seven for widths 2/4, four for width 8).
// Every output row keeps the per-row reduction order of the dispatches it
// replaces, so the four outputs stay bitwise with them.
template <int Tokens, int Rows = kPairTileRows,
          int MinBlocks = kBlocksPerSmPairTile, int StaticInDim = 0,
          int StaticWide = 0, int StaticSecond = 0, int StaticNarrow = 0>
__global__ void __launch_bounds__(kQ4TileWarps * 32, MinBlocks)
    linear_q4_pair_narrow_pair_tile_kernel(
        const std::uint8_t* __restrict__ wide_weight,
        const std::uint8_t* __restrict__ second_weight,
        const std::uint8_t* __restrict__ sigmoid_weight,
        const std::uint8_t* __restrict__ softplus_weight,
        const float* __restrict__ x, const int8_t* __restrict__ xq,
        const float* __restrict__ xscale, int wide_out_arg, int second_out_arg,
        int narrow_out_arg, int in_dim, EpilogueArgs softplus_args,
        float* __restrict__ wide_y, float* __restrict__ second_y,
        float* __restrict__ sigmoid_y, float* __restrict__ softplus_y) {
    chain_wait();
    const int wide_out = StaticWide != 0 ? StaticWide : wide_out_arg;
    const int second_out = StaticSecond != 0 ? StaticSecond : second_out_arg;
    const int narrow_out = StaticNarrow != 0 ? StaticNarrow : narrow_out_arg;
    constexpr int kRows = Rows;
    constexpr int kUnitUnroll = Tokens == 2 ? 4 : 2;
    constexpr bool kWalkRowPointers = Tokens == 4;
    constexpr bool kNarrowTail = Tokens >= 4;
    const int block = static_cast<int>(blockIdx.x);
    const int narrow_blocks = 2 * narrow_out;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    constexpr int warps = kQ4TileWarps;
    const int rows_per_block = warps * kRows;
    const int wide_blocks = (wide_out + rows_per_block - 1) / rows_per_block;
    const int second_blocks =
        (second_out + rows_per_block - 1) / rows_per_block;
    const int q4_blocks = wide_blocks + second_blocks;
    const bool narrow = kNarrowTail ? block >= q4_blocks : block < narrow_blocks;
    if (narrow) {
        const int narrow_block = kNarrowTail ? block - q4_blocks : block;
        const bool softplus = narrow_block >= narrow_out;
        const std::uint8_t* narrow_weight =
            softplus ? softplus_weight : sigmoid_weight;
        const EpilogueArgs narrow_args =
            softplus ? softplus_args
                     : EpilogueArgs{Epilogue::Sigmoid, nullptr, nullptr, nullptr};
        float* narrow_y = softplus ? softplus_y : sigmoid_y;
        row_split_block<F32Tile, Tokens, 1, 1, kQ4TileWarps>(
            narrow_weight, x, narrow_out, in_dim, narrow_args, narrow_y,
            narrow_block - (softplus ? narrow_out : 0), 0);
        return;
    }
    const int local = kNarrowTail ? block : block - narrow_blocks;
    if (local < wide_blocks) {
        constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
        const WarpTile<kRows, Tokens> tile{
            lane, lane % kLanes, lane / kLanes,
            (local * warps + warp) * kRows, 0};
        dp4a_tile_generic_tile<Q4_0Block, Tokens, kRows, kUnitUnroll,
                               kWalkRowPointers, StaticInDim>(
            wide_weight, xq, xscale, wide_out, in_dim, {}, wide_y, tile);
        return;
    }
    constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
    const WarpTile<kRows, Tokens> tile{
        lane, lane % kLanes, lane / kLanes,
        ((local - wide_blocks) * warps + warp) * kRows, 0};
    dp4a_tile_generic_tile<Q4_0Block, Tokens, kRows, kUnitUnroll,
                           kWalkRowPointers, StaticInDim>(
        second_weight, xq, xscale, second_out, in_dim, {}, second_y, tile);
    chain_trigger();
}

template <int Tokens, int Rows = kPairTileRows,
          int MinBlocks = kBlocksPerSmPairTile>
void launch_q4_pair_narrow_pair_tile(
    const void* wide_weight, const void* second_weight,
    const void* sigmoid_weight, const void* softplus_weight, const float* x,
    const int8_t* xq, const float* xscale, int wide_out, int second_out,
    int narrow_out, int in_dim, EpilogueArgs softplus_args, float* wide_y,
    float* second_y, float* sigmoid_y, float* softplus_y) {
    const int narrow_blocks = 2 * narrow_out;
    const int rows_per_block = kQ4TileWarps * Rows;
    const int wide_blocks = (wide_out + rows_per_block - 1) / rows_per_block;
    const int second_blocks =
        (second_out + rows_per_block - 1) / rows_per_block;
    // The deployed width-2 GDN prologue shape pins all three output dims so the
    // block layout and per-tile out_dim arguments fold; other widths and shapes
    // stay on the generic kernel.
    if (in_dim == 5120 && Tokens == 2 && wide_out == 10240 &&
        second_out == 6144 && narrow_out == 48) {
        launch_chain(true, dim3(kQ4TileWarps * 32),
            linear_q4_pair_narrow_pair_tile_kernel<Tokens, Rows, MinBlocks,
                                                   5120, 10240, 6144, 48>,
            dim3(static_cast<unsigned>(narrow_blocks + wide_blocks +
                                       second_blocks)),
            static_cast<const std::uint8_t*>(wide_weight),
            static_cast<const std::uint8_t*>(second_weight),
            static_cast<const std::uint8_t*>(sigmoid_weight),
            static_cast<const std::uint8_t*>(softplus_weight), x, xq, xscale,
            wide_out, second_out, narrow_out, in_dim, softplus_args, wide_y,
            second_y, sigmoid_y, softplus_y);
    } else if (in_dim == 5120) {
        launch_chain(true, dim3(kQ4TileWarps * 32),
            linear_q4_pair_narrow_pair_tile_kernel<Tokens, Rows, MinBlocks,
                                                   5120>,
            dim3(static_cast<unsigned>(narrow_blocks + wide_blocks +
                                       second_blocks)),
            static_cast<const std::uint8_t*>(wide_weight),
            static_cast<const std::uint8_t*>(second_weight),
            static_cast<const std::uint8_t*>(sigmoid_weight),
            static_cast<const std::uint8_t*>(softplus_weight), x, xq, xscale,
            wide_out, second_out, narrow_out, in_dim, softplus_args, wide_y,
            second_y, sigmoid_y, softplus_y);
    } else {
        launch_chain(true, dim3(kQ4TileWarps * 32),
            linear_q4_pair_narrow_pair_tile_kernel<Tokens, Rows, MinBlocks, 0>,
            dim3(static_cast<unsigned>(narrow_blocks + wide_blocks +
                                       second_blocks)),
            static_cast<const std::uint8_t*>(wide_weight),
            static_cast<const std::uint8_t*>(second_weight),
            static_cast<const std::uint8_t*>(sigmoid_weight),
            static_cast<const std::uint8_t*>(softplus_weight), x, xq, xscale,
            wide_out, second_out, narrow_out, in_dim, softplus_args, wide_y,
            second_y, sigmoid_y, softplus_y);
    }
}

void launch_q4_pair_narrow_pair_width(
    int seq, const void* wide_weight, const void* second_weight,
    const void* sigmoid_weight, const void* softplus_weight, const float* x,
    const int8_t* xq, const float* xscale, int wide_out, int second_out,
    int narrow_out, int in_dim, EpilogueArgs softplus_args, float* wide_y,
    float* second_y, float* sigmoid_y, float* softplus_y) {
    switch (seq) {
        case 2:
            launch_q4_pair_narrow_pair_tile<2, kPairTileRows, 7>(
                wide_weight, second_weight, sigmoid_weight, softplus_weight, x,
                xq, xscale, wide_out, second_out, narrow_out, in_dim,
                softplus_args, wide_y, second_y, sigmoid_y, softplus_y);
            break;
        case 3:
            launch_q4_pair_narrow_pair_tile<3>(
                wide_weight, second_weight, sigmoid_weight, softplus_weight, x,
                xq, xscale, wide_out, second_out, narrow_out, in_dim,
                softplus_args, wide_y, second_y, sigmoid_y, softplus_y);
            break;
        case 4:
        default:
            launch_q4_pair_narrow_pair_tile<4, kPairTileRows, 7>(
                wide_weight, second_weight, sigmoid_weight, softplus_weight, x,
                xq, xscale, wide_out, second_out, narrow_out, in_dim,
                softplus_args, wide_y, second_y, sigmoid_y, softplus_y);
            break;
        case 8:
            launch_q4_pair_narrow_pair_tile<8, 3, 4>(
                wide_weight, second_weight, sigmoid_weight, softplus_weight, x,
                xq, xscale, wide_out, second_out, narrow_out, in_dim,
                softplus_args, wide_y, second_y, sigmoid_y, softplus_y);
            break;
    }
}

// Three plain Q4_0 matrices over one prepared q8 activation at the one-token
// decode width: one row per warp of one matrix, the first matrix's row blocks
// then the second's then the third's. Every block then owns the same number of
// rows and takes the same time, so the whole grid packs into uniform waves;
// each row runs q4_row_dp4a, the single-row tile's body, so all three outputs
// are bitwise with the calls this launch replaces.
__global__ void __launch_bounds__(kThreadsPerBlock, kBlocksPerSmDecode)
    linear_q4_triple_kernel(const std::uint8_t* __restrict__ first_weight,
                            const std::uint8_t* __restrict__ second_weight,
                            const std::uint8_t* __restrict__ third_weight,
                            const int8_t* __restrict__ xq,
                            const float* __restrict__ xscale, int first_out,
                            int second_out, int third_out, int in_dim,
                            float* __restrict__ first_y,
                            float* __restrict__ second_y,
                            float* __restrict__ third_y) {
    chain_wait();
    const int block = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int units = in_dim / Q4_0Block::kSize;
    const std::size_t row_bytes =
        static_cast<std::size_t>(units) * Q4_0Block::kBytes;
    const int first_blocks =
        (first_out + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock;
    if (block < first_blocks) {
        const int o = block * kWarpRowsPerBlock + warp;
        if (o < first_out) {
            q4_row_dp4a(first_weight + static_cast<std::size_t>(o) * row_bytes,
                        xq, xscale, units, lane, first_y, o);
        }
        return;
    }
    const int second_blocks =
        (second_out + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock;
    if (block < first_blocks + second_blocks) {
        const int o = (block - first_blocks) * kWarpRowsPerBlock + warp;
        if (o < second_out) {
            q4_row_dp4a(second_weight + static_cast<std::size_t>(o) * row_bytes,
                        xq, xscale, units, lane, second_y, o);
        }
        return;
    }
    const int o =
        (block - first_blocks - second_blocks) * kWarpRowsPerBlock + warp;
    if (o < third_out) {
        q4_row_dp4a(third_weight + static_cast<std::size_t>(o) * row_bytes, xq,
                    xscale, units, lane, third_y, o);
    }
    chain_trigger();
}

// The grid heads with one row block per kWarpRowsPerBlock rows of the first
// matrix, then the second's, then the third's.
void launch_q4_triple(const void* first_weight, const void* second_weight,
                      const void* third_weight, const int8_t* xq,
                      const float* xscale, int first_out, int second_out,
                      int third_out, int in_dim, float* first_y, float* second_y,
                      float* third_y) {
    const int first_blocks =
        (first_out + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock;
    const int second_blocks =
        (second_out + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock;
    const int third_blocks =
        (third_out + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock;
    launch_chain(true, kThreadsPerBlock,
        linear_q4_triple_kernel,
        dim3(static_cast<unsigned>(first_blocks + second_blocks + third_blocks)),
        static_cast<const std::uint8_t*>(first_weight),
        static_cast<const std::uint8_t*>(second_weight),
        static_cast<const std::uint8_t*>(third_weight), xq, xscale, first_out,
        second_out, third_out, in_dim, first_y, second_y, third_y);
}

// The same three-way attention prologue grid at the multi-token decode widths
// (Tokens 2..4 and the batch width 8): the first_out wq row blocks, then the
// second_out wk and third_out wv row blocks, each running the Rows=4 Q4_0 tile
// body over Tokens tokens from dp4a_tile_generic_tile. Every output row keeps
// the per-row reduction order of the dispatches it replaces, so wq/wk/wv stay
// bitwise with them while the pair's activation reads drop fourfold. The block
// width is a template parameter so the decode launch can use four-warp CTAs
// with CtaWarps * kRows rows per block.
template <int Tokens, int CtaWarps = kWarpRowsPerBlock,
          int MinBlocks = kBlocksPerSmRows, int StaticInDim = 0,
          int StaticFirst = 0, int StaticSecond = 0, int StaticThird = 0>
__global__ void __launch_bounds__(CtaWarps * 32, MinBlocks)
    linear_q4_triple_tile_kernel(const std::uint8_t* __restrict__ first_weight,
                                 const std::uint8_t* __restrict__ second_weight,
                                 const std::uint8_t* __restrict__ third_weight,
                                 const int8_t* __restrict__ xq,
                                 const float* __restrict__ xscale,
                                 int first_out_arg, int second_out_arg,
                                 int third_out_arg, int in_dim,
                                 float* __restrict__ first_y,
                                 float* __restrict__ second_y,
                                 float* __restrict__ third_y) {
    chain_wait();
    const int first_out = StaticFirst != 0 ? StaticFirst : first_out_arg;
    const int second_out = StaticSecond != 0 ? StaticSecond : second_out_arg;
    const int third_out = StaticThird != 0 ? StaticThird : third_out_arg;
    constexpr int kRows = kRowsPerWarp;
    const int block = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int rows_per_block = CtaWarps * kRows;
    const int first_blocks = (first_out + rows_per_block - 1) / rows_per_block;
    if (block < first_blocks) {
        constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
        const WarpTile<kRows, Tokens> tile{
            lane, lane % kLanes, lane / kLanes,
            (block * CtaWarps + warp) * kRows, 0};
        dp4a_tile_generic_tile<Q4_0Block, Tokens, kRows, 2, false,
                               StaticInDim, StaticFirst,
                               (StaticFirst != 0 &&
                                StaticFirst % (CtaWarps * kRows) == 0)>(
            first_weight, xq, xscale, first_out, in_dim, {}, first_y, tile);
        return;
    }
    const int second_blocks =
        (second_out + rows_per_block - 1) / rows_per_block;
    const int local = block - first_blocks;
    if (local < second_blocks) {
        constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
        const WarpTile<kRows, Tokens> tile{
            lane, lane % kLanes, lane / kLanes,
            (local * CtaWarps + warp) * kRows, 0};
        dp4a_tile_generic_tile<Q4_0Block, Tokens, kRows, 2, false,
                               StaticInDim, StaticSecond,
                               (StaticSecond != 0 &&
                                StaticSecond % (CtaWarps * kRows) == 0)>(
            second_weight, xq, xscale, second_out, in_dim, {}, second_y, tile);
        return;
    }
    constexpr int kLanes = unit_lanes_per_unit<Q4_0Block>();
    const WarpTile<kRows, Tokens> tile{
        lane, lane % kLanes, lane / kLanes,
        ((local - second_blocks) * CtaWarps + warp) * kRows, 0};
    dp4a_tile_generic_tile<Q4_0Block, Tokens, kRows, 2, false,
                           StaticInDim, StaticThird,
                           (StaticThird != 0 &&
                            StaticThird % (CtaWarps * kRows) == 0)>(
        third_weight, xq, xscale, third_out, in_dim, {}, third_y, tile);
    chain_trigger();
}

template <int Tokens, int MinBlocks = kBlocksPerSmTripleTile>
void launch_q4_triple_tile(const void* first_weight, const void* second_weight,
                           const void* third_weight, const int8_t* xq,
                           const float* xscale, int first_out, int second_out,
                           int third_out, int in_dim, float* first_y,
                           float* second_y, float* third_y) {
    const int rows_per_block = kQ4TileWarps * kRowsPerWarp;
    const int first_blocks = (first_out + rows_per_block - 1) / rows_per_block;
    const int second_blocks =
        (second_out + rows_per_block - 1) / rows_per_block;
    const int third_blocks = (third_out + rows_per_block - 1) / rows_per_block;
    if (in_dim == 5120) {
        if constexpr (Tokens == 4 || Tokens == kTokensPerWarp) {
            if (first_out == 12288 && second_out == 1024 &&
                third_out == 1024) {
                launch_chain(true, dim3(kQ4TileWarps * 32),
                    linear_q4_triple_tile_kernel<Tokens, kQ4TileWarps,
                                                 MinBlocks, 5120, 12288,
                                                 1024, 1024>,
                    dim3(static_cast<unsigned>(first_blocks + second_blocks +
                                               third_blocks)),
                    static_cast<const std::uint8_t*>(first_weight),
                    static_cast<const std::uint8_t*>(second_weight),
                    static_cast<const std::uint8_t*>(third_weight), xq, xscale,
                    first_out, second_out, third_out, in_dim, first_y,
                    second_y, third_y);
                return;
            }
        }
        launch_chain(true, dim3(kQ4TileWarps * 32),
            linear_q4_triple_tile_kernel<Tokens, kQ4TileWarps, MinBlocks,
                                         5120>,
            dim3(static_cast<unsigned>(first_blocks + second_blocks +
                                       third_blocks)),
            static_cast<const std::uint8_t*>(first_weight),
            static_cast<const std::uint8_t*>(second_weight),
            static_cast<const std::uint8_t*>(third_weight), xq, xscale,
            first_out, second_out, third_out, in_dim, first_y, second_y,
            third_y);
    } else {
        launch_chain(true, dim3(kQ4TileWarps * 32),
            linear_q4_triple_tile_kernel<Tokens, kQ4TileWarps, MinBlocks, 0>,
            dim3(static_cast<unsigned>(first_blocks + second_blocks +
                                       third_blocks)),
            static_cast<const std::uint8_t*>(first_weight),
            static_cast<const std::uint8_t*>(second_weight),
            static_cast<const std::uint8_t*>(third_weight), xq, xscale,
            first_out, second_out, third_out, in_dim, first_y, second_y,
            third_y);
    }
}

void launch_q4_triple_width(int seq, const void* first_weight,
                            const void* second_weight, const void* third_weight,
                            const int8_t* xq, const float* xscale, int first_out,
                            int second_out, int third_out, int in_dim,
                            float* first_y, float* second_y, float* third_y) {
    switch (seq) {
        case 2:
            launch_q4_triple_tile<2, 8>(first_weight, second_weight,
                                        third_weight, xq, xscale, first_out,
                                        second_out, third_out, in_dim, first_y,
                                        second_y, third_y);
            break;
        case 3:
            launch_q4_triple_tile<3>(first_weight, second_weight, third_weight,
                                     xq, xscale, first_out, second_out,
                                     third_out, in_dim, first_y, second_y,
                                     third_y);
            break;
        case 8:
            launch_q4_triple_tile<8>(first_weight, second_weight, third_weight,
                                     xq, xscale, first_out, second_out,
                                     third_out, in_dim, first_y, second_y,
                                     third_y);
            break;
        default:
            launch_q4_triple_tile<4>(first_weight, second_weight, third_weight,
                                     xq, xscale, first_out, second_out,
                                     third_out, in_dim, first_y, second_y,
                                     third_y);
            break;
    }
}

template <typename Unit, int Tokens, int Rows = 1>
void launch_tile(const void* weight, const float* x, int tokens, int out_dim,
                 int in_dim, EpilogueArgs epilogue, float* y) {
    if constexpr (kRowSplitLanePath<Unit> && Rows == 1) {
        if (row_split_lane_path<Unit>(out_dim)) {
            linear_row_split_kernel<Unit, Tokens>
                <<<dim3(static_cast<unsigned>(out_dim),
                        static_cast<unsigned>(tokens / Tokens)), kThreadsPerBlock>>>(
                    static_cast<const std::uint8_t*>(weight), x, out_dim, in_dim,
                    epilogue, y);
            return;
        }
    }
    // Q8_0 has no lane path, so its narrow rows run the dedicated warp_value
    // row split under the same out_dim envelope.
    if constexpr (std::is_same_v<Unit, Q8_0Block> && Rows == 1) {
        if (out_dim <= kNarrowRowMaxOutDim) {
            linear_q8_row_split_kernel<Tokens>
                <<<dim3(static_cast<unsigned>(out_dim),
                        static_cast<unsigned>(tokens / Tokens)), kThreadsPerBlock>>>(
                    static_cast<const std::uint8_t*>(weight), x, out_dim, in_dim,
                    epilogue, y);
            return;
        }
    }
    if constexpr (std::is_same_v<Unit, Q6_KBlock> && Rows > 1) {
        launch_chain(true, dim3(kQ6kTileWarps * 32),
            linear_warp_kernel<Unit, Tokens, Rows, kQ6kTileWarps>,
            tile_grid<Tokens, Rows, kQ6kTileWarps>(tokens, out_dim),
            static_cast<const std::uint8_t*>(weight), x, out_dim, in_dim,
            epilogue, y);
    } else {
        launch_chain(true, kThreadsPerBlock,
            linear_warp_kernel<Unit, Tokens, Rows>, tile_grid<Tokens, Rows>(tokens, out_dim),
            static_cast<const std::uint8_t*>(weight), x, out_dim, in_dim, epilogue, y);
    }
}

// Launches one token segment through the q4/Q5_K dp4a kernels or the unit's
// f32 lane kernel, advancing the activation and epilogue pointers by `done`
// tokens.
template <typename Unit, int Tokens, int Rows = 1>
void launch_segment(const void* weight, const float* chunk_x, const int8_t* q8_values,
                    const float* q8_scales, int done, int tokens, int out_dim,
                    int in_dim, EpilogueArgs epilogue, float* y,
                    bool terms_ready = false) {
    const int q8_units = in_dim / kQ8BlockValues;
    const int8_t* q8 =
        q8_values + static_cast<std::size_t>(done) * in_dim;
    const float* scales =
        q8_scales + static_cast<std::size_t>(done) * q8_units;
    if constexpr (std::is_same_v<Unit, Q5_KBlock>) {
        // The plane is indexed like the values: flat 32-value block over the
        // quantized rows, so a tail launch starts at its own token row.
        float2* terms =
            q8_workspace.min_terms + static_cast<std::size_t>(done) * q8_units;
        launch_q5k_dp4a_tile<Tokens>(weight, q8, scales, terms, tokens, out_dim,
                                     in_dim, epilogue, y, terms_ready);
    } else if constexpr (kQ4Dp4a<Unit>) {
        launch_q4_dp4a_tile<Unit, Tokens, Rows>(weight, q8, scales, tokens, out_dim,
                                                in_dim, epilogue, y);
    } else {
        launch_tile<Unit, Tokens, Rows>(
            weight, chunk_x + static_cast<std::size_t>(done) * in_dim, tokens, out_dim,
            in_dim, epilogue, y);
    }
}

// One remainder launch of `remainder` tokens (1..7) at a compile-time width.
// Width 1 is the B=1 decode shape and always runs one row per warp.
template <typename Unit, int Rows>
void launch_tail(int remainder, const void* weight, const float* chunk_x,
                 const int8_t* q8_values, const float* q8_scales, int done,
                 int out_dim, int in_dim, EpilogueArgs epilogue, float* y,
                 bool terms_ready = false) {
    switch (remainder) {
        case 1:
            launch_segment<Unit, 1>(weight, chunk_x, q8_values, q8_scales, done,
                                    remainder, out_dim, in_dim, epilogue, y,
                                    terms_ready);
            break;
        case 2:
            // The width-2 Q6_K decode tail runs the two-row packed tile; the
            // width-2 Q4_1 decode tail uses the Rows=3 four-warp tile on the
            // narrow 5120-row grids, while Q4_0 width 2 runs the Rows=4 tile
            // there and wider outputs keep Rows=4 for both.
            if constexpr (std::is_same_v<Unit, Q6_KBlock>) {
                launch_segment<Unit, 2, 2>(
                    weight, chunk_x, q8_values, q8_scales, done, remainder,
                    out_dim, in_dim, epilogue, y, terms_ready);
            } else if constexpr (kQ4Dp4a<Unit> && Rows == kRowsPerWarp) {
                if constexpr (std::is_same_v<Unit, Q4_0Block>) {
                    launch_segment<Unit, 2, Rows>(
                        weight, chunk_x, q8_values, q8_scales, done, remainder,
                        out_dim, in_dim, epilogue, y, terms_ready);
                } else if (narrow_rows3(out_dim)) {
                    launch_segment<Unit, 2, 3>(
                        weight, chunk_x, q8_values, q8_scales, done, remainder,
                        out_dim, in_dim, epilogue, y, terms_ready);
                } else {
                    launch_segment<Unit, 2, Rows>(
                        weight, chunk_x, q8_values, q8_scales, done, remainder,
                        out_dim, in_dim, epilogue, y, terms_ready);
                }
            } else {
                launch_segment<Unit, 2, Rows>(
                    weight, chunk_x, q8_values, q8_scales, done, remainder,
                    out_dim, in_dim, epilogue, y, terms_ready);
            }
            break;
        case 3:
            launch_segment<Unit, 3, Rows>(weight, chunk_x, q8_values, q8_scales,
                                          done, remainder, out_dim, in_dim, epilogue,
                                          y, terms_ready);
            break;
        case 4:
            // The width-4 Q6_K decode tail runs the four-row packed tile on
            // the four-warp CTA (16 rows/block, 15520 blocks at the lm_head);
            // the width-4 Q4 decode tail uses the Rows=3 tile: 12 rows per
            // four-warp block fills the 5120-row grid's resident slots (427 of
            // 456) where Rows=4 leaves it at 0.70 waves.
            if constexpr (std::is_same_v<Unit, Q6_KBlock>) {
                launch_segment<Unit, 4, 4>(
                    weight, chunk_x, q8_values, q8_scales, done, remainder,
                    out_dim, in_dim, epilogue, y, terms_ready);
            } else if constexpr (kQ4Dp4a<Unit> && Rows == kRowsPerWarp) {
                launch_segment<Unit, 4, 3>(
                    weight, chunk_x, q8_values, q8_scales, done, remainder,
                    out_dim, in_dim, epilogue, y, terms_ready);
            } else {
                launch_segment<Unit, 4, Rows>(
                    weight, chunk_x, q8_values, q8_scales, done, remainder,
                    out_dim, in_dim, epilogue, y, terms_ready);
            }
            break;
        case 5:
            launch_segment<Unit, 5, Rows>(weight, chunk_x, q8_values, q8_scales,
                                          done, remainder, out_dim, in_dim, epilogue,
                                          y, terms_ready);
            break;
        case 6:
            launch_segment<Unit, 6, Rows>(weight, chunk_x, q8_values, q8_scales,
                                          done, remainder, out_dim, in_dim, epilogue,
                                          y, terms_ready);
            break;
        default:
            launch_segment<Unit, 7, Rows>(weight, chunk_x, q8_values, q8_scales,
                                          done, remainder, out_dim, in_dim, epilogue,
                                          y, terms_ready);
            break;
    }
}

template <typename Unit>
bool launch_warp(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                 EpilogueArgs epilogue, float* y, bool reuse_prepared = false,
                 bool secondary_workspace = false) {
    if (in_dim % Unit::kSize != 0) return false;
    // Q4_0, Q4_1 and Q5_K quantize every activation row to int8 once per call, so a
    // token's linear result is independent of how many tokens share the launch.
    // A prepared Q4Activation handle stays valid across these fills only while
    // the caller keeps feeding the same activation (the model's projection
    // blocks do); a different activation must refill through rms_norm_q4 or
    // rms_norm_silu_mul_q8.
    constexpr bool kQuantized = kQ8Dp4a<Unit>;
    // A live prepared Q5_K handle with terms from rms_norm_silu_mul_q8 already
    // carries the min-term plane, so the multi-token pass below is skipped.
    const bool terms_ready = std::is_same_v<Unit, Q5_KBlock> && reuse_prepared;
    for (int begin = 0; begin < seq; begin += kMaxSeqChunk) {
        const int count = std::min(kMaxSeqChunk, seq - begin);
        const int full = count - count % kTokensPerWarp;
        const int remainder = count - full;
        const float* chunk_x =
            reuse_prepared ? nullptr : x + static_cast<std::size_t>(begin) * in_dim;
        EpilogueArgs chunk_args = epilogue;
        EpilogueArgs tail_args = epilogue;
        if (epilogue.data != nullptr) {
            chunk_args.data =
                epilogue.data + static_cast<std::size_t>(begin) * out_dim;
            tail_args.data = chunk_args.data + static_cast<std::size_t>(full) * out_dim;
        }
        float* chunk_y = y + static_cast<std::size_t>(begin) * out_dim;
        // A prepared activation was quantized whole, so each chunk reads its
        // own token rows; otherwise this chunk is quantized into the base.
        const int q8_base = reuse_prepared ? begin : 0;
        if constexpr (kQuantized) {
            // Only a one-token launch reads the plane the quantizer can fill;
            // every wider width builds its own, so the store rides along only
            // when it will be read.
            const bool fill_terms =
                std::is_same_v<Unit, Q5_KBlock> && remainder == 1;
            if (!reuse_prepared &&
                !quantize_q8_rows(chunk_x, count, in_dim, fill_terms)) {
                return false;
            }
        }
        // A prepared handle from the fused gate/up epilogue names the secondary
        // workspace; every other fill reads the primary one.
        const bool use_secondary = reuse_prepared && secondary_workspace;
        const int8_t* q8_values =
            use_secondary ? q8_secondary_workspace.values : q8_workspace.values;
        const float* q8_scales =
            use_secondary ? q8_secondary_workspace.scales : q8_workspace.scales;
        // Row tiling needs a unit whose activation read is shared across the
        // rows it computes: the q4 dp4a tiles read the q8 workspace and always
        // can; Q5_K's tile is fixed at one row; the packed Q6_K full width
        // runs its four-row tile; the lane path can when its token tile fits
        // the lane registers.
        constexpr int kFullRows =
            (kQ4Dp4a<Unit> || kTokensPerWarp <= Unit::kLaneMaxTokens ||
             std::is_same_v<Unit, Q6_KBlock>)
                ? kRowsPerWarp
                : 1;
        // Remainders 2..7 on the Q4 dp4a units share the full tile's rows;
        // width 1 is the B=1 decode shape and keeps one row per warp.
        constexpr int kTailRows = kQ4Dp4a<Unit> ? kRowsPerWarp : 1;
        if (full > 0) {
            if (kFullRows > 1 && !std::is_same_v<Unit, Q6_KBlock> &&
                full_tile_rows(out_dim) == 1) {
                launch_segment<Unit, kTokensPerWarp, 1>(
                    weight, chunk_x, q8_values, q8_scales, q8_base, full, out_dim,
                    in_dim, chunk_args, chunk_y, terms_ready);
            } else {
                launch_segment<Unit, kTokensPerWarp, kFullRows>(
                    weight, chunk_x, q8_values, q8_scales, q8_base, full, out_dim,
                    in_dim, chunk_args, chunk_y, terms_ready);
            }
        }
        // The remainder runs one compile-time width per call, so each weight row
        // is read once. Q4 remainders reuse the full tile's rows under the same
        // occupancy gate; the one-row fallback is the bitwise reference.
        if (remainder > 0) {
            const int tail_done = q8_base + full;
            float* tail_y = chunk_y + static_cast<std::size_t>(full) * out_dim;
            if (kTailRows > 1 && full_tile_rows(out_dim) > 1) {
                launch_tail<Unit, kTailRows>(remainder, weight, chunk_x, q8_values,
                                             q8_scales, tail_done, out_dim, in_dim,
                                             tail_args, tail_y, terms_ready);
            } else {
                launch_tail<Unit, 1>(remainder, weight, chunk_x, q8_values,
                                     q8_scales, tail_done, out_dim, in_dim,
                                     tail_args, tail_y, terms_ready);
            }
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return launch_ok();
}

// The prepared-activation liveness contract, shared by every entry that can
// reuse a Q4 activation so the condition cannot drift between them: a null
// handle is live (nothing to validate), a zero generation is dead (never handed
// out), and a live handle must carry the current workspace generation plus this
// call's seq and in_dim. The pair shims fold it into their fuse condition and
// the dispatches reject on `!prepared_is_live`.
bool prepared_is_live(const Q4Activation* prepared, int seq, int in_dim) {
    if (prepared == nullptr) return true;
    if (prepared->generation == 0 || prepared->seq != seq ||
        prepared->in_dim != in_dim) {
        return false;
    }
    const std::uint64_t current = prepared->secondary
                                      ? q8_secondary_workspace.generation
                                      : q8_workspace.generation;
    return prepared->generation == current;
}

// The token width both pair shims fuse with: the largest tile that divides seq,
// so every batch width fuses (the tail widths the single path already carries
// cover the c=1/2/4 legs and the serial step). Shared so the two pairs can
// never pick different widths for the same seq; each pair's contract is
// bitwise with the singles per width, so a divergence would fail there.
constexpr int pair_width(int seq) {
    return seq % kTokensPerWarp == 0 ? kTokensPerWarp
           : seq % 4 == 0            ? 4
           : seq % 2 == 0            ? 2
                                     : 1;
}

// Expands the width onto the matching compile-time tile. Each shim keeps its
// own kernel launch and fallback; only the width -> arm mapping is shared.
template <typename Launch>
void dispatch_pair_width(int width, Launch&& launch) {
    switch (width) {
        case kTokensPerWarp:
            launch(std::integral_constant<int, kTokensPerWarp>{});
            break;
        case 4:
            launch(std::integral_constant<int, 4>{});
            break;
        case 2:
            launch(std::integral_constant<int, 2>{});
            break;
        default:
            launch(std::integral_constant<int, 1>{});
            break;
    }
}

// The narrow sigmoid/softplus pair's single-launch route: an F32 weight on the
// narrow row-split path at a seq that fits one chunk. Shared with the fused GDN
// prologue entry so it hands its narrow leg to the pair only when the pair
// takes this launch instead of its two dispatches; the pair's own pointer and
// prepared-handle gates stay in the entry.
bool narrow_pair_single_launch(std::int32_t w_type, int seq, int out_dim) {
    return w_type == kTypeF32 && row_split_lane_path<F32Tile>(out_dim) &&
           seq > 0 && seq <= kMaxSeqChunk;
}

// The fused gate/up entry may be called without a gate buffer: the MLP consumes
// only the f16 handoff, and the fused route skips the gate store. Its fallback
// (non-arm builds, decode widths, non-Q4_0 types) still needs the gate tensor
// for the SiluMul link, so this thread-local grow-only buffer fills in. Growth
// doubles like the q8 workspace so a per-layer shape sequence reallocates
// O(log max) times.
struct GateScratch {
    void* data = nullptr;
    std::size_t capacity = 0;
};
thread_local GateScratch gate_scratch;

float* reserve_gate_scratch(std::size_t bytes) {
    if (bytes > gate_scratch.capacity) {
        std::size_t capacity =
            gate_scratch.capacity == 0 ? bytes : gate_scratch.capacity;
        while (capacity < bytes) capacity *= 2;
        if (gate_scratch.data != nullptr) (void)cudaFree(gate_scratch.data);
        gate_scratch.data = nullptr;
        gate_scratch.capacity = 0;
        if (cudaMalloc(&gate_scratch.data, capacity) != cudaSuccess) {
            gate_scratch.data = nullptr;
            return nullptr;
        }
        gate_scratch.capacity = capacity;
    }
    return static_cast<float*>(gate_scratch.data);
}

bool valid_epilogue(const EpilogueArgs& epilogue) {
    switch (epilogue.kind) {
        case Epilogue::None:
        case Epilogue::Sigmoid:
            return true;
        case Epilogue::Residual:
        case Epilogue::SiluMul:
            return epilogue.data != nullptr;
        case Epilogue::SoftplusAffine:
            return epilogue.bias != nullptr && epilogue.scale != nullptr;
    }
    return false;
}

// sm_86 (compute capability 8.x) is where the mma.sync int8 tensor pipe is
// the full-rate path; sm_90 needs wgmma, so the arm declines there and the
// plan falls back to Default.
bool mma_sync_device() {
    static const bool ok = [] {
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return false;
        int major = 0;
        int minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                   device) != cudaSuccess) {
            return false;
        }
        if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                   device) != cudaSuccess) {
            return false;
        }
        return major == 8 && minor == 6;
    }();
    return ok;
}

// The MmaSyncQ4Sm86 arm: Q4_0 weights only, 32-aligned in_dim, seq up to one
// launch chunk. The activation is quantized into the q8 workspace (or reused
// through a live prepared handle validated by prepared_is_live) and the
// 32-row x 64-token block tile (two warps splitting the tokens) runs
// linear_q4_mma_sync_kernel. Returns Unsupported for anything else so the
// dispatcher keeps the Default dp4a path.
Status mma_sync_q4_arm(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim,
                       EpilogueArgs epilogue, float* y,
                       const Q4Activation* prepared) {
    if (w_type != kTypeQ4_0 || in_dim % Q4_0Block::kSize != 0 || seq <= 0 ||
        seq > kMaxMmaSeq || out_dim <= 0) {
        return Status::Unsupported;
    }
    if (!mma_sync_device()) return Status::Unsupported;
    if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
        return Status::Error;
    }
    const bool secondary = prepared != nullptr && prepared->secondary;
    const int8_t* q8_values =
        secondary ? q8_secondary_workspace.values : q8_workspace.values;
    const float* q8_scales =
        secondary ? q8_secondary_workspace.scales : q8_workspace.scales;
    const int row_blocks =
        (out_dim + kMmaRowsPerBlock - 1) / kMmaRowsPerBlock;
    const int token_tiles = (seq + kMmaBlockTokens - 1) / kMmaBlockTokens;
    const dim3 grid(static_cast<unsigned>(token_tiles),
                    static_cast<unsigned>(row_blocks));
    launch_chain(true, dim3(kMmaWarps * 32),
                 linear_q4_mma_sync_kernel<kBlocksPerSmMma>, grid,
                 static_cast<const std::uint8_t*>(weight), q8_values, q8_scales,
                 seq, out_dim, in_dim, epilogue, y);
    return finish_launch();
}

Status dispatch_linear(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, EpilogueArgs epilogue,
                       float* y, const Q4Activation* prepared = nullptr,
                       const F16Activation* prepared_f16 = nullptr) {
    if (!valid_epilogue(epilogue)) return Status::Error;
    if (!prepared_is_live(prepared, seq, in_dim)) return Status::Error;
    const plan::Arm arm =
        plan::lookup({plan::Op::Linear, w_type, seq, out_dim, in_dim,
                      static_cast<std::int32_t>(epilogue.kind)});
    if (arm == plan::Arm::MmaSyncQ4Sm86) {
        const Status status =
            mma_sync_q4_arm(weight, w_type, x, seq, out_dim, in_dim, epilogue, y,
                            prepared);
        if (status != Status::Unsupported) {
            plan::note(arm);
            return status;
        }
    }
#if defined(INSTINCT_WITH_CROQTILE)
    if (arm == plan::Arm::CroqTileQ4Wgmma) {
        const Status status =
            croqtile::linear_arm(weight, w_type, x, seq, out_dim, in_dim,
                                 epilogue, y, prepared, prepared_f16);
        // Unsupported means the arm does not cover this shape/device; fall
        // through to Default. Error is a real failure and must not be hidden.
        if (status != Status::Unsupported) {
            plan::note(arm);
            return status;
        }
    }
#endif
    plan::note(plan::Arm::Default);
    switch (w_type) {
        case kTypeF32:
            return to_status(launch_warp<F32Tile>(weight, x, seq, out_dim, in_dim,
                                                  epilogue, y));
        case kTypeQ4_0:
            return to_status(launch_warp<Q4_0Block>(
                weight, x, seq, out_dim, in_dim, epilogue, y,
                prepared != nullptr,
                prepared != nullptr && prepared->secondary));
        case kTypeQ4_1:
            return to_status(launch_warp<Q4_1Block>(
                weight, x, seq, out_dim, in_dim, epilogue, y,
                prepared != nullptr,
                prepared != nullptr && prepared->secondary));
        case kTypeQ5_K:
            // Only the min-term-aware producer fills the plane this tile reads;
            // a values-only handle falls back to the in-call quantization.
            return to_status(launch_warp<Q5_KBlock>(
                weight, x, seq, out_dim, in_dim, epilogue, y,
                prepared != nullptr && prepared->with_terms));
        case kTypeQ6_K:
            return to_status(launch_warp<Q6_KBlock>(weight, x, seq, out_dim, in_dim,
                                                    epilogue, y));
        case kTypeQ8_0:
            return to_status(launch_warp<Q8_0Block>(weight, x, seq, out_dim, in_dim,
                                                    epilogue, y));
        default:
            return Status::Unsupported;
    }
}
}  // namespace

bool valid_linear_args(const void* weight, const float* x, const float* y, int seq,
                       int out_dim, int in_dim) {
    return weight != nullptr && x != nullptr && y != nullptr && seq > 0 &&
           out_dim > 0 && in_dim > 0;
}

bool quantize_activation_q8(const float* x, int seq, int in_dim) {
    if (x == nullptr || seq <= 0 || in_dim <= 0 ||
        in_dim % kQ8BlockValues != 0) {
        return false;
    }
    return quantize_q8_rows(x, seq, in_dim);
}

#if !defined(INSTINCT_WITH_CROQTILE)
bool linear_residual_consumes_f16_tile(std::int32_t w_type, int seq, int out_dim,
                                       int in_dim) {
    (void)w_type;
    (void)seq;
    (void)out_dim;
    (void)in_dim;
    return false;
}
#endif

bool linear_supports(std::int32_t w_type) {
    switch (w_type) {
        case kTypeF32:
        case kTypeQ4_0:
        case kTypeQ4_1:
        case kTypeQ5_K:
        case kTypeQ6_K:
        case kTypeQ8_0:
            return true;
        default:
            return false;
    }
}

bool linear_quantizes_activation(std::int32_t w_type) {
    return w_type == kTypeQ4_0 || w_type == kTypeQ4_1 || w_type == kTypeQ5_K;
}

Status linear(const void* weight, std::int32_t w_type, const float* x, int seq,
              int out_dim, int in_dim, float* y,
              const Q4Activation* prepared, const F16Activation* prepared_f16) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim, {}, y, prepared,
                           prepared_f16);
}

// The plain two-arm pair: both matrices are Q4_0 dp4a, so the fused launch
// quantizes the shared activation once and puts each arm on blockIdx.z. The
// ladder picks the largest token tile that divides seq, so the fused launch
// reproduces the single path's arithmetic for widths 8/4/2/1 (8 keeps the
// prefill row tile when out_dim earns it); odd remainders run single-token
// tiles, whose per-element reduction order is the same, so the outputs stay
// bitwise with the separate calls either way.
Status linear_pair(const void* weight0, const void* weight1, std::int32_t type0,
                   std::int32_t type1, const float* x, int seq, int out_dim,
                   int in_dim, float* y0, float* y1,
                   const Q4Activation* prepared,
                   const F16Activation* prepared_f16) {
    if (weight0 == nullptr || weight1 == nullptr || x == nullptr || y0 == nullptr ||
        y1 == nullptr || seq <= 0 || out_dim <= 0 || in_dim <= 0) {
        return Status::Error;
    }
    const bool reusable = prepared_is_live(prepared, seq, in_dim);
    // When the plan routes this key to the CroqTile arm, the two arm calls beat
    // the fused dp4a pair: the fuse only wins while both sides are Default. Both
    // matrices share one key, so a single lookup decides it; widths the plan does
    // not register (batch and decode) keep the bitwise fused launch.
    const plan::Arm pair_arm =
        plan::lookup({plan::Op::Linear, kTypeQ4_0, seq, out_dim, in_dim,
                      static_cast<std::int32_t>(Epilogue::None)});
    bool plan_pair = false;
#if defined(INSTINCT_WITH_CROQTILE)
    plan_pair = pair_arm == plan::Arm::CroqTileQ4Wgmma;
    // When the plan routes both rows to the CroqTile arm, the fused pair entry
    // stages the shared activation once and runs one paired combine; it is
    // bitwise with the two arm calls and returns Unsupported for any shape it
    // does not cover, which falls through to the two dispatches.
    if (plan_pair && type0 == kTypeQ4_0 && type1 == kTypeQ4_0 && reusable) {
        const Status status = croqtile::linear_pair(
            weight0, weight1, type0, type1, x, seq, out_dim, in_dim, y0, y1,
            prepared, prepared_f16);
        if (status != Status::Unsupported) {
            // The fused call serves both plan rows; keep the per-row counters
            // aligned with the two dispatches it replaces.
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            return status;
        }
    }
#endif
    // A non-Default arm row keeps the two dispatches so the selected arm runs
    // on both matrices.
    if (!plan_pair && pair_arm == plan::Arm::Default && type0 == kTypeQ4_0 &&
        type1 == kTypeQ4_0 && seq <= kMaxSeqChunk &&
        in_dim % Q4_0Block::kSize == 0 && reusable) {
        const int width = pair_width(seq);
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        const auto launch = [&](auto tokens_constant) {
            constexpr int kTokens = decltype(tokens_constant)::value;
            if constexpr (kTokens == kTokensPerWarp) {
                if (full_tile_rows(out_dim) == 1) {
                    launch_q4_dp4a_pair_tile<kTokens, 1>(
                        weight0, weight1, q8_workspace.values, q8_workspace.scales,
                        seq, out_dim, in_dim, y0, y1);
                } else {
                    launch_q4_dp4a_pair_tile<kTokens, kRowsPerWarp>(
                        weight0, weight1, q8_workspace.values, q8_workspace.scales,
                        seq, out_dim, in_dim, y0, y1);
                }
            } else {
                launch_q4_dp4a_pair_tile<kTokens, 1>(
                    weight0, weight1, q8_workspace.values, q8_workspace.scales, seq,
                    out_dim, in_dim, y0, y1);
            }
        };
        dispatch_pair_width(width, launch);
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        return finish_launch();
    }
    // Every other shape or type pair runs the two dispatches, so the pair
    // entry is a drop-in for the two calls (including their stale-handle and
    // unsupported-type errors).
    Status status = dispatch_linear(weight0, type0, x, seq, out_dim, in_dim, {}, y0,
                                    prepared, prepared_f16);
    if (status != Status::Ok) return status;
    return dispatch_linear(weight1, type1, x, seq, out_dim, in_dim, {}, y1, prepared,
                           prepared_f16);
}

Status linear_gate_up(const void* gate_weight, const void* up_weight,
                      std::int32_t gate_type, std::int32_t up_type,
                      const float* x, int seq, int out_dim, int in_dim,
                      float* gate_y, float* up_y,
                      const Q4Activation* prepared, F16Activation* swiglu,
                      std::int32_t down_type, const F16Activation* prepared_f16,
                      Q4Activation* up_q8) {
    if (gate_weight == nullptr || up_weight == nullptr || x == nullptr ||
        up_y == nullptr || seq <= 0 || out_dim <= 0 || in_dim <= 0) {
        return Status::Error;
    }
    // Every non-fused path leaves the handoff empty, so a tile from an earlier
    // call can never be consumed by the next linear.
    if (swiglu != nullptr) *swiglu = F16Activation{};
    if (up_q8 != nullptr) *up_q8 = Q4Activation{};
#if defined(INSTINCT_WITH_CROQTILE)
    // The fused route exists only while both rows are the plan's arm at this
    // seq; the arm itself checks the concrete b3 shape and returns Unsupported.
    // The stale-handle rejection is folded in so a dead handle falls through to
    // the two dispatches, which reject it exactly as the single calls do. The
    // optional f16 tile of x is a saving, not a precondition: the arm consumes
    // a live tile and stages when none is named (so prepared may be null).
    const bool routed =
        plan::lookup({plan::Op::Linear, gate_type, seq, out_dim, in_dim,
                      static_cast<std::int32_t>(Epilogue::None)}) ==
            plan::Arm::CroqTileQ4Wgmma &&
        plan::lookup({plan::Op::Linear, up_type, seq, out_dim, in_dim,
                      static_cast<std::int32_t>(Epilogue::SiluMul)}) ==
            plan::Arm::CroqTileQ4Wgmma;
    // The fused pair can drop its f32 up store only when the down row that
    // consumes the swiglu will take the f16 tile instead: the down key (the
    // transposed pair shape with the Residual epilogue) must resolve to the
    // CroqTile arm and its weight type must be f16-capable. Anything else
    // leaves the f32 up written exactly as before.
    const bool down_takes_tile =
        swiglu != nullptr &&
        (down_type == kTypeQ4_0 || down_type == kTypeQ4_1) &&
        plan::lookup({plan::Op::Linear, down_type, seq, in_dim, out_dim,
                      static_cast<std::int32_t>(Epilogue::Residual)}) ==
            plan::Arm::CroqTileQ4Wgmma;
    if (routed && prepared_is_live(prepared, seq, in_dim)) {
        const Status status = croqtile::linear_gate_up(
            gate_weight, up_weight, gate_type, up_type, x, seq, out_dim, in_dim,
            gate_y, up_y, prepared, swiglu, down_takes_tile, prepared_f16);
        if (status != Status::Unsupported) {
            // The fused call serves both plan rows; keep the per-row counters
            // aligned with the two dispatches it replaces.
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            return status;
        }
    }
#endif
    // The decode width has no plan row, so both matrices would run the
    // single-row dp4a tile back to back. One launch serves them instead: each
    // warp owns row o of both matrices and reads the token row's activation
    // unit once, and the SiluMul link takes the in-register gate sum. Both
    // outputs stay bitwise with the two dispatches, which every other width and
    // type pair keeps byte for byte. A null handle is live; the fused call then
    // quantizes the token row once instead of once per matrix.
    const bool emit_q8 =
        up_q8 != nullptr &&
        (down_type == kTypeQ4_0 || down_type == kTypeQ4_1) &&
        out_dim % kQ8BlockValues == 0;
    // The secondary workspace is filled by the fused gate/up epilogue; stamp
    // its handle so linear_residual consumes it through prepared_is_live.
    const auto stamp_secondary = [&](Q4Activation* handle) {
        handle->seq = seq;
        handle->in_dim = out_dim;
        handle->generation = advance_q8_secondary_generation();
        handle->with_terms = false;
        handle->secondary = true;
    };
    if (seq == 1 && gate_type == kTypeQ4_0 && up_type == kTypeQ4_0 &&
        in_dim % Q4_0Block::kSize == 0 &&
        prepared_is_live(prepared, seq, in_dim)) {
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        if (emit_q8) {
            // The width-1 down-input q8 fill: the sequential two-pass body
            // runs one accumulator set per pass (gate, then up) at the
            // three-block bound, so the 384-block grid runs 2.78 waves at 138
            // slots instead of the 127-register simultaneous tile's 4.17
            // waves at 92. Each pass reduce-scatters its rows into the shared
            // 32-row tile (8 warps x 4 rows = one q8 block) and the eight-lane
            // quantizer writes the secondary workspace, so the down row skips
            // its standalone quantize launch. The per-row arithmetic order, the
            // reduce-scatter tree and the q8 tree are the tile's, so the up
            // values and the q8 bytes stay bitwise.
            if (!ensure_q8_secondary_workspace(static_cast<std::size_t>(seq) *
                                               out_dim)) {
                return Status::Error;
            }
            launch_q4_dp4a_gate_up_full1(
                gate_weight, up_weight, q8_workspace.values, q8_workspace.scales,
                out_dim, in_dim, gate_y, up_y, q8_secondary_workspace.values,
                q8_secondary_workspace.scales);
            if (cudaGetLastError() != cudaSuccess) return Status::Error;
            stamp_secondary(up_q8);
            plan::note(plan::Arm::Default);
            plan::note(plan::Arm::Default);
            return finish_launch();
        }
        launch_q4_dp4a_gate_up(gate_weight, up_weight, q8_workspace.values,
                               q8_workspace.scales, out_dim, in_dim, gate_y,
                               up_y);
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        // The fused call serves both rows; keep the per-row counters aligned
        // with the two dispatches it replaces.
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        return finish_launch();
    }
    // The width-2 decode batch fuses the two Rows=4 Tokens=2 dp4a full-tile
    // dispatches and the down-input quantizer into one sequential two-pass
    // launch at a three-block bound (80 registers): pass one scores gate into
    // the shared tile, pass two scores up and writes the swiglu q8 fill, so
    // the down row skips quantize_q8_rows. Non-q8 width-2 calls keep the
    // existing fused gate/up tile below.
    if (seq == 2 && gate_type == kTypeQ4_0 && up_type == kTypeQ4_0 &&
        in_dim % Q4_0Block::kSize == 0 && full_tile_rows(out_dim) > 1 &&
        emit_q8 && prepared_is_live(prepared, seq, in_dim)) {
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        if (!ensure_q8_secondary_workspace(static_cast<std::size_t>(seq) *
                                           out_dim)) {
            return Status::Error;
        }
        launch_q4_dp4a_gate_up_full2(
            gate_weight, up_weight, q8_workspace.values, q8_workspace.scales,
            out_dim, in_dim, gate_y, up_y, q8_secondary_workspace.values,
            q8_secondary_workspace.scales);
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        stamp_secondary(up_q8);
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        return finish_launch();
    }
    // The multi-token decode widths (2..4) fuse the two Rows=4 dp4a tiles the
    // same way: one dual-matrix warp owns gate and up rows over the shared
    // activation tile, applies the SiluMul link in register, and skips the gate
    // store when the caller passes no gate buffer. The grid matches the two
    // dispatches, so both outputs stay bitwise with them.
    if (seq >= 2 && seq <= 4 && gate_type == kTypeQ4_0 && up_type == kTypeQ4_0 &&
        in_dim % Q4_0Block::kSize == 0 && full_tile_rows(out_dim) > 1 &&
        prepared_is_live(prepared, seq, in_dim)) {
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        // When the down row is a quantizing type and the block grid covers
        // whole 32-row q8 blocks, the epilogue also writes the down input's q8
        // fill into the secondary workspace and skips the f32 up store.
        if (emit_q8 &&
            !ensure_q8_secondary_workspace(static_cast<std::size_t>(seq) * out_dim)) {
            return Status::Error;
        }
        if (seq == 4 && out_dim % kQ8BlockValues == 0) {
            launch_q4_dp4a_gate_up_full4(
                gate_weight, up_weight, q8_workspace.values, q8_workspace.scales,
                out_dim, in_dim, gate_y, up_y,
                emit_q8 ? q8_secondary_workspace.values : nullptr,
                emit_q8 ? q8_secondary_workspace.scales : nullptr);
        } else {
            launch_q4_dp4a_gate_up_width(
                seq, gate_weight, up_weight, q8_workspace.values,
                q8_workspace.scales, out_dim, in_dim, gate_y, up_y,
                emit_q8 ? q8_secondary_workspace.values : nullptr,
                emit_q8 ? q8_secondary_workspace.scales : nullptr);
        }
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        if (emit_q8) stamp_secondary(up_q8);
        // The fused call serves both rows; keep the per-row counters aligned
        // with the two dispatches it replaces.
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        return finish_launch();
    }
    // The width-8 decode batch fuses the two Rows=4 Tokens=8 dp4a full-tile
    // dispatches and the down-input quantizer into one launch when the down
    // row takes the secondary q8 handoff: pass one scores gate into the shared
    // tile, pass two scores up and writes the swiglu q8 fill, so the down row
    // skips quantize_q8_rows. Other width-8 calls keep the two dispatches.
    if (seq == kTokensPerWarp && gate_type == kTypeQ4_0 &&
        up_type == kTypeQ4_0 && in_dim % Q4_0Block::kSize == 0 &&
        full_tile_rows(out_dim) > 1 && emit_q8 &&
        prepared_is_live(prepared, seq, in_dim)) {
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        if (!ensure_q8_secondary_workspace(static_cast<std::size_t>(seq) *
                                           out_dim)) {
            return Status::Error;
        }
        launch_q4_dp4a_gate_up_full8(
            gate_weight, up_weight, q8_workspace.values, q8_workspace.scales,
            out_dim, in_dim, gate_y, up_y, q8_secondary_workspace.values,
            q8_secondary_workspace.scales);
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        stamp_secondary(up_q8);
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        return finish_launch();
    }
    // Every other shape or type pair runs the two dispatches, so the entry is a
    // drop-in for the two calls (including their stale-handle and
    // unsupported-type errors). A null gate buffer (the fused caller only wants
    // the handoff) uses the thread-local scratch for the SiluMul link.
    float* gate = gate_y;
    if (gate == nullptr) {
        gate = reserve_gate_scratch(static_cast<std::size_t>(seq) * out_dim *
                                    sizeof(float));
        if (gate == nullptr) return Status::Error;
    }
    Status status = dispatch_linear(gate_weight, gate_type, x, seq, out_dim,
                                    in_dim, {}, gate, prepared);
    if (status != Status::Ok) return status;
    return dispatch_linear(up_weight, up_type, x, seq, out_dim, in_dim,
                           {Epilogue::SiluMul, gate, nullptr, nullptr}, up_y,
                           prepared);
}

Status linear_residual(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, const float* residual,
                       float* y, const F16Activation* prepared_f16,
                       const Q4Activation* prepared) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim,
                           {Epilogue::Residual, residual, nullptr, nullptr}, y,
                           prepared, prepared_f16);
}

Status linear_silu_mul(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, const float* gate,
                       float* y, const Q4Activation* prepared) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim,
                           {Epilogue::SiluMul, gate, nullptr, nullptr}, y, prepared);
}

Status linear_sigmoid(const void* weight, std::int32_t w_type, const float* x,
                      int seq, int out_dim, int in_dim, float* y,
                      const Q4Activation* prepared) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim,
                           {Epilogue::Sigmoid, nullptr, nullptr, nullptr}, y, prepared);
}

// Two narrow F32 matrices over the same activation in one launch: the sigmoid
// matrix lands in `sigmoid_y` and the softplus-affine matrix (bias/scale) in
// `softplus_y`. Shapes outside the narrow row-split path (or a seq that does
// not fill a token tile) fall back to the two separate dispatches, which keeps
// the result bitwise either way.
Status linear_sigmoid_softplus_pair(
    const void* sigmoid_weight, const void* softplus_weight, std::int32_t w_type,
    const float* x, int seq, int out_dim, int in_dim, const float* bias,
    const float* scale, float* sigmoid_y, float* softplus_y,
    const Q4Activation* prepared) {
    const EpilogueArgs sigmoid_args{Epilogue::Sigmoid, nullptr, nullptr, nullptr};
    const EpilogueArgs softplus_args{Epilogue::SoftplusAffine, nullptr, bias, scale};
    if (narrow_pair_single_launch(w_type, seq, out_dim) &&
        sigmoid_weight != nullptr && softplus_weight != nullptr &&
        x != nullptr && sigmoid_y != nullptr && softplus_y != nullptr &&
        bias != nullptr && scale != nullptr &&
        prepared_is_live(prepared, seq, in_dim)) {
        // The width ladder is shared with the Q4 pair, so both shims fuse the
        // same widths for the same seq.
        const int width = pair_width(seq);
        // The row tile is gated by the launch's token-tile count: four rows at
        // four or more tiles (the 128-token prefill), two for the mid widths,
        // and one for a single tile so the decode width keeps its out_dim row
        // blocks (the two-row tier measured 41.5 -> 31.3 us on the prefill
        // widths but 3.87 -> 5.22 us on a single tile, 08 §10).
        const int tiles = seq / width;
        const auto launch_pair = [&](auto tokens_constant) {
            constexpr int kTokens = decltype(tokens_constant)::value;
            // Eight rows per block where the launch spans at least eight token
            // tiles, four rows at four or more: the 128-token prefill re-reads
            // each 160 kB x slice once per row block and arm play, so six row
            // blocks instead of twelve halve that stream again (x re-reads
            // 61 MB -> 31 MB at seq 128; the weight re-reads, which scale with
            // the token tiles, stay ~31 MB, so the pair's total read traffic
            // drops ~33%). The combine spreads the Rows*Tokens = 64 results
            // over the block's first two warps; the row arithmetic is the
            // one-row block's, so the results stay bitwise. Mid widths keep
            // four/two rows and a single tile keeps one, so decode widths never
            // lose row blocks.
            if (tiles >= 8) {
                launch_row_split_pair<kTokens, 8>(
                    sigmoid_weight, softplus_weight, x, out_dim, in_dim,
                    sigmoid_args, softplus_args, sigmoid_y, softplus_y,
                    (out_dim + 7) / 8, tiles);
            } else if (tiles >= 4) {
                launch_row_split_pair<kTokens, 4>(
                    sigmoid_weight, softplus_weight, x, out_dim, in_dim,
                    sigmoid_args, softplus_args, sigmoid_y, softplus_y,
                    (out_dim + 3) / 4, tiles);
            } else if (tiles > 1) {
                launch_row_split_pair<kTokens, 2>(
                    sigmoid_weight, softplus_weight, x, out_dim, in_dim,
                    sigmoid_args, softplus_args, sigmoid_y, softplus_y,
                    (out_dim + 1) / 2, tiles);
            } else {
                launch_row_split_pair<kTokens, 1>(
                    sigmoid_weight, softplus_weight, x, out_dim, in_dim,
                    sigmoid_args, softplus_args, sigmoid_y, softplus_y, out_dim,
                    tiles);
            }
        };
        dispatch_pair_width(width, launch_pair);
        return to_status(cudaGetLastError() == cudaSuccess);
    }
    Status status = dispatch_linear(sigmoid_weight, w_type, x, seq, out_dim, in_dim,
                                    sigmoid_args, sigmoid_y, prepared);
    if (status != Status::Ok) return status;
    return dispatch_linear(softplus_weight, w_type, x, seq, out_dim, in_dim,
                           softplus_args, softplus_y, prepared);
}

Status linear_softplus_affine(const void* weight, std::int32_t w_type, const float* x,
                              int seq, int out_dim, int in_dim, const float* bias,
                              const float* scale, float* y,
                              const Q4Activation* prepared) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim,
                           {Epilogue::SoftplusAffine, nullptr, bias, scale}, y,
                           prepared);
}

Status linear_q4_pair_narrow_pair(
    const void* wide_weight, const void* second_weight,
    const void* sigmoid_weight, const void* softplus_weight,
    std::int32_t wide_type, std::int32_t second_type, std::int32_t narrow_type,
    const float* x, int seq, int wide_out_dim, int second_out_dim,
    int narrow_out_dim, int in_dim, const float* bias, const float* scale,
    float* wide_y, float* second_y, float* sigmoid_y, float* softplus_y,
    const Q4Activation* prepared, const F16Activation* prepared_f16) {
    if (wide_weight == nullptr || second_weight == nullptr ||
        sigmoid_weight == nullptr || softplus_weight == nullptr || x == nullptr ||
        wide_y == nullptr || second_y == nullptr || sigmoid_y == nullptr ||
        softplus_y == nullptr || bias == nullptr || scale == nullptr ||
        seq <= 0 || wide_out_dim <= 0 || second_out_dim <= 0 ||
        narrow_out_dim <= 0 || in_dim <= 0) {
        return Status::Error;
    }
    // The decode width has no plan row, so the two Q4_0 rows would run the
    // single-row dp4a tile back to back and the narrow pair its own launch.
    // One launch serves all three. The second matrix may be shorter than the
    // first; the narrow rows head the grid. The narrow leg runs the F32 row
    // split on its lane path or the Q8_0 row split (the 9B's ssm_beta/alpha
    // are Q8_0) under the same out_dim envelope. Every other width, shape and
    // type keeps the dispatches byte for byte, which also rejects a stale
    // handle, so the fused route only takes a live one.
    const bool narrow_f32 =
        narrow_type == kTypeF32 && row_split_lane_path<F32Tile>(narrow_out_dim);
    const bool narrow_q8 =
        narrow_type == kTypeQ8_0 && narrow_out_dim <= kNarrowRowMaxOutDim;
    if (seq == 1 && wide_type == kTypeQ4_0 && second_type == kTypeQ4_0 &&
        (narrow_f32 || narrow_q8) && second_out_dim <= wide_out_dim &&
        in_dim % Q4_0Block::kSize == 0 &&
        prepared_is_live(prepared, seq, in_dim)) {
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        if (narrow_q8) {
            launch_q4_pair_narrow_pair<true>(
                wide_weight, second_weight, sigmoid_weight, softplus_weight, x,
                q8_workspace.values, q8_workspace.scales, wide_out_dim,
                second_out_dim, narrow_out_dim, in_dim,
                {Epilogue::SoftplusAffine, nullptr, bias, scale}, wide_y,
                second_y, sigmoid_y, softplus_y);
        } else {
            launch_q4_pair_narrow_pair<false>(
                wide_weight, second_weight, sigmoid_weight, softplus_weight, x,
                q8_workspace.values, q8_workspace.scales, wide_out_dim,
                second_out_dim, narrow_out_dim, in_dim,
                {Epilogue::SoftplusAffine, nullptr, bias, scale}, wide_y,
                second_y, sigmoid_y, softplus_y);
        }
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        // The fused call serves the two Q4_0 rows; keep the per-row counters
        // aligned with the two dispatches it replaces.
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        return finish_launch();
    }
    // The multi-token decode widths (2..4 and the batch width 8) fuse the same
    // three launches: the narrow F32 pair heads a grid whose wide and second
    // Q4_0 legs run the Rows=2 tile body at widths 2..4 and Rows=4 at width 8,
    // matching the two row dispatches' per-row order. Widths 5..7 keep the
    // three dispatches.
    if (((seq >= 2 && seq <= 4) || seq == 8) && wide_type == kTypeQ4_0 &&
        second_type == kTypeQ4_0 && narrow_type == kTypeF32 &&
        second_out_dim <= wide_out_dim &&
        row_split_lane_path<F32Tile>(narrow_out_dim) &&
        in_dim % Q4_0Block::kSize == 0 &&
        full_tile_rows(wide_out_dim) > 1 &&
        prepared_is_live(prepared, seq, in_dim)) {
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        launch_q4_pair_narrow_pair_width(
            seq, wide_weight, second_weight, sigmoid_weight, softplus_weight, x,
            q8_workspace.values, q8_workspace.scales, wide_out_dim,
            second_out_dim, narrow_out_dim, in_dim,
            {Epilogue::SoftplusAffine, nullptr, bias, scale}, wide_y, second_y,
            sigmoid_y, softplus_y);
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        // The fused call serves the two Q4_0 rows; keep the per-row counters
        // aligned with the two dispatches it replaces.
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        return finish_launch();
    }
#if defined(INSTINCT_WITH_CROQTILE)
    // At the prefill tile both Q4_0 rows route to the CroqTile arm, so the
    // fused pair entry stages their shared activation once and runs one paired
    // combine; it is bitwise with the two arm calls and returns Unsupported
    // for any shape it does not cover, which falls through to the two
    // dispatches. The F32 alpha/beta pair keeps its own launch, except when its
    // single-launch route applies: the arm then runs it between the wqkv grid
    // and the z join, where it hides under z's tail, and reports that it did,
    // so the pair is not launched twice.
    const bool pair_routed =
        plan::lookup({plan::Op::Linear, wide_type, seq, wide_out_dim, in_dim,
                      static_cast<std::int32_t>(Epilogue::None)}) ==
            plan::Arm::CroqTileQ4Wgmma &&
        plan::lookup({plan::Op::Linear, second_type, seq, second_out_dim, in_dim,
                      static_cast<std::int32_t>(Epilogue::None)}) ==
            plan::Arm::CroqTileQ4Wgmma;
    if (pair_routed && wide_type == kTypeQ4_0 && second_type == kTypeQ4_0 &&
        prepared_is_live(prepared, seq, in_dim)) {
        const croqtile::NarrowPairLeg narrow_leg{
            sigmoid_weight, softplus_weight, narrow_type, narrow_out_dim,
            bias,           scale,           sigmoid_y,    softplus_y};
        const bool narrow_leg_opt =
            narrow_pair_single_launch(narrow_type, seq, narrow_out_dim);
        bool narrow_launched = false;
        const Status status = croqtile::linear_pair_varying(
            wide_weight, second_weight, wide_type, second_type, x, seq,
            wide_out_dim, second_out_dim, in_dim, wide_y, second_y, prepared,
            prepared_f16, narrow_leg_opt ? &narrow_leg : nullptr,
            &narrow_launched);
        if (status != Status::Unsupported) {
            if (status != Status::Ok) return status;
            // The fused call serves both plan rows; keep the per-row counters
            // aligned with the two dispatches it replaces.
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            if (narrow_launched) return status;
            return linear_sigmoid_softplus_pair(
                sigmoid_weight, softplus_weight, narrow_type, x, seq,
                narrow_out_dim, in_dim, bias, scale, sigmoid_y, softplus_y,
                prepared);
        }
    }
#endif
    // Every other call runs the three dispatches, so the entry is their
    // drop-in (including their stale-handle and unsupported-type errors). The
    // narrow F32 rows have no f16-tile route, so the tile stops at the two
    // wide dispatches.
    Status status = linear(wide_weight, wide_type, x, seq, wide_out_dim, in_dim,
                           wide_y, prepared, prepared_f16);
    if (status != Status::Ok) return status;
    status = linear(second_weight, second_type, x, seq, second_out_dim, in_dim,
                    second_y, prepared, prepared_f16);
    if (status != Status::Ok) return status;
    return linear_sigmoid_softplus_pair(
        sigmoid_weight, softplus_weight, narrow_type, x, seq, narrow_out_dim,
        in_dim, bias, scale, sigmoid_y, softplus_y, prepared);
}

Status linear_q4_triple(
    const void* first_weight, const void* second_weight, const void* third_weight,
    std::int32_t first_type, std::int32_t second_type, std::int32_t third_type,
    const float* x, int seq, int first_out_dim, int second_out_dim,
    int third_out_dim, int in_dim, float* first_y, float* second_y, float* third_y,
    const Q4Activation* prepared, const F16Activation* prepared_f16) {
    if (first_weight == nullptr || second_weight == nullptr ||
        third_weight == nullptr || x == nullptr || first_y == nullptr ||
        second_y == nullptr || third_y == nullptr || seq <= 0 ||
        first_out_dim <= 0 || second_out_dim <= 0 || third_out_dim <= 0 ||
        in_dim <= 0) {
        return Status::Error;
    }
    // The decode width has no plan row, so the three Q4_0 rows would run the
    // single-row dp4a tile in two launches: the first projection and the
    // fused pair. One launch serves all three. Every other width, type and
    // handle state keeps those two dispatches byte for byte, which also rejects
    // a stale handle, so the fused route only takes a live one.
    if (seq == 1 && first_type == kTypeQ4_0 && second_type == kTypeQ4_0 &&
        third_type == kTypeQ4_0 && in_dim % Q4_0Block::kSize == 0 &&
        prepared_is_live(prepared, seq, in_dim)) {
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        launch_q4_triple(first_weight, second_weight, third_weight,
                         q8_workspace.values, q8_workspace.scales, first_out_dim,
                         second_out_dim, third_out_dim, in_dim, first_y, second_y,
                         third_y);
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        // The fused call serves the three Q4_0 rows; record one per row so the
        // per-row counters match the dispatches it replaces.
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        return finish_launch();
    }
    // The multi-token decode widths (2..4 and the batch width 8) fuse the same
    // three launches: the wq, wk and wv block ranges share one grid and each
    // runs the Rows=4 tile body over Tokens tokens, matching the dispatches'
    // per-row reduction order. Widths 5..7 keep the two dispatches.
    if (((seq >= 2 && seq <= 4) || seq == 8) && first_type == kTypeQ4_0 &&
        second_type == kTypeQ4_0 && third_type == kTypeQ4_0 &&
        in_dim % Q4_0Block::kSize == 0 && full_tile_rows(first_out_dim) > 1 &&
        full_tile_rows(second_out_dim) > 1 &&
        full_tile_rows(third_out_dim) > 1 &&
        prepared_is_live(prepared, seq, in_dim)) {
        if (prepared == nullptr && !quantize_q8_rows(x, seq, in_dim)) {
            return Status::Error;
        }
        launch_q4_triple_width(seq, first_weight, second_weight, third_weight,
                               q8_workspace.values, q8_workspace.scales,
                               first_out_dim, second_out_dim, third_out_dim, in_dim,
                               first_y, second_y, third_y);
        if (cudaGetLastError() != cudaSuccess) return Status::Error;
        // The fused call serves the three Q4_0 rows; record one per row so the
        // per-row counters match the dispatches it replaces.
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        plan::note(plan::Arm::Default);
        return finish_launch();
    }
#if defined(INSTINCT_WITH_CROQTILE)
    // At the prefill tile all three rows route to the CroqTile arm, so the
    // fused triple runs wq's unsplit pipe and the wk/wv pair's two split8
    // GEMMs concurrently over the pre-norm's caller-owned f16 tile and returns
    // Unsupported for any shape or handle state it does not cover, which falls
    // through to the two dispatches. A stale prepared handle stays with those
    // dispatches, so it is rejected exactly as they reject it.
    const bool triple_routed =
        plan::lookup({plan::Op::Linear, first_type, seq, first_out_dim, in_dim,
                      static_cast<std::int32_t>(Epilogue::None)}) ==
            plan::Arm::CroqTileQ4Wgmma &&
        plan::lookup({plan::Op::Linear, second_type, seq, second_out_dim, in_dim,
                      static_cast<std::int32_t>(Epilogue::None)}) ==
            plan::Arm::CroqTileQ4Wgmma &&
        plan::lookup({plan::Op::Linear, third_type, seq, third_out_dim, in_dim,
                      static_cast<std::int32_t>(Epilogue::None)}) ==
            plan::Arm::CroqTileQ4Wgmma;
    if (triple_routed && first_type == kTypeQ4_0 &&
        second_type == kTypeQ4_0 && third_type == kTypeQ4_0 &&
        prepared_is_live(prepared, seq, in_dim)) {
        const Status status = croqtile::linear_triple(
            first_weight, second_weight, third_weight, first_type, second_type,
            third_type, seq, first_out_dim, second_out_dim, third_out_dim,
            in_dim, first_y, second_y, third_y, prepared_f16);
        if (status != Status::Unsupported) {
            if (status != Status::Ok) return status;
            // The fused call serves the three plan rows; keep the per-row
            // counters aligned with the dispatches it replaces.
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            plan::note(plan::Arm::CroqTileQ4Wgmma);
            return status;
        }
    }
#endif
    // Every other call runs the dispatches the model makes, so the entry is
    // their drop-in (including their stale-handle and unsupported-type errors).
    // The pair entry takes one shape for both matrices, so dissimilar heights
    // run three singles instead.
    Status status = linear(first_weight, first_type, x, seq, first_out_dim, in_dim,
                           first_y, prepared, prepared_f16);
    if (status != Status::Ok) return status;
    if (second_out_dim == third_out_dim) {
        return linear_pair(second_weight, third_weight, second_type, third_type,
                           x, seq, second_out_dim, in_dim, second_y, third_y,
                           prepared, prepared_f16);
    }
    status = linear(second_weight, second_type, x, seq, second_out_dim, in_dim,
                    second_y, prepared, prepared_f16);
    if (status != Status::Ok) return status;
    return linear(third_weight, third_type, x, seq, third_out_dim, in_dim, third_y,
                  prepared, prepared_f16);
}
}  // namespace instinct::kernel::cuda
