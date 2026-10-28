#include "linear.h"

#include "kernel/quant.h"
#include "activation.cuh"
#include "launch.cuh"
#include "quant_units.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
namespace {
constexpr int kMaxGridY = 65535;
constexpr int kWarpRowsPerBlock = 8;
constexpr int kThreadsPerBlock = kWarpRowsPerBlock * 32;
constexpr int kBlocksPerSm = 4;
// Row-tiled prefill tiles need 128 registers; two blocks per SM is the most
// occupancy that fits.
constexpr int kBlocksPerSmRows = 2;
// Output rows per warp in the full prefill tile.
constexpr int kRowsPerWarp = 4;
constexpr int kUnitsPerWarp = 32 / kLinearLanesPerUnit;
// Prefill tile: 8 tokens per weight load halves weight traffic.
constexpr int kTokensPerWarp = 8;
constexpr int kMaxSeqChunk = kMaxGridY * kTokensPerWarp;
static_assert(kTokensPerWarp <= F32Tile::kLaneMaxTokens, "tile exceeds lane path");
static_assert(kTokensPerWarp <= Q4_0Block::kLaneMaxTokens, "tile exceeds lane path");
static_assert(kTokensPerWarp <= Q4_1Block::kLaneMaxTokens, "tile exceeds lane path");

__device__ __forceinline__ float dot8(const float4& wl, const float4& wh,
                                      const float4& al, const float4& ah) {
    return wl.x * al.x + wl.y * al.y + wl.z * al.z + wl.w * al.w +
           wh.x * ah.x + wh.y * ah.y + wh.z * ah.z + wh.w * ah.w;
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
    static_assert(!Unit::kLaneContiguous, "row tiling needs the lane mapping");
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

// K-quant lane path: same eight units per warp / four lanes per unit, but a
// lane owns kLaneStride contiguous elements of every 32-element group.
template <typename Unit, int Tokens>
__device__ __forceinline__ void accumulate_k_lane(const std::uint8_t* unit, int lane,
                                                  const float* source, int in_dim,
                                                  float (&sums)[Tokens]) {
    constexpr int kGroups = Unit::kSize / 32;
    float alpha[kGroups];
    float beta[kGroups];
    Unit::lane_group_scales(unit, alpha, beta);
    const uint2 qh = Unit::lane_qh(unit, lane);
#pragma unroll
    for (int group = 0; group < kGroups; ++group) {
        float4 low_values;
        float4 high_values;
        Unit::lane_group_values(unit, qh, lane, group, alpha[group], beta[group],
                                low_values, high_values);
        const float* row = source + group * 32;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float* values = row + static_cast<std::size_t>(t) * in_dim;
            const float4 low = *reinterpret_cast<const float4*>(values);
            const float4 high = *reinterpret_cast<const float4*>(values + 4);
            sums[t] += dot8(low_values, high_values, low, high);
        }
    }
}

enum class Epilogue { None, Residual, SiluMul, Sigmoid, SoftplusAffine };

// The epilogue carrier: one optional [seq, out_dim] tensor plus optional
// [out_dim] bias/scale vectors. Passed by value to the launch chain.
struct EpilogueArgs {
    Epilogue kind = Epilogue::None;
    const float* data = nullptr;
    const float* bias = nullptr;
    const float* scale = nullptr;
};

// One warp per Rows output elements, tiled over exactly Tokens consecutive
// tokens so the weight unit and the activation loads are shared across the
// whole tile. Full tiles have no per-token guard; a 4..7 remainder runs one
// 4-token half tile, then the last 1..3 rows run as Tokens=1 tiles.
//
// Prefill tiles process four output rows per warp (Rows=4): the x loads are
// then amortized over 4 * Tokens FMAs instead of Tokens, which is worth ~2.8x
// on the 27B prefill shapes. That costs 128 registers, so those tiles run two
// blocks per SM; decode tiles (Tokens=1) keep one row per warp and five blocks
// per SM, where the kernel is weight-bandwidth bound and occupancy matters more
// than x reuse. The epilogue is a runtime value applied once per warp in the
// lane-0 store, outside the accumulation loop.
template <typename Unit, int Tokens, int Rows>
__global__ void __launch_bounds__(
    kThreadsPerBlock,
    Rows > 1 ? kBlocksPerSmRows : (Tokens < kTokensPerWarp ? 5 : kBlocksPerSm))
    linear_warp_kernel(const std::uint8_t* __restrict__ weight,
                       const float* __restrict__ x, int out_dim, int in_dim,
                       EpilogueArgs epilogue, float* y) {
    static_assert(Unit::kSize % 32 == 0, "warp units must be multiples of 32");
    static_assert(Rows == 1 || Tokens == kTokensPerWarp,
                  "row tiling only pays off on full prefill tiles");
    static_assert(Rows == 1 || Tokens <= Unit::kLaneMaxTokens,
                  "row tiling needs the lane path");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int o = (static_cast<int>(blockIdx.x) * warps + warp) * Rows;
    if (o >= out_dim) return;
    const int first = static_cast<int>(blockIdx.y) * Tokens;
    const int units = in_dim / Unit::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(units) * Unit::kBytes;

    float sums[Rows][Tokens] = {};
    // kLaneMaxTokens caps the K-quant path at Tokens=1: the K lane layout
    // spills at the prefill tile's four-blocks/SM (64-register) bound.
    if constexpr (Tokens <= Unit::kLaneMaxTokens) {
        const int lane_in_unit = lane % kLinearLanesPerUnit;
        const int unit_slot = lane / kLinearLanesPerUnit;
        const float* first_token_row = x + static_cast<std::size_t>(first) * in_dim;
        const std::uint8_t* row_base = weight + static_cast<std::size_t>(o) * row_bytes;
        for (int unit_index = unit_slot; unit_index < units;
             unit_index += kUnitsPerWarp) {
            const std::size_t offset =
                static_cast<std::size_t>(unit_index) * Unit::kSize +
                Unit::kLaneStride * lane_in_unit;
            if constexpr (Unit::kLaneContiguous) {
                // The K lane layout reads across the whole unit, so it never
                // shares one load between output rows.
                static_assert(Rows == 1, "K lane path cannot row-tile");
                static_assert(Unit::kBytes % 8 == 0,
                              "K lane path needs 8-byte aligned loads");
                accumulate_k_lane<Unit, Tokens>(row_base + static_cast<std::size_t>(
                                                              unit_index) * Unit::kBytes,
                                                lane_in_unit, first_token_row + offset,
                                                in_dim, sums[0]);
            } else {
                static_assert(Unit::kBytes % 2 == 0, "lane path needs aligned qs words");
                accumulate_rows<Unit, Tokens, Rows>(row_base, row_bytes, out_dim - o,
                                                    unit_index, lane_in_unit,
                                                    first_token_row + offset, in_dim,
                                                    sums);
            }
        }
    } else {
        const std::uint8_t* row = weight + static_cast<std::size_t>(o) * row_bytes;
        for (int b = 0; b < units; ++b) {
            const std::uint8_t* unit =
                row + static_cast<std::size_t>(b) * Unit::kBytes;
            float partial[Tokens] = {};
#pragma unroll
            for (int group = 0; group < Unit::kSize / 32; ++group) {
                const float weight_value = Unit::warp_value(unit, lane, group);
                const std::size_t offset =
                    static_cast<std::size_t>(b) * Unit::kSize + group * 32 + lane;
#pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    partial[t] +=
                        weight_value *
                        x[static_cast<std::size_t>(first + t) * in_dim + offset];
                }
            }
#pragma unroll
            for (int t = 0; t < Tokens; ++t) sums[0][t] += partial[t];
        }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const int row = o + r;
        const bool in_range = row < out_dim;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const float total = warp_sum(sums[r][t]);
            if (lane == 0 && in_range) {
                const std::size_t index =
                    static_cast<std::size_t>(first + t) * out_dim + row;
                float value = total;
                switch (epilogue.kind) {
                    case Epilogue::None:
                        break;
                    case Epilogue::Residual:
                        value += epilogue.data[index];
                        break;
                    case Epilogue::SiluMul:
                        value *= silu_value(epilogue.data[index]);
                        break;
                    case Epilogue::Sigmoid:
                        value = sigmoid_value(value);
                        break;
                    case Epilogue::SoftplusAffine:
                        value = softplus_value(value + epilogue.bias[row]) *
                                epilogue.scale[row];
                        break;
                }
                y[index] = value;
            }
        }
    }
}

template <typename Unit, int Tokens, int Rows = 1>
void launch_tile(const void* weight, const float* x, int tokens, int out_dim,
                 int in_dim, EpilogueArgs epilogue, float* y) {
    const int rows_per_block = kWarpRowsPerBlock * Rows;
    const dim3 grid(static_cast<unsigned>((out_dim + rows_per_block - 1) / rows_per_block),
                    static_cast<unsigned>(tokens / Tokens));
    linear_warp_kernel<Unit, Tokens, Rows><<<grid, kThreadsPerBlock>>>(
        static_cast<const std::uint8_t*>(weight), x, out_dim, in_dim, epilogue, y);
}

template <typename Unit>
bool launch_warp(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                 EpilogueArgs epilogue, float* y) {
    if (in_dim % Unit::kSize != 0) return false;
    for (int begin = 0; begin < seq; begin += kMaxSeqChunk) {
        const int count = std::min(kMaxSeqChunk, seq - begin);
        const int full = count - count % kTokensPerWarp;
        int tail = count - full;
        // Halve the tail's weight passes: a 4..7 remainder runs one half tile
        // before the single-token launches (which stay at 1..3 rows).
        int half_tail = 0;
        if (tail >= kTokensPerWarp / 2) {
            half_tail = kTokensPerWarp / 2;
            tail -= half_tail;
        }
        const float* chunk_x = x + static_cast<std::size_t>(begin) * in_dim;
        EpilogueArgs chunk_args = epilogue;
        EpilogueArgs tail_args = epilogue;
        if (epilogue.data != nullptr) {
            chunk_args.data =
                epilogue.data + static_cast<std::size_t>(begin) * out_dim;
            tail_args.data = chunk_args.data + static_cast<std::size_t>(full) * out_dim;
        }
        float* chunk_y = y + static_cast<std::size_t>(begin) * out_dim;
        if (full > 0) {
            // Row tiling needs the lane mapping, so the K-quant layouts (whose
            // lane path is Tokens=1 only) keep the single-row launch.
            if constexpr (kTokensPerWarp <= Unit::kLaneMaxTokens) {
                launch_tile<Unit, kTokensPerWarp, kRowsPerWarp>(
                    weight, chunk_x, full, out_dim, in_dim, chunk_args, chunk_y);
            } else {
                launch_tile<Unit, kTokensPerWarp, 1>(weight, chunk_x, full, out_dim,
                                                     in_dim, chunk_args, chunk_y);
            }
        }
        if (half_tail > 0) {
            launch_tile<Unit, kTokensPerWarp / 2>(
                weight, chunk_x + static_cast<std::size_t>(full) * in_dim, half_tail,
                out_dim, in_dim, tail_args,
                chunk_y + static_cast<std::size_t>(full) * out_dim);
        }
        if (tail > 0) {
            EpilogueArgs single_args = tail_args;
            if (tail_args.data != nullptr) {
                single_args.data =
                    tail_args.data + static_cast<std::size_t>(half_tail) * out_dim;
            }
            launch_tile<Unit, 1>(
                weight,
                chunk_x + static_cast<std::size_t>(full + half_tail) * in_dim, tail,
                out_dim, in_dim, single_args,
                chunk_y + static_cast<std::size_t>(full + half_tail) * out_dim);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return launch_ok();
}

bool valid_linear_args(const void* weight, const float* x, const float* y, int seq,
                       int out_dim, int in_dim) {
    return weight != nullptr && x != nullptr && y != nullptr && seq > 0 &&
           out_dim > 0 && in_dim > 0;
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

Status dispatch_linear(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, EpilogueArgs epilogue,
                       float* y) {
    if (!valid_epilogue(epilogue)) return Status::Error;
    switch (w_type) {
        case kTypeF32:
            return to_status(launch_warp<F32Tile>(weight, x, seq, out_dim, in_dim,
                                                  epilogue, y));
        case kTypeQ4_0:
            return to_status(launch_warp<Q4_0Block>(weight, x, seq, out_dim, in_dim,
                                                    epilogue, y));
        case kTypeQ4_1:
            return to_status(launch_warp<Q4_1Block>(weight, x, seq, out_dim, in_dim,
                                                    epilogue, y));
        case kTypeQ5_K:
            return to_status(launch_warp<Q5_KBlock>(weight, x, seq, out_dim, in_dim,
                                                    epilogue, y));
        case kTypeQ6_K:
            return to_status(launch_warp<Q6_KBlock>(weight, x, seq, out_dim, in_dim,
                                                    epilogue, y));
        default:
            return Status::Unsupported;
    }
}
}  // namespace

bool linear_supports(std::int32_t w_type) {
    switch (w_type) {
        case kTypeF32:
        case kTypeQ4_0:
        case kTypeQ4_1:
        case kTypeQ5_K:
        case kTypeQ6_K:
            return true;
        default:
            return false;
    }
}

Status linear(const void* weight, std::int32_t w_type, const float* x, int seq,
              int out_dim, int in_dim, float* y) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim, {}, y);
}

Status linear_residual(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, const float* residual,
                       float* y) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim,
                           {Epilogue::Residual, residual, nullptr, nullptr}, y);
}

Status linear_silu_mul(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, const float* gate,
                       float* y) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim,
                           {Epilogue::SiluMul, gate, nullptr, nullptr}, y);
}

Status linear_sigmoid(const void* weight, std::int32_t w_type, const float* x,
                      int seq, int out_dim, int in_dim, float* y) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim,
                           {Epilogue::Sigmoid, nullptr, nullptr, nullptr}, y);
}

Status linear_softplus_affine(const void* weight, std::int32_t w_type, const float* x,
                              int seq, int out_dim, int in_dim, const float* bias,
                              const float* scale, float* y) {
    if (!valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return Status::Error;
    }
    return dispatch_linear(weight, w_type, x, seq, out_dim, in_dim,
                           {Epilogue::SoftplusAffine, nullptr, bias, scale}, y);
}
}  // namespace instinct::kernel::cuda
