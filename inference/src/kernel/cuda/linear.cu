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
constexpr int kUnitsPerWarp = 32 / kLinearLanesPerUnit;
// Smoke-tuned on H800: 8 tokens is slower than 4 on the lane mapping too, so
// keep 4 and run tails as Tokens=1.
constexpr int kTokensPerWarp = 4;
constexpr int kMaxSeqChunk = kMaxGridY * kTokensPerWarp;

__device__ __forceinline__ float dot8(const float4& wl, const float4& wh,
                                      const float4& al, const float4& ah) {
    return wl.x * al.x + wl.y * al.y + wl.z * al.z + wl.w * al.w +
           wh.x * ah.x + wh.y * ah.y + wh.z * ah.z + wh.w * ah.w;
}

// Accumulates one 32-element unit for a lane of the linear mapping: eight units
// per warp, kLinearLanesPerUnit lanes per unit. `source` is the lane's first
// activation in the first token row.
template <typename Unit, int Tokens>
__device__ __forceinline__ void accumulate_lane(const std::uint8_t* unit,
                                                int lane_in_unit, const float* source,
                                                int in_dim, float (&sums)[Tokens]) {
    float4 low_values;
    float4 high_values;
    Unit::lane_values(unit, lane_in_unit, low_values, high_values);
    constexpr int kHalf = Unit::kSize / 2;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float* row = source + static_cast<std::size_t>(t) * in_dim;
        const float4 low = *reinterpret_cast<const float4*>(row);
        const float4 high = *reinterpret_cast<const float4*>(row + kHalf);
        sums[t] += dot8(low_values, high_values, low, high);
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

// One warp per output element, tiled over exactly Tokens consecutive tokens so
// the weight unit is loaded once for the whole tile. Full tiles have no
// per-token guard; partial tails are launched as Tokens=1 tiles.
// Five blocks per SM keeps the Tokens=4 instances at 48 registers; uncapped
// they reach 54 and prefill loses about 2%. The epilogue is a runtime value
// applied once per warp in the lane-0 store, outside the accumulation loop.
template <typename Unit, int Tokens>
__global__ void __launch_bounds__(kWarpRowsPerBlock * 32, 5)
    linear_warp_kernel(const std::uint8_t* __restrict__ weight,
                       const float* __restrict__ x, int out_dim, int in_dim,
                       EpilogueArgs epilogue, float* y) {
    static_assert(Unit::kSize % 32 == 0, "warp units must be multiples of 32");
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int o = static_cast<int>(blockIdx.x) * warps + warp;
    if (o >= out_dim) return;
    const int first = static_cast<int>(blockIdx.y) * Tokens;
    const int units = in_dim / Unit::kSize;
    const std::size_t row_bytes = static_cast<std::size_t>(units) * Unit::kBytes;
    const std::uint8_t* row = weight + static_cast<std::size_t>(o) * row_bytes;

    float sums[Tokens] = {};
    // kLaneMaxTokens caps the K-quant path at Tokens=1: T=4 spills under the
    // five-blocks/SM register budget, so prefill keeps the warp path.
    if constexpr (Tokens <= Unit::kLaneMaxTokens) {
        const int lane_in_unit = lane % kLinearLanesPerUnit;
        const int unit_slot = lane / kLinearLanesPerUnit;
        const float* first_row = x + static_cast<std::size_t>(first) * in_dim;
        for (int unit_index = unit_slot; unit_index < units;
             unit_index += kUnitsPerWarp) {
            const std::uint8_t* unit =
                row + static_cast<std::size_t>(unit_index) * Unit::kBytes;
            const std::size_t offset =
                static_cast<std::size_t>(unit_index) * Unit::kSize +
                Unit::kLaneStride * lane_in_unit;
            if constexpr (Unit::kLaneContiguous) {
                static_assert(Unit::kBytes % 8 == 0,
                              "K lane path needs 8-byte aligned loads");
                accumulate_k_lane<Unit, Tokens>(unit, lane_in_unit,
                                                first_row + offset, in_dim, sums);
            } else {
                static_assert(Unit::kBytes % 2 == 0,
                              "lane path needs aligned qs words");
                accumulate_lane<Unit, Tokens>(unit, lane_in_unit, first_row + offset,
                                              in_dim, sums);
            }
        }
    } else {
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
            for (int t = 0; t < Tokens; ++t) sums[t] += partial[t];
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float total = warp_sum(sums[t]);
        if (lane == 0) {
            const std::size_t index =
                static_cast<std::size_t>(first + t) * out_dim + o;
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
                    value = softplus_value(value + epilogue.bias[o]) * epilogue.scale[o];
                    break;
            }
            y[index] = value;
        }
    }
}

template <typename Unit, int Tokens>
void launch_tile(const void* weight, const float* x, int tokens, int out_dim,
                 int in_dim, EpilogueArgs epilogue, float* y) {
    const dim3 grid(
        static_cast<unsigned>((out_dim + kWarpRowsPerBlock - 1) / kWarpRowsPerBlock),
        static_cast<unsigned>(tokens / Tokens));
    linear_warp_kernel<Unit, Tokens><<<grid, kWarpRowsPerBlock * 32>>>(
        static_cast<const std::uint8_t*>(weight), x, out_dim, in_dim, epilogue, y);
}

template <typename Unit>
bool launch_warp(const void* weight, const float* x, int seq, int out_dim, int in_dim,
                 EpilogueArgs epilogue, float* y) {
    if (in_dim % Unit::kSize != 0) return false;
    for (int begin = 0; begin < seq; begin += kMaxSeqChunk) {
        const int count = std::min(kMaxSeqChunk, seq - begin);
        const int full = count - count % kTokensPerWarp;
        const int tail = count - full;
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
            launch_tile<Unit, kTokensPerWarp>(weight, chunk_x, full, out_dim, in_dim,
                                              chunk_args, chunk_y);
        }
        if (tail > 0) {
            launch_tile<Unit, 1>(
                weight, chunk_x + static_cast<std::size_t>(full) * in_dim, tail,
                out_dim, in_dim, tail_args,
                chunk_y + static_cast<std::size_t>(full) * out_dim);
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
