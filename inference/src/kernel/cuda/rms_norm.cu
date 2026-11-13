#include "rms_norm.h"

#include "activation.cuh"
#include "launch.cuh"
#include "q8_workspace.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
// One block per row; wide rows get a wider block so a single-SM reduction is
// not latency-bound (hidden 5120 is ~3x faster than the 256-thread cap).
constexpr int kRmsMaxThreads = 1024;

template <bool WithGate>
__global__ void rms_norm_kernel(const float* x, const float* __restrict__ weight,
                                const float* gate, int size, int in_stride,
                                int out_stride, float eps, float* out) {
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
}
// Fused RMS norm + Q4_0 activation quantization. One warp owns one 32-element
// block per iteration so the block max is a warp shuffle reduction and every
// lane writes one int8 value; the f32 output uses the same strided reduction
// as rms_norm_kernel's wide-row path, so it is bitwise identical there.
__global__ void rms_norm_q8_kernel(const float* x, const float* __restrict__ weight,
                                   int size, float eps, float* out,
                                   int8_t* __restrict__ q8,
                                   float* __restrict__ scales) {
    const int row = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * size;
    float* row_out = out + static_cast<std::size_t>(row) * size;
    int8_t* row_q8 = q8 + static_cast<std::size_t>(row) * size;
    float* row_scales =
        scales + static_cast<std::size_t>(row) * (size / kQ8BlockValues);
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
        const int unit_base = safe_unit * kQ8BlockValues;
        const int index = unit_base + lane_in_block * 4;
        const float4 xv = *reinterpret_cast<const float4*>(row_x + index);
        const float4 wv = *reinterpret_cast<const float4*>(weight + index);
        const float4 normalized = {xv.x * scale * wv.x, xv.y * scale * wv.y,
                                   xv.z * scale * wv.z, xv.w * scale * wv.w};
        if (unit < units) {
            *reinterpret_cast<float4*>(row_out + index) = normalized;
        }
        float max_abs = fmaxf(fmaxf(fabsf(normalized.x), fabsf(normalized.y)),
                              fmaxf(fabsf(normalized.z), fabsf(normalized.w)));
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            max_abs = fmaxf(max_abs,
                            __shfl_xor_sync(0xffffffffu, max_abs, offset, 8));
        }
        const float qscale = q8_scale(max_abs);
        const float inv = q8_inv_scale(qscale);
        const int packed = (q8_value(normalized.x, inv) & 0xFF) |
                           ((q8_value(normalized.y, inv) & 0xFF) << 8) |
                           ((q8_value(normalized.z, inv) & 0xFF) << 16) |
                           ((q8_value(normalized.w, inv) & 0xFF) << 24);
        if (unit < units) {
            *reinterpret_cast<int*>(row_q8 + unit_base +
                                    q8_group_offset(lane_in_block)) = packed;
            if (lane_in_block == 0) row_scales[safe_unit] = qscale;
        }
    }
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
    rms_norm_kernel<WithGate><<<rows, warp_threads<kRmsMaxThreads>(size)>>>(
        x, weight, gate, size, in_stride, out_stride, eps, out);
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

Status rms_norm(const float* x, const float* weight, int rows, int size, float eps,
                float* out) {
    return rms_norm_strided(x, weight, rows, size, size, size, eps, out);
}

Status rms_norm_q4(const float* x, const float* weight, int rows, int size, float eps,
                   float* out, Q4Activation* activation) {
    if (activation == nullptr) {
        return rms_norm(x, weight, rows, size, eps, out);
    }
    if (x == nullptr || weight == nullptr || out == nullptr || rows <= 0 || size <= 0 ||
        size % kQ8BlockValues != 0) {
        return Status::Error;
    }
    if (!ensure_q8_workspace(static_cast<std::size_t>(rows) * size)) {
        return Status::Error;
    }
    rms_norm_q8_kernel<<<rows, warp_threads<kRmsMaxThreads>(size)>>>(
        x, weight, size, eps, out, q8_workspace.values, q8_workspace.scales);
    const Status status = finish_launch();
    if (status == Status::Ok) *activation = {rows, size, advance_q8_generation()};
    return status;
}
}  // namespace instinct::kernel::cuda
