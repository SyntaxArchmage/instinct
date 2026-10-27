#include "rms_norm.h"

#include "activation.cuh"
#include "launch.cuh"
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
}  // namespace instinct::kernel::cuda
