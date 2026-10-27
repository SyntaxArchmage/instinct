#include "rms_norm.h"

#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
// One block per row; wide rows get a wider block so a single-SM reduction is
// not latency-bound (hidden 5120 is ~3x faster than the 256-thread cap).
constexpr int kRmsMaxThreads = 1024;

__global__ void rms_norm_kernel(const float* x, const float* __restrict__ weight,
                                int size, int in_stride, int out_stride, float eps,
                                float* out) {
    const int row = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * in_stride;
    float* row_out = out + static_cast<std::size_t>(row) * out_stride;
    const int lane = static_cast<int>(threadIdx.x);

    if (size <= static_cast<int>(blockDim.x)) {
        const float value = lane < size ? row_x[lane] : 0.0f;
        const float scale =
            rsqrtf(block_sum(value * value) / static_cast<float>(size) + eps);
        if (lane < size) row_out[lane] = value * scale * weight[lane];
    } else {
        const float scale =
            rsqrtf(block_sum_sq(row_x, size) / static_cast<float>(size) + eps);
        for (int i = lane; i < size; i += blockDim.x) {
            row_out[i] = row_x[i] * scale * weight[i];
        }
    }
}
}  // namespace

Status rms_norm_strided(const float* x, const float* weight, int rows, int size,
                        int in_stride, int out_stride, float eps, float* out) {
    if (x == nullptr || weight == nullptr || out == nullptr || rows <= 0 || size <= 0 ||
        in_stride < size || out_stride < size) {
        return Status::Error;
    }
    rms_norm_kernel<<<rows, warp_threads<kRmsMaxThreads>(size)>>>(
        x, weight, size, in_stride, out_stride, eps, out);
    return finish_launch();
}

Status rms_norm(const float* x, const float* weight, int rows, int size, float eps,
                float* out) {
    return rms_norm_strided(x, weight, rows, size, size, size, eps, out);
}
}  // namespace instinct::kernel::cuda
