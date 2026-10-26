#include "rms_norm.h"

#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
__global__ void rms_norm_kernel(const float* __restrict__ x,
                                const float* __restrict__ weight, int size, float eps,
                                float* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * size;
    float* row_out = out + static_cast<std::size_t>(row) * size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        const float value = row_x[i];
        sum_sq += value * value;
    }
    const float scale = rsqrtf(block_sum(sum_sq) / static_cast<float>(size) + eps);
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        row_out[i] = row_x[i] * scale * weight[i];
    }
}
}  // namespace

Status rms_norm(const float* x, const float* weight, int rows, int size, float eps,
                float* out) {
    if (x == nullptr || weight == nullptr || out == nullptr || rows <= 0 || size <= 0) {
        return Status::Error;
    }
    rms_norm_kernel<<<rows, kMaxBlockThreads>>>(x, weight, size, eps, out);
    return to_status(cudaGetLastError() == cudaSuccess &&
                     cudaStreamSynchronize(nullptr) == cudaSuccess);
}
}  // namespace instinct::kernel::cuda
