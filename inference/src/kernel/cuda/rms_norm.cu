#include "rms_norm.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
constexpr int kThreads = 256;

__global__ void rms_norm_kernel(const float* __restrict__ x,
                                const float* __restrict__ weight, int size, float eps,
                                float* __restrict__ out) {
    const int row = static_cast<int>(blockIdx.x);
    const float* row_x = x + static_cast<std::size_t>(row) * size;
    float* row_out = out + static_cast<std::size_t>(row) * size;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < size; i += kThreads) {
        const float value = row_x[i];
        sum_sq += value * value;
    }

    __shared__ float partial[kThreads];
    partial[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
        __syncthreads();
    }

    const float scale = rsqrtf(partial[0] / static_cast<float>(size) + eps);
    for (int i = threadIdx.x; i < size; i += kThreads) {
        row_out[i] = row_x[i] * scale * weight[i];
    }
}
}  // namespace

bool rms_norm(const float* x, const float* weight, int rows, int size, float eps,
              float* out) {
    if (x == nullptr || weight == nullptr || out == nullptr || rows <= 0 || size <= 0) {
        return false;
    }
    rms_norm_kernel<<<rows, kThreads>>>(x, weight, size, eps, out);
    return cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
}
}  // namespace instinct::kernel::cuda
