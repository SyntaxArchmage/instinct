#pragma once

#include <cuda_runtime.h>

namespace instinct::kernel::cuda {
// Scalar activations shared by the elementwise and fused epilogue kernels.
__device__ __forceinline__ float sigmoid_value(float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ __forceinline__ float silu_value(float value) {
    return value * sigmoid_value(value);
}

__device__ __forceinline__ float softplus_value(float value) {
    return value > 20.0f ? value : logf(1.0f + expf(value));
}
}  // namespace instinct::kernel::cuda
