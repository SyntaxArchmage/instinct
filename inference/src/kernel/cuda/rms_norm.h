#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// Pointers are device pointers; x/out use in_stride/out_stride elements per row.
// out may alias x when out_stride <= in_stride. Blocks until the kernel
// completes. Returns Error for bad arguments or a launch/runtime error.
Status rms_norm_strided(const float* x, const float* weight, int rows, int size,
                        int in_stride, int out_stride, float eps, float* out);

// Contiguous overload (stride == size).
Status rms_norm(const float* x, const float* weight, int rows, int size, float eps,
                float* out);
}  // namespace instinct::kernel::cuda
