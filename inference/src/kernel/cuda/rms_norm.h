#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// Pointers are device pointers; x/out are [rows, size] row-major. Blocks until
// the kernel completes. Returns Error for bad arguments or a launch/runtime
// error.
Status rms_norm(const float* x, const float* weight, int rows, int size, float eps,
                float* out);
}  // namespace instinct::kernel::cuda
