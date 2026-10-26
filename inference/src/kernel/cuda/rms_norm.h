#pragma once

namespace instinct::kernel::cuda {
// CUDA bring-up operator. Pointers are device pointers; x/out are [rows, size]
// row-major. Blocks until the kernel completes. Returns false for bad
// arguments or a launch/runtime error.
bool rms_norm(const float* x, const float* weight, int rows, int size, float eps,
              float* out);
}  // namespace instinct::kernel::cuda
