#pragma once

#include "kernel/cuda/linear.h"

#include <cstdint>

namespace instinct::kernel::croqtile {
// Q4_0 linear via the generated WGMMA arm: packed Q4_0 weights in, f32
// activations out to `y` [seq, out_dim]. The linear epilogue (None, Residual,
// SiluMul, Sigmoid, SoftplusAffine) is folded into the transpose. Returns
// Unsupported for shapes or devices the arm does not cover, so the plan falls
// back to Default.
cuda::Status linear_q4_0(const void* weight, std::int32_t w_type, const float* x,
                         int seq, int out_dim, int in_dim,
                         cuda::EpilogueArgs epilogue, float* y,
                         const cuda::Q4Activation* prepared);
}  // namespace instinct::kernel::croqtile
