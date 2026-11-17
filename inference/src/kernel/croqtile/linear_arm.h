#pragma once

#include "kernel/cuda/linear.h"

#include <cstdint>

namespace instinct::kernel::croqtile {
// Linear via the generated WGMMA arm: packed Q4_0 weights run the dequant-in-
// fragment kernel, Q5_K weights are staged to f16 once per call and run the
// plain f16 GEMM. f32 activations in, f32 out to `y` [seq, out_dim]. The linear
// epilogue (None, Residual, SiluMul, Sigmoid, SoftplusAffine) is folded into the
// transpose/combine pass. Returns Unsupported for dtypes, shapes or devices the
// arm does not cover, so the plan falls back to Default.
cuda::Status linear_arm(const void* weight, std::int32_t w_type, const float* x,
                        int seq, int out_dim, int in_dim,
                        cuda::EpilogueArgs epilogue, float* y,
                        const cuda::Q4Activation* prepared);
}  // namespace instinct::kernel::croqtile
