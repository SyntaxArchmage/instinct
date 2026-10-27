#pragma once

#include "status.h"

#include <cstdint>

namespace instinct::kernel::cuda {
// True when CUDA linear has a fused kernel for w_type.
bool linear_supports(std::int32_t w_type);

// Device-resident matrix [out_dim, in_dim] times x [seq, in_dim], writing
// y [seq, out_dim]. All pointers are device pointers; synchronous.
// F32, Q4_0, Q4_1, Q5_K, and Q6_K are implemented; other types return
// Unsupported. Kernels require in_dim to be a multiple of the type's unit
// (32 for F32/Q4_0/Q4_1, 256 for Q5_K/Q6_K); misalignment returns Error
// rather than Unsupported.
// The 32-element units are read through 16-bit aligned qs words and the
// activations through float2, so unit starts must be 2-byte aligned and x/y
// rows 8-byte aligned (in_dim multiple of 32 guarantees the latter for
// cudaMalloc-backed storage).
// Large seq values are split across launches internally.
Status linear(const void* weight, std::int32_t w_type, const float* x, int seq,
              int out_dim, int in_dim, float* y);
}  // namespace instinct::kernel::cuda
