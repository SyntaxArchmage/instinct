#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// Elementwise device ops. `out` may alias an input; elements are independent.
// All pointers are device pointers; synchronous.
Status sigmoid(const float* x, int size, float* out);
Status silu(const float* x, int size, float* out);
Status softplus(const float* x, int size, float* out);
Status mul(const float* a, const float* b, int size, float* out);
Status residual_add(const float* a, const float* b, int size, float* out);
// out[r, i] = value[r, i] * sigmoid(gate[r * gate_stride + i]); value/out are
// contiguous [rows, size], the gate rows carry an explicit element stride.
// out may alias value.
Status sigmoid_mul_strided(const float* value, const float* gate, int rows, int size,
                           int gate_stride, float* out);
}  // namespace instinct::kernel::cuda
