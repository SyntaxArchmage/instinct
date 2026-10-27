#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// Elementwise device ops. `out` may alias an input; elements are independent.
// All pointers are device pointers; synchronous.
Status sigmoid(const float* x, int size, float* out);
Status silu(const float* x, int size, float* out);
Status softplus(const float* x, int size, float* out);
Status mul(const float* a, const float* b, int size, float* out);
// General vector add; the block chains fuse this into linear_residual.
Status residual_add(const float* a, const float* b, int size, float* out);
// out[i] = value[i] * silu(gate[i]); out may alias either input.
Status silu_mul(const float* value, const float* gate, int size, float* out);
// out[r, i] = value[r, i] * sigmoid(gate[r * gate_stride + i]); value/out are
// contiguous [rows, size], the gate rows carry an explicit element stride.
// out may alias value.
Status sigmoid_mul_strided(const float* value, const float* gate, int rows, int size,
                           int gate_stride, float* out);
// out[r, c] = softplus(x[r, c] + bias[c]) * scale[c]; out may alias x.
Status softplus_affine(const float* x, const float* bias, const float* scale, int rows,
                       int cols, float* out);
}  // namespace instinct::kernel::cuda
