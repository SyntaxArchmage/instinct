#pragma once

#include "status.h"

#include <cstdint>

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
// True when sigmoid_mul_strided_q8 covers (rows, size, gate_stride): the width
// is a whole number of 32-value blocks, so every value is live at one value per
// lane and a warp is exactly one q8 block.
bool sigmoid_mul_strided_q8_supported(int rows, int size, int gate_stride);
// sigmoid_mul_strided plus the q8 fill: writes the same f32 rows and quantizes
// the same values into the q8 workspace (values and per-block scales), then
// reports the fill's generation. The f32 rows are bitwise with
// sigmoid_mul_strided and the workspace is bitwise with quantize_activation_q8
// over those rows, so a Q4_0 linear over them can consume the workspace as a
// Q4Activation. No min-term plane is written, so a consumer must treat the
// handle as values-only.
Status sigmoid_mul_strided_q8(const float* value, const float* gate, int rows,
                              int size, int gate_stride, float* out,
                              std::uint64_t* generation);
// True when sigmoid_mul_strided_f16 covers (rows, size, gate_stride): the same
// whole-32-value-block width predicate as the q8 fill, so one warp is exactly
// one f16 quantizer block.
bool sigmoid_mul_strided_f16_supported(int rows, int size, int gate_stride);
// sigmoid_mul_strided plus the f16 tile fill: writes the same f32 rows and the
// f16 form of the same values into the caller-owned [rows, size] device buffer
// `tile`, in canonical row-major order and bitwise with the f32 -> f16 staging
// pass over those rows (the q8 block max, rounding and conversion of
// f32_to_f16_kernel). The f32 rows are bitwise with sigmoid_mul_strided, so a
// linear whose plan row consumes the tile is bitwise with the staged call.
Status sigmoid_mul_strided_f16(const float* value, const float* gate, int rows,
                               int size, int gate_stride, float* out, void* tile);
// out[r, c] = softplus(x[r, c] + bias[c]) * scale[c]; out may alias x.
Status softplus_affine(const float* x, const float* bias, const float* scale, int rows,
                       int cols, float* out);
}  // namespace instinct::kernel::cuda
