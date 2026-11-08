#pragma once

#include "q4_activation.h"
#include "status.h"

#include <cstdint>

namespace instinct::kernel::cuda {
// Largest row count whose Q5_K result stays on the f32 lane path, so every
// output row is bitwise with a seq=1 call. Serving decode groups are at most
// this wide; wider calls (prefill) take the dp4a full tiles.
inline constexpr int kRowExactMaxTokens = 16;

// True when CUDA linear has a fused kernel for w_type.
bool linear_supports(std::int32_t w_type);

// Device-resident matrix [out_dim, in_dim] times x [seq, in_dim], writing
// y [seq, out_dim]. All pointers are device pointers; synchronous.
// F32, Q4_0, Q4_1, Q5_K, Q6_K, and Q8_0 are implemented; other types return
// Unsupported. Kernels require in_dim to be a multiple of the type's unit
// (32 for F32/Q4_0/Q4_1/Q8_0, 256 for Q5_K/Q6_K); misalignment returns Error
// rather than Unsupported.
// The lane mapping reads Q4_0 qs spans as 16-bit words, Q4_1 spans as 32-bit
// words, F32 tiles as float4, and the Q5_K decode path as uint2/uint32 words;
// unit starts are therefore at least 2-byte aligned, and Q5_K units 8-byte
// aligned. x rows are read as float4 (in_dim multiple of 32 keeps them
// 16-byte aligned for cudaMalloc-backed storage); y is written element-wise.
// Large seq values are split across launches internally. `prepared` optionally
// names a Q4_0 activation quantized by rms_norm_q4; it is used only
// for Q4_0 weights and must match seq/in_dim.
Status linear(const void* weight, std::int32_t w_type, const float* x, int seq,
              int out_dim, int in_dim, float* y,
              const Q4Activation* prepared = nullptr);

// Fused epilogue: y = residual + weight * x, with residual [seq, out_dim].
// Same type/alignment contract as linear. y may alias residual but not x;
// saves a separate residual_add launch and pass over y in the block chains.
Status linear_residual(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, const float* residual,
                       float* y);

// Fused epilogue: y = (weight * x) * silu(gate), with gate [seq, out_dim].
// y may alias gate but not x.
Status linear_silu_mul(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, const float* gate, float* y,
                       const Q4Activation* prepared = nullptr);

// Fused epilogue: y = sigmoid(weight * x). Same type/alignment contract as
// linear.
Status linear_sigmoid(const void* weight, std::int32_t w_type, const float* x,
                      int seq, int out_dim, int in_dim, float* y,
                      const Q4Activation* prepared = nullptr);

// Fused epilogue: y[r,o] = softplus((weight * x)[r,o] + bias[o]) * scale[o],
// with bias/scale [out_dim]. Same type/alignment contract as linear.
Status linear_softplus_affine(const void* weight, std::int32_t w_type, const float* x,
                              int seq, int out_dim, int in_dim, const float* bias,
                              const float* scale, float* y,
                              const Q4Activation* prepared = nullptr);
}  // namespace instinct::kernel::cuda
