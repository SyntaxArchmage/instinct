#pragma once

#include "kernel/cuda/linear.h"

#include <cstdint>

namespace instinct::kernel::croqtile {
// Linear via the generated WGMMA arm: packed Q4_0 weights run the dequant-in-
// fragment kernel, Q5_K weights are staged to f16 once per call and run the
// plain f16 GEMM. f32 activations in, f32 out to `y` [seq, out_dim]. The linear
// epilogue (None, Residual, SiluMul, Sigmoid, SoftplusAffine) is folded into the
// transpose/combine pass. A live `prepared_f16` (from a fused gate/up call)
// replaces the Q4_0 activation quantize + stage with the arm's f16 tile; other
// dtypes and dead handles stage as usual. Returns Unsupported for dtypes,
// shapes or devices the arm does not cover, so the plan falls back to Default.
cuda::Status linear_arm(const void* weight, std::int32_t w_type, const float* x,
                        int seq, int out_dim, int in_dim,
                        cuda::EpilogueArgs epilogue, float* y,
                        const cuda::Q4Activation* prepared,
                        const cuda::F16Activation* prepared_f16);

// The fused MLP gate/up pair: gate_y = gate_weight * x and
// up_y = (up_weight * x) * silu(gate_y), bitwise with the two linear_arm
// calls. One activation staging and one paired combine replace the two calls'
// staging and the up combine's re-read of the gate output. Only the plan's
// exact Q4_0 17408x5120 b3 route fuses at seq 128; anything else returns
// Unsupported so the caller falls back to the two bitwise calls. `gate_y` may
// be null (the fused route then skips the gate store); `swiglu` optionally
// receives the f16 swiglu tile the down row can consume as a prepared
// activation; `prepared_f16` optionally names a caller-owned f16 tile of x,
// which replaces the staging pass; `skip_up` drops the f32 up store when that
// down row will consume the tile instead (the caller resolves it from the down
// key).
cuda::Status linear_gate_up(const void* gate_weight, const void* up_weight,
                            std::int32_t gate_type, std::int32_t up_type,
                            const float* x, int seq, int out_dim, int in_dim,
                            float* gate_y, float* up_y,
                            const cuda::Q4Activation* prepared,
                            cuda::F16Activation* swiglu, bool skip_up,
                            const cuda::F16Activation* prepared_f16 = nullptr);

// The fused wk/wv plan pair: y0 = weight0 * x and y1 = weight1 * x over one
// activation, bitwise with the two linear_arm calls. One activation staging and
// one paired combine replace the two calls' staging and combines; a live
// `prepared_f16` (a caller-owned tile of x) replaces the staging pass. Only the
// plan's exact Q4_0 1024x5120 split8 f16-partials route fuses at seq 128;
// anything else returns Unsupported so the caller falls back to the two
// bitwise calls.
cuda::Status linear_pair(const void* weight0, const void* weight1,
                         std::int32_t type0, std::int32_t type1,
                         const float* x, int seq, int out_dim, int in_dim,
                         float* y0, float* y1,
                         const cuda::Q4Activation* prepared,
                         const cuda::F16Activation* prepared_f16);

// The fused GDN wqkv/z plan pair: y0 = weight0 * x and y1 = weight1 * x over
// one activation, bitwise with the two linear_arm calls. The matrices have
// different heights, so one activation staging and one paired combine replace
// the two calls' staging and combines; a live `prepared_f16` replaces the
// staging pass. Only the plan's exact Q4_0 10240x5120 and 6144x5120 b3 split2
// f16-partials pair fuses at seq 128; anything else returns Unsupported so the
// caller falls back to the two bitwise calls.
cuda::Status linear_pair_varying(const void* weight0, const void* weight1,
                                 std::int32_t type0, std::int32_t type1,
                                 const float* x, int seq, int out_dim0,
                                 int out_dim1, int in_dim, float* y0, float* y1,
                                 const cuda::Q4Activation* prepared,
                                 const cuda::F16Activation* prepared_f16);

// The fused attention prologue triple: y0 = weight0 * x, y1 = weight1 * x and
// y2 = weight2 * x over the caller-owned f16 activation tile, bitwise with the
// wq linear_arm call plus the wk/wv linear_pair call it replaces. The wq row
// runs its unsplit pipe and transpose on the default stream while the pair's
// two split8 GEMMs run on the arm's non-blocking overlay stream (one block of
// each co-resides per SM); one paired combine then reads both partial sets
// after the pair's event. Only the plan's exact Q4_0 12288/1024/1024 x 5120
// prologue at the 128-token tile with a live caller-owned tile fuses; anything
// else returns Unsupported so the caller falls back to the two bitwise calls.
cuda::Status linear_triple(const void* weight0, const void* weight1,
                           const void* weight2, std::int32_t type0,
                           std::int32_t type1, std::int32_t type2, int seq,
                           int out_dim0, int out_dim1, int out_dim2, int in_dim,
                           float* y0, float* y1, float* y2,
                           const cuda::F16Activation* prepared_f16);
}  // namespace instinct::kernel::croqtile
