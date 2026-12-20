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
// dtypes and dead handles stage as usual. Partial seq 32 chunks of the Q4_0
// 17408x5120 down row, the Q4_1 17408x5120 down row, the wide 5120 split-2
// rows (attention wq, GDN z/wqkv and MLP gate/up), the attention wo 6144x5120
// row and the Q5_K 6144x5120 ssm_out row run unpadded 32-token WGMMA tiles and
// combine with a 32-token partial stride; wider partial chunks and the full
// tile pad to 128 tokens. The seq 32 gate/up, GDN pair and Q5_K ssm_out chunks
// also consume a live caller-owned f16 activation tile when present, skipping
// the q8-to-f16 staging pass. Returns Unsupported for dtypes, shapes or devices
// the arm does not cover, so the plan falls back to Default.
cuda::Status linear_arm(const void* weight, std::int32_t w_type, const float* x,
                        int seq, int out_dim, int in_dim,
                        cuda::EpilogueArgs epilogue, float* y,
                        const cuda::Q4Activation* prepared,
                        const cuda::F16Activation* prepared_f16);

// The fused MLP gate/up pair: gate_y = gate_weight * x and
// up_y = (up_weight * x) * silu(gate_y), bitwise with the two linear_arm
// calls. One activation staging and one paired combine replace the two calls'
// staging and the up combine's re-read of the gate output. The Q4_0
// 17408x5120 b3 route fuses at the 128-token tile and every 32-multiple
// partial prefill chunk; anything else returns Unsupported so the caller falls
// back to the two bitwise calls. `gate_y` may be null (the fused route then
// skips the gate store); `swiglu` optionally receives the f16 swiglu tile the
// down row can consume as a prepared activation; `prepared_f16` optionally
// names a caller-owned f16 tile of x, which replaces the staging pass at the
// full tile and at seq 32 (which stages the unpadded 32-row tile otherwise),
// while wider partial chunks stage the padded 128-row tile;
// `skip_up` drops the f32 up store when that down row will consume the tile
// instead (the caller resolves it from the down key).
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

// The GDN prologue's narrow F32 beta/alpha pair, as the wide pair entry's
// opt-in extra leg: every argument is linear_sigmoid_softplus_pair()'s. The
// caller opts in only where that entry takes its own single-launch route (an
// F32 weight on the narrow row-split path at a seq that fits one chunk), and
// skips its own launch when `narrow_launched` comes back true.
struct NarrowPairLeg {
    const void* sigmoid_weight;
    const void* softplus_weight;
    std::int32_t type;
    int out_dim;
    const float* bias;
    const float* scale;
    float* sigmoid_y;
    float* softplus_y;
};

// The fused GDN wqkv/z plan pair: y0 = weight0 * x and y1 = weight1 * x over
// one activation, bitwise with the two linear_arm calls. The matrices have
// different heights, so one activation staging and one paired combine replace
// the two calls' staging and combines; a live `prepared_f16` replaces the
// staging pass at the full 128-token tile, while a 32-multiple partial chunk
// consumes a live caller-owned tile or stages once from the prepared q8 handle
// (or x): the seq 32 chunk uses the unpadded 32-row activation and N=32
// artifact, wider chunks stage the padded 128-row tile, and both combine only
// their first seq token tiles. Only the plan's exact Q4_0 10240x5120 and
// 6144x5120 b3 split2 f16-partials pair fuses at seq 128 or a 32-multiple
// partial chunk up to it; anything else returns Unsupported so
// the caller falls back to the two bitwise calls. A non-null `narrow_leg` also runs
// the beta/alpha pair on the default stream between the wqkv grid and the join
// on z's overlay event, where it fills the slower wide row's tail; the leg is
// left alone (and `narrow_launched` stays false) for every shape the pair
// declines.
cuda::Status linear_pair_varying(
    const void* weight0, const void* weight1, std::int32_t type0,
    std::int32_t type1, const float* x, int seq, int out_dim0, int out_dim1,
    int in_dim, float* y0, float* y1, const cuda::Q4Activation* prepared,
    const cuda::F16Activation* prepared_f16,
    const NarrowPairLeg* narrow_leg = nullptr, bool* narrow_launched = nullptr);

// The fused attention prologue triple: y0 = weight0 * x, y1 = weight1 * x and
// y2 = weight2 * x over the caller-owned f16 activation tile, bitwise with the
// wq linear_arm call plus the wk/wv linear_pair call it replaces. The wq row
// runs its 2-way split f16-partials row (the same artifact linear_arm routes
// that shape to) on the default stream while the pair's two split8 GEMMs run on
// the arm's non-blocking overlay stream (one block of each co-resides per SM);
// one combine then reads all three partial sets after the pair's event, in each
// row's own split order. Only the plan's exact Q4_0 12288/1024/1024 x 5120
// prologue at the 128-token tile with a live caller-owned tile fuses; anything
// else returns Unsupported so the caller falls back to the two bitwise calls.
cuda::Status linear_triple(const void* weight0, const void* weight1,
                           const void* weight2, std::int32_t type0,
                           std::int32_t type1, std::int32_t type2, int seq,
                           int out_dim0, int out_dim1, int out_dim2, int in_dim,
                           float* y0, float* y1, float* y2,
                           const cuda::F16Activation* prepared_f16);
}  // namespace instinct::kernel::croqtile
