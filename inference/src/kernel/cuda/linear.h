#pragma once

#include "q4_activation.h"
#include "status.h"

#include <cstdint>

namespace instinct::kernel::cuda {
// The epilogue carrier: one optional [seq, out_dim] tensor plus optional
// [out_dim] bias/scale vectors. Passed by value to the launch chain and to
// alternate linear arms (which must reproduce the same semantics).
enum class Epilogue { None, Residual, SiluMul, Sigmoid, SoftplusAffine };

struct EpilogueArgs {
    Epilogue kind = Epilogue::None;
    const float* data = nullptr;
    const float* bias = nullptr;
    const float* scale = nullptr;
};

// An f16 activation tile [seq, in_dim] consumed by a linear arm in place of its
// own staging pass. Two producers fill it: a fused gate/up call writes the
// arm-owned thread-local tile and stamps its generation, and a caller that owns
// the buffer (the MLP's pre-norm producer) names it with `data` instead. The
// arm-owned form needs the current arm generation, seq and width; the
// caller-owned form needs a non-null `data` and the matching seq/width (the
// owner keeps the tile alive for the call, and pads it to the full arm tile
// when the consumer takes a split route). The consumer ignores a dead or
// mismatched handle and stages the activation from the f32 input as usual, so a
// stale tile is never silently used.
struct F16Activation {
    int seq = 0;
    int in_dim = 0;
    std::uint64_t generation = 0;
    // Caller-owned tile (device pointer); null selects the arm-owned tile,
    // which the generation validates.
    const void* data = nullptr;
};

// The generic linear argument contract shared by every entry and arm.
bool valid_linear_args(const void* weight, const float* x, const float* y, int seq,
                       int out_dim, int in_dim);

// True when CUDA linear has a fused kernel for w_type.
bool linear_supports(std::int32_t w_type);

// True when the linear path quantizes x to int8 per 32-element block before
// the dp4a kernel (Q4_0, Q4_1, and Q5_K). Callers comparing against a float
// reference must apply the same block quantization first.
bool linear_quantizes_activation(std::int32_t w_type);

// Fills the thread-local q8 workspace from x (whole seq, no chunking) for
// alternate linear arms that need the quantized activation. Returns false on an
// invalid shape or when the workspace cannot grow.
bool quantize_activation_q8(const float* x, int seq, int in_dim);

// Device-resident matrix [out_dim, in_dim] times x [seq, in_dim], writing
// y [seq, out_dim]. All pointers are device pointers; synchronous.
// F32, Q4_0, Q4_1, Q5_K, Q6_K, and Q8_0 are implemented; other types return
// Unsupported. Kernels require in_dim to be a multiple of the type's unit
// (32 for F32/Q4_0/Q4_1/Q8_0, 256 for Q5_K/Q6_K); misalignment returns Error
// rather than Unsupported.
// The lane mapping reads Q4_0 qs spans as 16-bit words, F32 tiles as float4,
// and the Q5_K dp4a path as uint32 words; Q4_1 rides the q4 dp4a tile. Unit
// starts are therefore at least 2-byte aligned (4-byte for Q5_K). x rows are
// read as float4 (in_dim multiple of 32 keeps them 16-byte aligned for
// cudaMalloc-backed storage); y is written element-wise.
// Large seq values are split across launches internally. `prepared` optionally
// names an activation already quantized into the q8 workspace by rms_norm_q4
// (values and scales) or rms_norm_silu_mul_q8 (values, scales and the min-term
// plane); it is used for Q4_0/Q4_1 weights and for Q5_K when the handle's
// with_terms bit says the min-term plane is part of the fill, and must match
// seq/in_dim. `prepared_f16` optionally names a caller-owned f16 tile of x: a
// routed arm consumes it and skips its staging pass, and any other route stages
// or quantizes from x as usual, so the tile is only a saving.
Status linear(const void* weight, std::int32_t w_type, const float* x, int seq,
              int out_dim, int in_dim, float* y,
              const Q4Activation* prepared = nullptr,
              const F16Activation* prepared_f16 = nullptr);

// Two plain matrices of identical shape over one activation in a single
// launch: y0 = weight0 * x and y1 = weight1 * x. Each block runs the
// single-matrix path's arithmetic for one arm, so both outputs are bitwise
// with the two separate calls. Only the Q4_0 dp4a path fuses; any other
// type, type pair, or seq outside one launch chunk falls back to two
// dispatches (still bitwise). `prepared_f16` has the same saving-only contract
// as linear(): a live tile replaces the staging pass, and a dead or mismatched
// handle is ignored.
Status linear_pair(const void* weight0, const void* weight1, std::int32_t type0,
                   std::int32_t type1, const float* x, int seq, int out_dim,
                   int in_dim, float* y0, float* y1,
                   const Q4Activation* prepared = nullptr,
                   const F16Activation* prepared_f16 = nullptr);

// The MLP gate/up pair: gate_y = gate_weight * x and
// up_y = (up_weight * x) * silu(gate_y), in one call over the shared
// activation. When both rows are the plan's arm this stages the activation
// once and runs one paired combine (no re-read of gate_y), and both outputs are
// bitwise with linear() + linear_silu_mul(); otherwise it falls back to those
// two dispatches (still bitwise, including their stale-handle rejection).
// `gate_y` may be null: the fused route then skips the gate store. `swiglu`
// optionally receives an f16 handle to the swiglu output (filled only when the
// fused route runs; the fallback leaves it empty), which linear_residual can
// consume as a prepared activation. `prepared_f16` optionally names a
// caller-owned f16 tile of this call's x: the fused route consumes it and skips
// its staging pass (the fallback stages from x as usual, so the tile is only a
// saving, never a semantic change). `down_type` is the weight type of the down
// row that consumes the swiglu: when its plan key resolves to the arm and the
// type is f16-capable, the fused route drops the f32 up store (the f16 tile
// replaces it); otherwise up_y is written exactly as before. `up_q8` optionally
// receives the term-free q8 handle of the swiglu output written into the
// secondary workspace by the fused multi-token gate/up epilogue when both
// matrices are Q4_0, down_type is Q4_0/Q4_1, seq is 2..4, in_dim and out_dim
// are multiples of 32 and the full row tile applies; the up f32 store is then
// skipped and the handle can feed linear_residual directly. Any non-fusing path
// leaves it empty.
Status linear_gate_up(const void* gate_weight, const void* up_weight,
                      std::int32_t gate_type, std::int32_t up_type,
                      const float* x, int seq, int out_dim, int in_dim,
                      float* gate_y, float* up_y,
                      const Q4Activation* prepared = nullptr,
                      F16Activation* swiglu = nullptr,
                      std::int32_t down_type = -1,
                      const F16Activation* prepared_f16 = nullptr,
                      Q4Activation* up_q8 = nullptr);

// True when linear_residual for this weight type and shape routes to the
// CroqTile Q5_K arm that consumes a live prepared f16 tile instead of reading
// the f32 input rows. A tile producer may pass no f32 row destination when this
// returns true; every other route still needs the f32 rows.
bool linear_residual_consumes_f16_tile(std::int32_t w_type, int seq, int out_dim,
                                       int in_dim);

// Fused epilogue: y = residual + weight * x, with residual [seq, out_dim].
// Same type/alignment contract as linear. y may alias residual but not x;
// saves a separate residual_add launch and pass over y in the block chains.
// `prepared_f16` optionally names an f16 activation written by a fused
// linear_gate_up call; a live, shape-matching handle replaces x's quantize +
// stage, and any other handle is ignored (x is staged as usual). `prepared`
// optionally names a q8 activation from rms_norm_q4 or rms_norm_silu_mul_q8
// under the same reuse rules as linear().
Status linear_residual(const void* weight, std::int32_t w_type, const float* x,
                       int seq, int out_dim, int in_dim, const float* residual,
                       float* y,
                       const F16Activation* prepared_f16 = nullptr,
                       const Q4Activation* prepared = nullptr);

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

// Two narrow F32 matrices over one activation in a single launch:
// sigmoid_y = sigmoid(sigmoid_weight * x), softplus_y =
// softplus(softplus_weight * x + bias) * scale. Each block's arithmetic is the
// single-matrix path's, so both outputs are bitwise with the separate calls;
// shapes outside the narrow row-split path fall back to two dispatches.
Status linear_sigmoid_softplus_pair(
    const void* sigmoid_weight, const void* softplus_weight, std::int32_t w_type,
    const float* x, int seq, int out_dim, int in_dim, const float* bias,
    const float* scale, float* sigmoid_y, float* softplus_y,
    const Q4Activation* prepared = nullptr);

// Fused epilogue: y[r,o] = softplus((weight * x)[r,o] + bias[o]) * scale[o],
// with bias/scale [out_dim]. Same type/alignment contract as linear.
Status linear_softplus_affine(const void* weight, std::int32_t w_type, const float* x,
                              int seq, int out_dim, int in_dim, const float* bias,
                              const float* scale, float* y,
                              const Q4Activation* prepared = nullptr);

// One decode-width launch for two plain Q4_0 projections of different out_dim
// plus the narrow sigmoid/softplus pair over one activation:
//   wide_y     = wide_weight * x,
//   second_y   = second_weight * x,
//   sigmoid_y  = sigmoid(sigmoid_weight * x),
//   softplus_y = softplus(softplus_weight * x + bias) * scale.
// The narrow rows ride the head of the grid, where their latency-limited
// blocks hide under the wide Q4_0 stream; the Q4_0 blocks follow as uniform
// one-row-per-warp blocks, the wide matrix's row blocks then the second's. The
// route is seq == 1 with two Q4_0 wide matrices, second_out_dim <= wide_out_dim,
// a narrow pair on the F32 narrow lane path or a Q8_0 pair with
// narrow_out_dim <= 64, a 32-aligned in_dim and a live prepared handle (a null
// handle quantizes the row once). Every output is then bitwise with the calls
// this replaces -- linear() twice and linear_sigmoid_softplus_pair() -- and
// every other width, shape and type keeps those three dispatches byte for
// byte, including their stale-handle and unsupported-type errors.
// `prepared_f16` optionally names a caller-owned f16 tile of x for the two wide
// rows: a live tile replaces their staging pass and anything else keeps the
// staging exactly as before. When the two wide rows fuse through the CroqTile
// arm and the narrow pair is on its own single-launch route, that entry issues
// the pair inside its wide-pair window (between the wqkv grid and the z join)
// instead of after the combined store, which is a schedule change only: the
// outputs stay bitwise with the three dispatches.
Status linear_q4_pair_narrow_pair(
    const void* wide_weight, const void* second_weight,
    const void* sigmoid_weight, const void* softplus_weight,
    std::int32_t wide_type, std::int32_t second_type, std::int32_t narrow_type,
    const float* x, int seq, int wide_out_dim, int second_out_dim,
    int narrow_out_dim, int in_dim, const float* bias, const float* scale,
    float* wide_y, float* second_y, float* sigmoid_y, float* softplus_y,
    const Q4Activation* prepared = nullptr,
    const F16Activation* prepared_f16 = nullptr);

// One launch for three plain Q4_0 projections over one activation:
//   first_y  = first_weight * x,
//   second_y = second_weight * x,
//   third_y  = third_weight * x.
// At the deployed decode width each block runs one row per warp with the
// single-row dp4a tile's unit order and warp_sum, so every output is bitwise
// with the call this entry replaces; the first matrix's row blocks head the
// grid, then the second's, then the third's, so the whole grid packs into
// uniform waves. The route is seq == 1 with three Q4_0 matrices, a 32-aligned
// in_dim and a live prepared handle (a null handle quantizes the row once).
// At the plan's registered prefill tile with a live caller-owned f16 tile the
// entry instead runs the CroqTile triple arm (wq's unsplit pipe overlapped
// with the wk/wv pair's two split8 GEMMs on a second stream), which is also
// bitwise with the two calls. Every other width, type and handle state keeps
// the calls the model makes -- linear() + linear_pair() -- byte for byte
// (three singles when the two smaller matrices differ in height, which the pair
// entry cannot take), including their stale-handle and unsupported-type errors.
// `prepared_f16` optionally names a caller-owned f16 tile of x; every call it
// forwards to consumes a live tile and stages from x otherwise.
Status linear_q4_triple(
    const void* first_weight, const void* second_weight, const void* third_weight,
    std::int32_t first_type, std::int32_t second_type, std::int32_t third_type,
    const float* x, int seq, int first_out_dim, int second_out_dim,
    int third_out_dim, int in_dim, float* first_y, float* second_y, float* third_y,
    const Q4Activation* prepared = nullptr,
    const F16Activation* prepared_f16 = nullptr);
}  // namespace instinct::kernel::cuda
