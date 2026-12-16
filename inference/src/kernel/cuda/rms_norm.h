#pragma once

#include "linear.h"
#include "q4_activation.h"
#include "status.h"

#include <cstdint>

namespace instinct::kernel::cuda {
// Pointers are device pointers; x/out use in_stride/out_stride elements per row.
// out may alias x when out_stride <= in_stride. Blocks until the kernel
// completes. Returns Error for bad arguments or a launch/runtime error.
Status rms_norm_strided(const float* x, const float* weight, int rows, int size,
                        int in_stride, int out_stride, float eps, float* out);

// Contiguous overload (stride == size).
Status rms_norm(const float* x, const float* weight, int rows, int size, float eps,
                float* out);

// Fused epilogue: out = rms_norm(x) * silu(gate), all [rows, size] contiguous.
// out may alias x or gate.
Status rms_norm_silu_mul(const float* x, const float* weight, const float* gate,
                         int rows, int size, float eps, float* out);

// True when rms_norm_silu_mul_q8 covers (rows, size): the epilogue's
// one-value-per-lane width with whole 32-value blocks, so every value is live
// and a warp is exactly one q8 block.
bool rms_norm_silu_mul_q8_supported(int rows, int size);

// rms_norm_silu_mul plus the q8 fill: writes the same f32 row and quantizes the
// same values into the q8 workspace (values, per-block scales and the min-term
// plane), then reports the fill's generation. The f32 row is bitwise with
// rms_norm_silu_mul and the workspace is bitwise with quantize_activation_q8
// over that row, so a Q5_K linear over it can consume the workspace as a
// Q4Activation with with_terms set. Only the reported shape (rows, size) is
// covered; the caller names the consumer's [seq, in_dim] in the handle.
Status rms_norm_silu_mul_q8(const float* x, const float* weight, const float* gate,
                            int rows, int size, float eps, float* out,
                            std::uint64_t* generation);

// rms_norm_silu_mul plus the f16 tile fill: writes the same f32 rows when
// `out` is non-null and the f16 form of the same values into the caller-owned
// [rows, size] device buffer `tile`, in canonical row-major order and bitwise
// with the f32 -> f16 staging pass over those rows. `tile` is required; `out`
// may be null when the tile's consumer owns the activation, in which case only
// the f16 tile is written and the f32 row store is skipped. It takes the q8
// variant's one-value-per-lane widths (whole 32-value blocks, so one warp is
// one quantizer block) but fills no q8 workspace; the f32 rows are bitwise with
// rms_norm_silu_mul, so a linear whose plan row consumes the tile is bitwise
// with the staged call.
Status rms_norm_silu_mul_f16(const float* x, const float* weight, const float* gate,
                             int rows, int size, float eps, float* out, void* tile);

// Writes the f32 normalized rows and quantizes the same values per 32-element
// block into the q8 workspace, filling a Q4Activation that linear_* can reuse.
// `tile` optionally names a caller-owned [rows, size] f16 tile (device pointer
// in `tile->data`): the same pass also writes the f16 form of the values it
// quantizes, in canonical row-major order and bitwise with the q8->f16 staging
// of this fill, then stamps the handle's seq/size so a fused linear can consume
// the tile and skip its own staging pass. A null `tile` or null `tile->data`
// fills no tile; a null `activation` skips the q8 fill (and its workspace) while
// the tile is still written. size must be a multiple of 32; out may not alias x.
Status rms_norm_q4(const float* x, const float* weight, int rows, int size,
                   float eps, float* out, Q4Activation* activation,
                   F16Activation* tile = nullptr);
}  // namespace instinct::kernel::cuda
