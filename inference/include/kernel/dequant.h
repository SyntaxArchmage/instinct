#pragma once

#include "kernel/quant.h"

#include <cstddef>
#include <cstdint>

namespace instinct::kernel {
// CPU per-block dequantization. Type IDs, block geometry, and the sampler of
// the largest block live in kernel/quant.h; this header only owns the f32
// expansion API.

// Per-block dequantizer: expands one block of quant_block_size(type) values
// from `src` into `dst`. Returns nullptr for kTypeF32 and unsupported types.
using DequantBlockFn = void (*)(const std::uint8_t* src, float* dst);
DequantBlockFn dequant_block_fn(std::int32_t type);

// Dequantize `elements` values from a packed block stream into f32.
// `elements` must be a multiple of quant_block_size(type); `src` must hold
// quant_block_bytes(type) per block. Returns false for unsupported types or
// a misaligned element count. Not thread-safe with respect to `dst` aliasing.
bool dequantize(std::int32_t type, const void* src, std::size_t elements, float* dst);
}  // namespace instinct::kernel
