#pragma once

#include <cstddef>
#include <cstdint>

namespace instinct::kernel {
inline constexpr std::int32_t kTypeF32 = 0;
inline constexpr std::int32_t kTypeQ4_0 = 2;
inline constexpr std::size_t kQ4_0BlockSize = 32;
inline constexpr std::size_t kQ4_0BlockBytes = 18;
inline constexpr std::int32_t kTypeQ4_1 = 3;
inline constexpr std::size_t kQ4_1BlockSize = 32;
inline constexpr std::size_t kQ4_1BlockBytes = 20;
inline constexpr std::int32_t kTypeQ8_0 = 8;
inline constexpr std::size_t kQ8_0BlockSize = 32;
inline constexpr std::size_t kQ8_0BlockBytes = 34;
inline constexpr std::int32_t kTypeQ5_K = 13;
inline constexpr std::size_t kQ5_KBlockSize = 256;
inline constexpr std::size_t kQ5_KBlockBytes = 176;
inline constexpr std::int32_t kTypeQ6_K = 14;
inline constexpr std::size_t kQ6_KBlockSize = 256;
inline constexpr std::size_t kQ6_KBlockBytes = 210;
// Largest element count among the supported quantized block layouts.
inline constexpr std::size_t kMaxDequantBlock = 256;

// Supported GGML tensor types: F32, Q8_0, Q4_0, Q4_1, Q5_K, Q6_K.
// Elements per quantization block; 1 for F32. Returns 0 when unsupported.
std::size_t dequant_block_size(std::int32_t type);
// Bytes per quantization block; sizeof(float) for F32. Returns 0 when unsupported.
std::size_t dequant_block_bytes(std::int32_t type);

// Per-block dequantizer: expands one block of dequant_block_size(type) values
// from `src` into `dst`. Returns nullptr for kTypeF32 and unsupported types.
using DequantBlockFn = void (*)(const std::uint8_t* src, float* dst);
DequantBlockFn dequant_block_fn(std::int32_t type);

// Dequantize `elements` values from a packed block stream into f32.
// `elements` must be a multiple of dequant_block_size(type); `src` must hold
// dequant_block_bytes(type) per block. Returns false for unsupported types or
// a misaligned element count. Not thread-safe with respect to `dst` aliasing.
bool dequantize(std::int32_t type, const void* src, std::size_t elements, float* dst);
}  // namespace instinct::kernel
