#pragma once

#include <cstddef>
#include <cstdint>

namespace instinct::kernel {
// GGML tensor types used by the supported checkpoints.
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

// Elements and bytes per quantization block; F32 uses one element.
struct QuantBlock {
    std::size_t size = 0;
    std::size_t bytes = 0;
};

constexpr QuantBlock quant_block(std::int32_t type) {
    switch (type) {
        case kTypeF32: return {1, sizeof(float)};
        case kTypeQ4_0: return {kQ4_0BlockSize, kQ4_0BlockBytes};
        case kTypeQ4_1: return {kQ4_1BlockSize, kQ4_1BlockBytes};
        case kTypeQ8_0: return {kQ8_0BlockSize, kQ8_0BlockBytes};
        case kTypeQ5_K: return {kQ5_KBlockSize, kQ5_KBlockBytes};
        case kTypeQ6_K: return {kQ6_KBlockSize, kQ6_KBlockBytes};
        default: return {};
    }
}

// Elements per quantization block; 1 for F32. Returns 0 when unsupported.
constexpr std::size_t quant_block_size(std::int32_t type) {
    return quant_block(type).size;
}

// Bytes per quantization block; sizeof(float) for F32. Returns 0 when
// unsupported.
constexpr std::size_t quant_block_bytes(std::int32_t type) {
    return quant_block(type).bytes;
}

// Bytes per row of a row-major matrix with `columns` contiguous elements.
// Returns 0 when the type is unsupported or columns is not a whole number of
// blocks.
constexpr std::size_t quant_row_bytes(std::int32_t type, std::size_t columns) {
    const QuantBlock block = quant_block(type);
    if (block.size == 0 || block.bytes == 0 || columns % block.size != 0) return 0;
    return columns / block.size * block.bytes;
}

// Largest element count among the supported quantized block layouts.
inline constexpr std::size_t kMaxQuantBlock =
    kQ5_KBlockSize > kQ6_KBlockSize ? kQ5_KBlockSize : kQ6_KBlockSize;
static_assert(kMaxQuantBlock >= kQ4_0BlockSize && kMaxQuantBlock >= kQ4_1BlockSize &&
              kMaxQuantBlock >= kQ8_0BlockSize);
}  // namespace instinct::kernel
