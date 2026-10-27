#pragma once

#include "kernel/quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace instinct::kernel::cuda {
// Shared host-side-free quant unit decoders. A warp lane owns element
// group*32 + lane of the unit; `warp_value` returns that element as f32.
__device__ __forceinline__ float load_f16(const std::uint8_t* pointer) {
    return __half2float(*reinterpret_cast<const __half*>(pointer));
}

// Unpacks the 4-bit value owned by `lane` in a 32-value q4 block; lanes 0-15
// take the low nibbles and lanes 16-31 the high nibbles.
__device__ __forceinline__ int unpack_q4(const std::uint8_t* qs, int lane) {
    const std::uint8_t byte = qs[lane & 15];
    return (lane < 16) ? (byte & 0x0F) : (byte >> 4);
}

// Quad linear mapping for 32-element units: four units per warp, eight lanes
// per unit. Lane `pair` (0..7) of a unit owns the aligned qs word at 2*pair,
// i.e. elements {2p, 2p+1, 2p+kSize/2, 2p+kSize/2+1}; quad_value returns them
// in that order, already scaled. One warp load then covers four units' qs
// words instead of one.
__device__ __forceinline__ void unpack_q4_word(const std::uint8_t* qs, int pair,
                                               int (&q)[4]) {
    const std::uint16_t bytes =
        *reinterpret_cast<const std::uint16_t*>(qs + 2 * pair);
    const auto low = static_cast<std::uint8_t>(bytes);
    const auto high = static_cast<std::uint8_t>(bytes >> 8);
    q[0] = low & 0x0F;
    q[1] = high & 0x0F;
    q[2] = low >> 4;
    q[3] = high >> 4;
}

struct F32Tile {
    static constexpr int kSize = 32;
    static constexpr int kBytes = kSize * static_cast<int>(sizeof(float));

    __device__ static float4 quad_value(const std::uint8_t* tile, int pair) {
        const float* values = reinterpret_cast<const float*>(tile);
        const float2 low = *reinterpret_cast<const float2*>(values + 2 * pair);
        const float2 high =
            *reinterpret_cast<const float2*>(values + 2 * pair + kSize / 2);
        return make_float4(low.x, low.y, high.x, high.y);
    }
};

struct Q4_0Block {
    static constexpr int kSize = static_cast<int>(kQ4_0BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_0BlockBytes);
    static_assert(kSize == 32, "warp_value assumes one 32-element group");

    __device__ static float warp_value(const std::uint8_t* block, int lane, int) {
        const int q = unpack_q4(block + 2, lane);
        return load_f16(block) * static_cast<float>(q - 8);
    }

    __device__ static float4 quad_value(const std::uint8_t* block, int pair) {
        const float d = load_f16(block);
        int q[4];
        unpack_q4_word(block + 2, pair, q);
        return make_float4(d * static_cast<float>(q[0] - 8),
                           d * static_cast<float>(q[1] - 8),
                           d * static_cast<float>(q[2] - 8),
                           d * static_cast<float>(q[3] - 8));
    }
};

struct Q4_1Block {
    static constexpr int kSize = static_cast<int>(kQ4_1BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_1BlockBytes);
    static_assert(kSize == 32, "warp_value assumes one 32-element group");

    __device__ static float warp_value(const std::uint8_t* block, int lane, int) {
        // Block strides are multiples of 4 bytes, so d/m load as one half2.
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        const int q = unpack_q4(block + 4, lane);
        return dm.x * static_cast<float>(q) + dm.y;
    }

    __device__ static float4 quad_value(const std::uint8_t* block, int pair) {
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        int q[4];
        unpack_q4_word(block + 4, pair, q);
        return make_float4(dm.x * static_cast<float>(q[0]) + dm.y,
                           dm.x * static_cast<float>(q[1]) + dm.y,
                           dm.x * static_cast<float>(q[2]) + dm.y,
                           dm.x * static_cast<float>(q[3]) + dm.y);
    }
};

struct Q8_0Block {
    static constexpr int kSize = static_cast<int>(kQ8_0BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ8_0BlockBytes);
    static_assert(kSize == 32, "warp_value assumes one 32-element group");

    __device__ static float warp_value(const std::uint8_t* block, int lane, int) {
        const float d = load_f16(block);
        const int q = reinterpret_cast<const std::int8_t*>(block + 2)[lane];
        return d * static_cast<float>(q);
    }
};

struct Q5_KBlock {
    static constexpr int kSize = static_cast<int>(kQ5_KBlockSize);
    static constexpr int kBytes = static_cast<int>(kQ5_KBlockBytes);
    static_assert(kSize == 8 * 32, "warp_value assumes eight 32-element groups");

    __device__ static void scale_min(const std::uint8_t* scales, int index, int& scale,
                                     int& minimum) {
        const std::uint8_t* low = scales;
        const std::uint8_t* high = scales + 4;
        const std::uint8_t* top = scales + 8;
        if (index < 4) {
            scale = low[index] & 0x3F;
            minimum = high[index] & 0x3F;
        } else {
            const int i = index - 4;
            scale = (top[i] & 0x0F) | ((low[i] >> 6) << 4);
            minimum = (top[i] >> 4) | ((high[i] >> 6) << 4);
        }
    }

    __device__ static float warp_value(const std::uint8_t* block, int lane, int group) {
        const float d = load_f16(block);
        const float minimum_scale = load_f16(block + 2);
        int scale = 0;
        int minimum = 0;
        scale_min(block + 4, group, scale, minimum);
        const std::uint8_t ql_byte = block[48 + (group >> 1) * 32 + lane];
        const int low = (group & 1) ? (ql_byte >> 4) : (ql_byte & 0x0F);
        const int high = (block[16 + lane] >> group) & 1;
        const int q = low | (high << 4);
        return d * static_cast<float>(scale) * static_cast<float>(q) -
               minimum_scale * static_cast<float>(minimum);
    }
};

struct Q6_KBlock {
    static constexpr int kSize = static_cast<int>(kQ6_KBlockSize);
    static constexpr int kBytes = static_cast<int>(kQ6_KBlockBytes);
    static_assert(kSize == 8 * 32, "warp_value assumes eight 32-element groups");

    __device__ static float warp_value(const std::uint8_t* block, int lane, int group) {
        const int rem = group & 3;
        const int chunk = group >> 2;
        const std::uint8_t low_byte =
            chunk ? (block[64 + (rem & 1) * 32 + lane])
                  : (block[(rem & 1) * 32 + lane]);
        const std::uint8_t qh_byte = block[128 + chunk * 32 + lane];
        const int ql_nibble = (rem >> 1) ? (low_byte >> 4) : (low_byte & 0x0F);
        const int qh_bits = (qh_byte >> (2 * rem)) & 3;
        const int q = (ql_nibble | (qh_bits << 4)) - 32;
        const auto* scales = reinterpret_cast<const std::int8_t*>(block + 192);
        const float scale = static_cast<float>(scales[group * 2 + (lane >> 4)]);
        return load_f16(block + 208) * scale * static_cast<float>(q);
    }
};
}  // namespace instinct::kernel::cuda
