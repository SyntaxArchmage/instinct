#pragma once

#include "kernel/quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace instinct::kernel::cuda {
// Shared host-side-free quant unit decoders. A warp lane owns element
// group*32 + lane of the unit; `warp_value` returns that element as f32.
__device__ __forceinline__ float load_f16(const std::uint8_t* pointer) {
    return __half2float(
        __ushort_as_half(static_cast<unsigned short>(pointer[0] | (pointer[1] << 8))));
}

struct F32Tile {
    static constexpr int kSize = 32;
    static constexpr int kBytes = kSize * static_cast<int>(sizeof(float));

    __device__ static float warp_value(const std::uint8_t* tile, int lane, int) {
        return reinterpret_cast<const float*>(tile)[lane];
    }
};

struct Q4_0Block {
    static constexpr int kSize = static_cast<int>(kQ4_0BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_0BlockBytes);

    __device__ static float warp_value(const std::uint8_t* block, int lane, int) {
        const float d = load_f16(block);
        const std::uint8_t byte = block[2 + (lane & 15)];
        const int q = (lane < 16) ? (byte & 0x0F) : (byte >> 4);
        return d * static_cast<float>(q - 8);
    }

    __device__ static float dot(const std::uint8_t* block, const float* x) {
        const float d = load_f16(block);
        const std::uint8_t* qs = block + 2;
        float low = 0.0f;
        float high = 0.0f;
        for (int j = 0; j < 16; ++j) {
            low += d * static_cast<float>(static_cast<int>(qs[j] & 0x0F) - 8) * x[j];
            high += d * static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * x[j + 16];
        }
        return low + high;
    }
};

struct Q4_1Block {
    static constexpr int kSize = static_cast<int>(kQ4_1BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_1BlockBytes);
    static_assert(kSize == 32, "warp_value assumes one 32-element group");

    __device__ static float warp_value(const std::uint8_t* block, int lane, int) {
        // Block strides are multiples of 4 bytes, so d/m load as one half2.
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        const std::uint8_t byte = block[4 + (lane & 15)];
        const int q = (lane < 16) ? (byte & 0x0F) : (byte >> 4);
        return dm.x * static_cast<float>(q) + dm.y;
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

// One warp per unit: lane owns element group*32 + lane of every group.
template <typename Unit>
__device__ __forceinline__ float warp_dot(const std::uint8_t* unit, const float* x,
                                          int lane) {
    float dot = 0.0f;
#pragma unroll
    for (int group = 0; group < Unit::kSize / 32; ++group) {
        dot += Unit::warp_value(unit, lane, group) * x[group * 32 + lane];
    }
    return dot;
}
}  // namespace instinct::kernel::cuda
