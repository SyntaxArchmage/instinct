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

// Linear-path mapping for 32-element units: eight units per warp, four lanes
// per unit. Lane `lane` of a unit owns the per-lane span at kLaneStride * lane,
// i.e. elements {4l..4l+3, 4l+kSize/2..4l+kSize/2+3}; lane_values returns
// those as low/high, already scaled.
constexpr int kLinearLanesPerUnit = 4;

// Decodes four qs bytes (eight nibbles) as scale * q + bias. Q4_0 passes
// (d, -8 * d). The aligned form is for units whose qs starts are 4-byte
// aligned (Q4_1); Q4_0's 18-byte block stride only guarantees 2-byte alignment.
__device__ __forceinline__ void decode_q4_values(std::uint32_t bytes, float scale,
                                                 float bias, float4& low,
                                                 float4& high) {
    const auto byte0 = static_cast<std::uint8_t>(bytes);
    const auto byte1 = static_cast<std::uint8_t>(bytes >> 8);
    const auto byte2 = static_cast<std::uint8_t>(bytes >> 16);
    const auto byte3 = static_cast<std::uint8_t>(bytes >> 24);
    low = make_float4(scale * static_cast<float>(byte0 & 0x0F) + bias,
                      scale * static_cast<float>(byte1 & 0x0F) + bias,
                      scale * static_cast<float>(byte2 & 0x0F) + bias,
                      scale * static_cast<float>(byte3 & 0x0F) + bias);
    high = make_float4(scale * static_cast<float>(byte0 >> 4) + bias,
                       scale * static_cast<float>(byte1 >> 4) + bias,
                       scale * static_cast<float>(byte2 >> 4) + bias,
                       scale * static_cast<float>(byte3 >> 4) + bias);
}

// Q4_0's 18-byte block stride only guarantees 2-byte alignment, so the four qs
// bytes always arrive as two 16-bit loads.
__device__ __forceinline__ std::uint32_t load_q4_span(const std::uint8_t* span) {
    const std::uint16_t first = *reinterpret_cast<const std::uint16_t*>(span);
    const std::uint16_t second = *reinterpret_cast<const std::uint16_t*>(span + 2);
    return static_cast<std::uint32_t>(first) |
           (static_cast<std::uint32_t>(second) << 16);
}

__device__ __forceinline__ void decode_q4_span(const std::uint8_t* span, float scale,
                                               float bias, float4& low, float4& high) {
    decode_q4_values(load_q4_span(span), scale, bias, low, high);
}

__device__ __forceinline__ void decode_q4_span_aligned(const std::uint8_t* span,
                                                       float scale, float bias,
                                                       float4& low, float4& high) {
    decode_q4_values(*reinterpret_cast<const std::uint32_t*>(span), scale, bias, low,
                     high);
}

struct F32Tile {
    static constexpr int kSize = 32;
    static constexpr int kBytes = kSize * static_cast<int>(sizeof(float));
    static constexpr int kLaneStride = kSize / 2 / kLinearLanesPerUnit;
    static constexpr bool kLaneContiguous = false;
    static constexpr int kLaneMaxTokens = 8;
    static_assert(kLaneStride == 4, "lane_values assumes four elements per half");

    __device__ static void lane_values(const std::uint8_t* tile, int lane,
                                       float4& low, float4& high) {
        const float* values = reinterpret_cast<const float*>(tile);
        low = *reinterpret_cast<const float4*>(values + kLaneStride * lane);
        high = *reinterpret_cast<const float4*>(values + kLaneStride * lane + kSize / 2);
    }
};

struct Q4_0Block {
    static constexpr int kSize = static_cast<int>(kQ4_0BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_0BlockBytes);
    static constexpr int kLaneStride = kSize / 2 / kLinearLanesPerUnit;
    static constexpr bool kLaneContiguous = false;
    static constexpr int kLaneMaxTokens = 8;
    static_assert(kSize == 32, "warp_value assumes one 32-element group");
    static_assert(kLaneStride == 4, "lane_values assumes four qs bytes per lane");

    __device__ static float warp_value(const std::uint8_t* block, int lane, int) {
        const int q = unpack_q4(block + 2, lane);
        return load_f16(block) * static_cast<float>(q - 8);
    }

    __device__ static void lane_values(const std::uint8_t* block, int lane,
                                       float4& low, float4& high) {
        const float d = load_f16(block);
        decode_q4_span(block + 2 + kLaneStride * lane, d, -8.0f * d, low, high);
    }

    // The same lane span as signed int8, for dp4a: nibbles are 0..15 with an
    // implicit -8, which __vsub4 subtracts per byte without the borrow that a
    // packed integer subtract would carry.
    __device__ static void lane_int8(const std::uint8_t* block, int lane, int& low,
                                     int& high) {
        const std::uint32_t qs = load_q4_span(block + 2 + kLaneStride * lane);
        low = __vsub4(static_cast<int>(qs & 0x0F0F0F0Fu), 0x08080808);
        high = __vsub4(static_cast<int>((qs >> 4) & 0x0F0F0F0Fu), 0x08080808);
    }
};

struct Q4_1Block {
    static constexpr int kSize = static_cast<int>(kQ4_1BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_1BlockBytes);
    static constexpr int kLaneStride = kSize / 2 / kLinearLanesPerUnit;
    static constexpr bool kLaneContiguous = false;
    static constexpr int kLaneMaxTokens = 8;
    static_assert(kSize == 32, "warp_value assumes one 32-element group");
    static_assert(kLaneStride == 4, "lane_values assumes four qs bytes per lane");

    __device__ static float warp_value(const std::uint8_t* block, int lane, int) {
        // Block strides are multiples of 4 bytes, so d/m load as one half2.
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        const int q = unpack_q4(block + 4, lane);
        return dm.x * static_cast<float>(q) + dm.y;
    }

    __device__ static void lane_values(const std::uint8_t* block, int lane,
                                       float4& low, float4& high) {
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        decode_q4_span_aligned(block + 4 + kLaneStride * lane, dm.x, dm.y, low, high);
    }
};

struct Q8_0Block {
    static constexpr int kSize = static_cast<int>(kQ8_0BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ8_0BlockBytes);
    static constexpr int kLaneMaxTokens = 0;  // no lane path; eh_proj is decode-only
    static constexpr bool kLaneContiguous = false;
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
    static constexpr int kLaneGroups = kSize / 32;
    static constexpr int kLaneStride = 32 / kLinearLanesPerUnit;
    static constexpr bool kLaneContiguous = true;
    // Every token tile up to the lane-path width uses the f32 lane decode, so
    // a decode group's per-row sums stay bitwise with a seq=1 call. Prefill
    // tokens still take the Q5_K dp4a tile.
    static constexpr int kLaneMaxTokens = 8;
    static_assert(kLaneStride == 8, "lane path assumes eight elements per group");
    static_assert(kSize == 8 * 32, "warp_value assumes eight 32-element groups");

    // High half (index >= 4) of the packed 6-bit scale/min pair.
    __device__ static void scale_min_packed(int low, int high, int top, int& scale,
                                            int& minimum) {
        scale = (top & 0x0F) | ((low >> 6) << 4);
        minimum = (top >> 4) | ((high >> 6) << 4);
    }

    __device__ static void scale_min(const std::uint8_t* scales, int index, int& scale,
                                     int& minimum) {
        if (index < 4) {
            scale = scales[index] & 0x3F;
            minimum = scales[4 + index] & 0x3F;
        } else {
            const int i = index - 4;
            scale_min_packed(scales[i], scales[4 + i], scales[8 + i], scale, minimum);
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

    // Lane path: four lanes per unit, lane owns elements 8*lane..8*lane+7 of
    // every group. The 12 packed scale bytes decode once per unit.
    __device__ static void lane_group_scales(const std::uint8_t* block,
                                             float (&alpha)[kLaneGroups],
                                             float (&beta)[kLaneGroups]) {
        const float d = load_f16(block);
        const float minimum_scale = load_f16(block + 2);
        const std::uint32_t low_bytes =
            *reinterpret_cast<const std::uint32_t*>(block + 4);
        const std::uint32_t high_bytes =
            *reinterpret_cast<const std::uint32_t*>(block + 8);
        const std::uint32_t top_bytes =
            *reinterpret_cast<const std::uint32_t*>(block + 12);
        int scale = 0;
        int minimum = 0;
#pragma unroll
        for (int g = 0; g < kLaneGroups / 2; ++g) {
            const int shift = 8 * g;
            const int low = static_cast<int>((low_bytes >> shift) & 0xFFu);
            const int high = static_cast<int>((high_bytes >> shift) & 0xFFu);
            const int top = static_cast<int>((top_bytes >> shift) & 0xFFu);
            scale = low & 0x3F;
            minimum = high & 0x3F;
            alpha[g] = d * static_cast<float>(scale);
            beta[g] = minimum_scale * static_cast<float>(minimum);
            scale_min_packed(low, high, top, scale, minimum);
            alpha[g + 4] = d * static_cast<float>(scale);
            beta[g + 4] = minimum_scale * static_cast<float>(minimum);
        }
    }

    // The qh bits are shared by every group of a unit, so load them once.
    __device__ static uint2 lane_qh(const std::uint8_t* block, int lane) {
        return *reinterpret_cast<const uint2*>(block + 16 + kLaneStride * lane);
    }

    __device__ static void lane_group_values(const std::uint8_t* block,
                                             const uint2& qh, int lane, int group,
                                             float alpha, float beta, float4& low,
                                             float4& high) {
        const uint2 ql = *reinterpret_cast<const uint2*>(
            block + 48 + (group >> 1) * 32 + kLaneStride * lane);
        const int nibble_shift = (group & 1) ? 4 : 0;
        float values[kLaneStride];
#pragma unroll
        for (int j = 0; j < kLaneStride; ++j) {
            const std::uint32_t ql_word = (j < 4) ? ql.x : ql.y;
            const std::uint32_t qh_word = (j < 4) ? qh.x : qh.y;
            const int shift = 8 * (j & 3);
            const int ql_byte = static_cast<int>((ql_word >> shift) & 0xFFu);
            const int qh_byte = static_cast<int>((qh_word >> shift) & 0xFFu);
            const int q = ((ql_byte >> nibble_shift) & 0x0F) |
                          (((qh_byte >> group) & 1) << 4);
            values[j] = alpha * static_cast<float>(q) - beta;
        }
        low = make_float4(values[0], values[1], values[2], values[3]);
        high = make_float4(values[4], values[5], values[6], values[7]);
    }
};

struct Q6_KBlock {
    static constexpr int kSize = static_cast<int>(kQ6_KBlockSize);
    static constexpr int kBytes = static_cast<int>(kQ6_KBlockBytes);
    static constexpr int kLaneMaxTokens = 0;  // no lane path; lm_head is at bandwidth
    static constexpr bool kLaneContiguous = false;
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
