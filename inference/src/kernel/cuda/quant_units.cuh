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

// Decodes four qs bytes (eight nibbles) as scale * q + bias; Q4_0 passes
// (d, -8 * d).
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

struct F32Tile {
    static constexpr int kSize = 32;
    static constexpr int kBytes = kSize * static_cast<int>(sizeof(float));
    static constexpr int kLaneStride = kSize / 2 / kLinearLanesPerUnit;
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

    // w = d * (q - 8): the signed lane pack is already the whole product, so
    // the dp4a tile needs no min term for this unit.
    static constexpr bool kDp4aMin = false;

    // The same lane span as signed int8, for dp4a: nibbles are 0..15 with an
    // implicit -8. Over four packed bytes, a nibble v in 0..15 maps to
    // (v & 7) | (((~v) & 8) * 31): when bit 3 is clear the sign byte is
    // 8*31 = 0xF8, and when set it is 0, with no carry between bytes and only
    // immediate masks/multiplier in the lowering. The input nibble bits 4..7
    // are ignored by both the sign and magnitude masks, so qs itself and
    // qs >> 4 can both feed the same helper.
    __device__ static int signed_nibbles(std::uint32_t nibbles) {
        const std::uint32_t sign = (~nibbles) & 0x08080808u;
        return static_cast<int>((nibbles & 0x07070707u) | (sign * 31u));
    }

    __device__ static void lane_int8(const std::uint8_t* block, int lane, int& low,
                                     int& high) {
        const std::uint32_t qs = load_q4_span(block + 2 + kLaneStride * lane);
        low = signed_nibbles(qs);
        high = signed_nibbles(qs >> 4);
    }

    // Two-lane unit mapping: lane `half` (0 or 1) owns qs bytes 8*half..8*half+7
    // as two 4-byte spans and the signed nibbles become the four packed int8
    // words matching the two int2 activation loads at q8 byte 16*half (groups
    // g0,g4,g1,g5 for half 0 and g2,g6,g3,g7 for half 1). The 18-byte block
    // stride only guarantees 2-byte alignment, so each span is load_q4_span's
    // 16-bit pair; the block's f16 scale rides along.
    __device__ static void lane_int8_wide(const std::uint8_t* block, int half,
                                          int& w0, int& w1, int& w2, int& w3,
                                          float& scale) {
        const std::uint8_t* qp = block + 2 + 8 * half;
        const std::uint32_t first = load_q4_span(qp);
        const std::uint32_t second = load_q4_span(qp + 4);
        w0 = signed_nibbles(first);
        w1 = signed_nibbles(first >> 4);
        w2 = signed_nibbles(second);
        w3 = signed_nibbles(second >> 4);
        scale = load_f16(block);
    }
};

struct Q4_1Block {
    static constexpr int kSize = static_cast<int>(kQ4_1BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ4_1BlockBytes);
    static constexpr int kLaneStride = kSize / 2 / kLinearLanesPerUnit;
    // Q4_1 has one numeric path for decode and prefill: the int8 dp4a tile.
    static constexpr int kLaneMaxTokens = 0;
    // w = d * q + m: the nibbles stay unsigned, and the tile adds the per-block
    // min term m * sum(a) from the same int8 activation.
    static constexpr bool kDp4aMin = true;
    static_assert(kSize == 32, "warp_value assumes one 32-element group");
    static_assert(kLaneStride == 4, "lane_int8_min assumes four qs bytes per lane");

    __device__ static float warp_value(const std::uint8_t* block, int lane, int) {
        // Block strides are multiples of 4 bytes, so d/m load as one half2.
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        const int q = unpack_q4(block + 4, lane);
        return dm.x * static_cast<float>(q) + dm.y;
    }

    // The same lane span for dp4a: nibbles 0..15 are non-negative as int8, with
    // the block's (d, m) pair riding along for the min term. The 20-byte block
    // stride keeps the span 4-byte aligned, so it is one word load.
    __device__ static void lane_int8_min(const std::uint8_t* block, int lane,
                                         int& low, int& high, float& scale,
                                         float& minimum) {
        const std::uint32_t qs =
            *reinterpret_cast<const std::uint32_t*>(block + 4 + kLaneStride * lane);
        low = static_cast<int>(qs & 0x0F0F0F0Fu);
        high = static_cast<int>((qs >> 4) & 0x0F0F0F0Fu);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        scale = dm.x;
        minimum = dm.y;
    }

    // Two-lane unit mapping: lane `half` (0 or 1) owns qs bytes 8*half..8*half+7
    // as two aligned 32-bit words and the unsigned nibbles 0..15 become the four
    // packed int8 words matching the two int2 activation loads at q8 byte
    // 16*half (groups g0,g4,g1,g5 for half 0 and g2,g6,g3,g7 for half 1). The
    // block's (d, m) pair rides along for the min term.
    __device__ static void lane_int8_min_wide(
        const std::uint8_t* block, int half, int& w0, int& w1, int& w2, int& w3,
        float& scale, float& minimum) {
        const std::uint8_t* qp = block + 4 + 8 * half;
        const std::uint32_t first = *reinterpret_cast<const std::uint32_t*>(qp);
        const std::uint32_t second =
            *reinterpret_cast<const std::uint32_t*>(qp + 4);
        w0 = static_cast<int>(first & 0x0F0F0F0Fu);
        w1 = static_cast<int>((first >> 4) & 0x0F0F0F0Fu);
        w2 = static_cast<int>(second & 0x0F0F0F0Fu);
        w3 = static_cast<int>((second >> 4) & 0x0F0F0F0Fu);
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        scale = dm.x;
        minimum = dm.y;
    }
};

// dp4a unit lane width: the Q4_0 and Q4_1 tiles map each 32-value unit onto two
// lanes of 16 values (16 units per warp); Q5_K and every other unit keep the
// original four-lane, eight-unit mapping.
template <typename Unit>
__host__ __device__ constexpr int unit_lanes_per_unit() {
    return kLinearLanesPerUnit;
}
template <>
__host__ __device__ constexpr int unit_lanes_per_unit<Q4_0Block>() {
    return 2;
}
template <>
__host__ __device__ constexpr int unit_lanes_per_unit<Q4_1Block>() {
    return 2;
}
template <typename Unit>
__host__ __device__ constexpr int unit_units_per_warp() {
    return 32 / unit_lanes_per_unit<Unit>();
}

struct Q8_0Block {
    static constexpr int kSize = static_cast<int>(kQ8_0BlockSize);
    static constexpr int kBytes = static_cast<int>(kQ8_0BlockBytes);
    static constexpr int kLaneMaxTokens = 0;  // no lane path; eh_proj is decode-only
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
    // The dp4a kernel reads bytes 0..15 as one aligned 16-byte header, so the
    // block stride (and therefore every row stride) must stay 16-byte aligned.
    static_assert(kBytes % 16 == 0, "Q5_K block header must stay 16-byte aligned");
    static constexpr int kSubBlocks = kSize / 32;
    // Q5_K has one numeric path for decode and prefill: the int8 dp4a tile.
    static constexpr int kLaneMaxTokens = 0;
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

    // Two-lane unit mapping: lane `half` (0 or 1) owns qs bytes 8*half..8*half+7
    // as two aligned 32-bit words per region and the 5-bit values become four
    // packed int8 words (p0..p3) in the order the two-lane activation loads use.
    // Each region's adjacent words sit at an 8-byte-aligned address (176-byte
    // block stride and offsets 16/32/48 + 8*half + 16*k), so one 64-bit load
    // covers a pair and splits into the same two words; the values, masks and
    // shifts are the four 32-bit loads' (bitwise).
    __device__ static void lane_int8_words(const std::uint8_t* block, int qoff,
                                           int group, int nibble_shift,
                                           int (&out)[4]) {
        const std::uint8_t* ql = block + 48 + (group >> 1) * 32;
        const std::uint64_t ql_low =
            *reinterpret_cast<const std::uint64_t*>(ql + qoff);
        const std::uint64_t ql_hi =
            *reinterpret_cast<const std::uint64_t*>(ql + 16 + qoff);
        const std::uint64_t qh_low =
            *reinterpret_cast<const std::uint64_t*>(block + 16 + qoff);
        const std::uint64_t qh_hi =
            *reinterpret_cast<const std::uint64_t*>(block + 32 + qoff);
        const auto low_word = [](std::uint64_t pair) {
            return static_cast<std::uint32_t>(pair);
        };
        const auto high_word = [](std::uint64_t pair) {
            return static_cast<std::uint32_t>(pair >> 32);
        };
        const auto pack = [&](std::uint32_t ql_word, std::uint32_t qh_word) {
            return static_cast<int>((ql_word >> nibble_shift) & 0x0F0F0F0Fu) |
                   static_cast<int>(((qh_word >> group) & 0x01010101u) << 4);
        };
        out[0] = pack(low_word(ql_low), low_word(qh_low));
        out[1] = pack(low_word(ql_hi), low_word(qh_hi));
        out[2] = pack(high_word(ql_low), high_word(qh_low));
        out[3] = pack(high_word(ql_hi), high_word(qh_hi));
    }

};

struct Q6_KBlock {
    static constexpr int kSize = static_cast<int>(kQ6_KBlockSize);
    static constexpr int kBytes = static_cast<int>(kQ6_KBlockBytes);
    static constexpr int kLaneMaxTokens = 0;  // no lane path; lm_head is at bandwidth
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

    // Packed decode lane mapping used by linear for every Rows == 1 Tokens
    // width: a lane owns four consecutive positions 4 * (lane & 7) .. +3 of
    // group lane >> 3 in phase 0 and of group (lane >> 3) + 4 in phase 1, so
    // eight lanes cover one 32-value group and two phases cover all eight
    // groups. The phase-0 byte offsets and bit shifts depend only on the lane,
    // so they are computed once before the unit loop and advanced per phase by
    // 64 ql bytes, 32 qh bytes, 8 scale bytes and 128 activation floats.
    struct DecodeLane {
        int ql_offset;
        int qh_offset;
        int scale_index;
        int ql_shift;
        int qh_shift;
    };

    __device__ static DecodeLane decode_lane(int lane) {
        const int p0 = (lane & 7) * 4;
        const int group = lane >> 3;
        return {static_cast<int>(group & 1) * 32 + p0, 128 + p0,
                group * 2 + (p0 >> 4), (group >> 1) * 4, group * 2};
    }

    // Decodes one phase's four positions for `lane`: ql and qh arrive as two
    // 16-bit words each (four consecutive bytes), the scale as one int8, and
    // d * scale is formed once before the four d * scale * q products. `d` is
    // the unit's f16 scale passed in so it loads once per unit.
    __device__ static float4 decode_phase(const std::uint8_t* unit,
                                          const DecodeLane& lane, int phase,
                                          float d) {
        const std::uint8_t* ql = unit + lane.ql_offset + phase * 64;
        const std::uint8_t* qh = unit + lane.qh_offset + phase * 32;
        const std::uint32_t ql_bytes =
            static_cast<std::uint32_t>(
                *reinterpret_cast<const std::uint16_t*>(ql)) |
            (static_cast<std::uint32_t>(
                 *reinterpret_cast<const std::uint16_t*>(ql + 2))
             << 16);
        const std::uint32_t qh_bytes =
            static_cast<std::uint32_t>(
                *reinterpret_cast<const std::uint16_t*>(qh)) |
            (static_cast<std::uint32_t>(
                 *reinterpret_cast<const std::uint16_t*>(qh + 2))
             << 16);
        const std::uint32_t packed =
            ((ql_bytes >> lane.ql_shift) & 0x0F0F0F0Fu) |
            (((qh_bytes >> lane.qh_shift) & 0x03030303u) << 4);
        const auto* scales = reinterpret_cast<const std::int8_t*>(unit + 192);
        const float ds =
            d * static_cast<float>(scales[lane.scale_index + phase * 8]);
        return make_float4(
            ds * static_cast<float>(static_cast<int>(packed & 0xFFu) - 32),
            ds * static_cast<float>(
                     static_cast<int>((packed >> 8) & 0xFFu) - 32),
            ds * static_cast<float>(
                     static_cast<int>((packed >> 16) & 0xFFu) - 32),
            ds * static_cast<float>(static_cast<int>(packed >> 24) - 32));
    }
};
}  // namespace instinct::kernel::cuda
