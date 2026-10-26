#include "kernel/dequant.h"
#include <cstring>

namespace instinct::kernel {
namespace {
struct Layout { std::size_t block; std::size_t bytes; };
Layout layout(std::int32_t type) {
    switch (type) {
        case kTypeF32: return {1, 4};
        case kTypeQ4_0: return {kQ4_0BlockSize, kQ4_0BlockBytes};
        case kTypeQ4_1: return {kQ4_1BlockSize, kQ4_1BlockBytes};
        case kTypeQ8_0: return {kQ8_0BlockSize, kQ8_0BlockBytes};
        case kTypeQ5_K: return {kQ5_KBlockSize, kQ5_KBlockBytes};
        case kTypeQ6_K: return {kQ6_KBlockSize, kQ6_KBlockBytes};
        default: return {0, 0};
    }
}

std::uint16_t le16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

// IEEE-754 binary16 -> binary32. Handles normals, subnormals, inf/nan.
float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exponent = (h >> 10) & 0x1Fu;
    const std::uint32_t mantissa = h & 0x3FFu;
    std::uint32_t bits = 0;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            float value = static_cast<float>(mantissa) * (1.0f / (1u << 24));
            std::memcpy(&bits, &value, sizeof bits);
            bits |= sign;
        }
    } else if (exponent == 0x1F) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

void dequant_q4_0(const std::uint8_t* block, float* out) {
    const float d = half_to_float(le16(block));
    const std::uint8_t* qs = block + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * (static_cast<int>(qs[j] & 0x0F) - 8);
        out[j + 16] = d * (static_cast<int>(qs[j] >> 4) - 8);
    }
}

void dequant_q4_1(const std::uint8_t* block, float* out) {
    const float d = half_to_float(le16(block));
    const float m = half_to_float(le16(block + 2));
    const std::uint8_t* qs = block + 4;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * (qs[j] & 0x0F) + m;
        out[j + 16] = d * (qs[j] >> 4) + m;
    }
}

void dequant_q8_0(const std::uint8_t* block, float* out) {
    const float d = half_to_float(le16(block));
    const auto* qs = reinterpret_cast<const std::int8_t*>(block + 2);
    for (int j = 0; j < 32; ++j) out[j] = d * qs[j];
}

// Q5_K scale/min unpacking: 12 bytes hold eight 6-bit scales and eight 6-bit
// minimums, with the top two bits packed into the third group.
void q5k_scale_min(const std::uint8_t* scales, int index, int& scale, int& min) {
    const std::uint8_t* low = scales;
    const std::uint8_t* high = scales + 4;
    const std::uint8_t* top = scales + 8;
    if (index < 4) {
        scale = low[index] & 0x3F;
        min = high[index] & 0x3F;
    } else {
        const int i = index - 4;
        scale = (top[i] & 0x0F) | ((low[i] >> 6) << 4);
        min = (top[i] >> 4) | ((high[i] >> 6) << 4);
    }
}

void dequant_q5_k(const std::uint8_t* block, float* out) {
    const float d = half_to_float(le16(block));
    const float min = half_to_float(le16(block + 2));
    const std::uint8_t* scales = block + 4;
    const std::uint8_t* qh = block + 16;   // 32 bytes, one bit per group
    const std::uint8_t* ql = block + 48;   // 128 bytes, four 32-byte chunks
    for (int group = 0; group < 8; ++group) {
        int sc = 0, mn = 0;
        q5k_scale_min(scales, group, sc, mn);
        const float dl = d * sc;
        const float ml = min * mn;
        const std::uint8_t* chunk = ql + (group / 2) * 32;
        float* dst = out + group * 32;
        for (int l = 0; l < 32; ++l) {
            const int low = (group & 1) ? (chunk[l] >> 4) : (chunk[l] & 0x0F);
            const int high = (qh[l] >> group) & 1;
            dst[l] = dl * (low | (high << 4)) - ml;
        }
    }
}

void dequant_q6_k(const std::uint8_t* block, float* out) {
    const std::uint8_t* ql = block;         // 128 bytes, two 64-byte chunks
    const std::uint8_t* qh = block + 128;   // 64 bytes, two 32-byte chunks
    const auto* scales = reinterpret_cast<const std::int8_t*>(block + 192);
    const float d = half_to_float(le16(block + 208));
    for (int group = 0; group < 8; ++group) {
        const int chunk = group / 4;
        const int rem = group % 4;          // byte half (2) x nibble (2)
        const std::uint8_t* low = ql + chunk * 64 + (rem % 2) * 32;
        const std::uint8_t* high = qh + chunk * 32;
        float* dst = out + group * 32;
        for (int l = 0; l < 32; ++l) {
            const int ql_byte = (rem / 2) ? (low[l] >> 4) : (low[l] & 0x0F);
            const int qh_bits = (high[l] >> (2 * rem)) & 3;
            const int q = (ql_byte | (qh_bits << 4)) - 32;
            dst[l] = d * scales[group * 2 + l / 16] * q;
        }
    }
}
}  // namespace

std::size_t dequant_block_size(std::int32_t type) { return layout(type).block; }
std::size_t dequant_block_bytes(std::int32_t type) { return layout(type).bytes; }

DequantBlockFn dequant_block_fn(std::int32_t type) {
    switch (type) {
        case kTypeQ4_0: return dequant_q4_0;
        case kTypeQ4_1: return dequant_q4_1;
        case kTypeQ8_0: return dequant_q8_0;
        case kTypeQ5_K: return dequant_q5_k;
        case kTypeQ6_K: return dequant_q6_k;
        default: return nullptr;
    }
}

bool dequantize(std::int32_t type, const void* src, std::size_t elements, float* dst) {
    const Layout l = layout(type);
    if (l.block == 0 || elements % l.block != 0) return false;
    if (type == kTypeF32) {
        std::memcpy(dst, src, elements * sizeof(float));
        return true;
    }
    const DequantBlockFn fn = dequant_block_fn(type);
    const auto* block = static_cast<const std::uint8_t*>(src);
    for (std::size_t i = 0; i < elements; i += l.block, block += l.bytes) {
        fn(block, dst + i);
    }
    return true;
}
}  // namespace instinct::kernel
