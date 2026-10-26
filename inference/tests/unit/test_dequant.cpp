#include "kernel/dequant.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#ifdef INSTINCT_HAVE_BENCHMARK
#include "benchmark/compare.h"
#include "benchmark/reference.h"
#endif
using namespace instinct::kernel;
namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

std::vector<std::uint8_t> pattern(std::size_t size, int mul, int add) {
    std::vector<std::uint8_t> out(size);
    for (std::size_t i = 0; i < size; ++i) out[i] = static_cast<std::uint8_t>((i * mul + add) & 0xFF);
    return out;
}
void set_half(std::vector<std::uint8_t>& block, std::size_t offset, std::uint16_t bits) {
    block[offset] = static_cast<std::uint8_t>(bits & 0xFF);
    block[offset + 1] = static_cast<std::uint8_t>(bits >> 8);
}
void expect_near(float actual, float expected, const char* name) {
    if (std::fabs(actual - expected) > 1e-3f * std::max(1.0f, std::fabs(expected))) {
        throw std::runtime_error(std::string(name) + ": got " + std::to_string(actual) +
                                 ", want " + std::to_string(expected));
    }
}
void check(const char* name, std::int32_t type, const std::vector<std::uint8_t>& block,
           const std::vector<std::pair<std::size_t, float>>& expected) {
    const std::size_t elements = dequant_block_size(type);
    std::vector<float> out(elements);
    CHECK(dequantize(type, block.data(), elements, out.data()));
    for (const auto& [index, value] : expected) expect_near(out[index], value, name);
#ifdef INSTINCT_HAVE_BENCHMARK
    std::vector<float> reference(elements);
    CHECK(benchmark::dequantize(type, block.data(), elements, reference.data()));
    const benchmark::Diff diff =
        benchmark::compare_exact(out.data(), reference.data(), elements * sizeof(float));
    CHECK(diff.exact);
#endif
}

#ifdef INSTINCT_HAVE_BENCHMARK
// Several blocks with controlled f16 scales, so the whole-stream comparison is
// deterministic while still crossing block boundaries.
std::vector<std::uint8_t> pattern_blocks(std::int32_t type, std::size_t blocks, int mul, int add) {
    const std::size_t bytes = dequant_block_bytes(type);
    std::vector<std::uint8_t> data = pattern(bytes * blocks, mul, add);
    for (std::size_t b = 0; b < blocks; ++b) {
        const std::size_t offset = b * bytes + (type == kTypeQ6_K ? 208 : 0);
        set_half(data, offset, 0x3800);  // d = 0.5
        if (type == kTypeQ4_1 || type == kTypeQ5_K) {
            set_half(data, offset + 2, 0x3400);  // m = 0.25
        }
    }
    return data;
}
#endif
}  // namespace

int main() {
    try {
        CHECK(dequant_block_size(0) == 1 && dequant_block_bytes(0) == 4);
        CHECK(dequant_block_size(2) == 32 && dequant_block_bytes(2) == 18);
        CHECK(dequant_block_size(3) == 32 && dequant_block_bytes(3) == 20);
        CHECK(dequant_block_size(8) == 32 && dequant_block_bytes(8) == 34);
        CHECK(dequant_block_size(13) == 256 && dequant_block_bytes(13) == 176);
        CHECK(dequant_block_size(14) == 256 && dequant_block_bytes(14) == 210);
        CHECK(dequant_block_size(1) == 0 && dequant_block_bytes(1) == 0);

        auto q4_0 = pattern(18, 7, 0); set_half(q4_0, 0, 0x3800);  // d = 0.5
        check("q4_0", 2, q4_0, {{0, 3.0f}, {1, -1.5f}, {2, 2.0f}, {3, -2.5f}, {30, -0.5f}, {31, -0.5f}});

        auto q4_1 = pattern(20, 9, 0); set_half(q4_1, 0, 0x3800); set_half(q4_1, 2, 0xB400);
        check("q4_1", 3, q4_1, {{0, 1.75f}, {1, 6.25f}, {2, 2.75f}, {3, 7.25f}, {30, 4.75f}, {31, 4.75f}});

        auto q8_0 = pattern(34, 5, 0); set_half(q8_0, 0, 0x3400);  // d = 0.25
        check("q8_0", 8, q8_0, {{0, 2.5f}, {1, 3.75f}, {2, 5.0f}, {3, 6.25f}, {30, -24.0f}, {31, -22.75f}});

        auto q5_k = pattern(176, 37, 11); set_half(q5_k, 0, 0x3800); set_half(q5_k, 2, 0x3400);
        check("q5_K", 13, q5_k, {{0, 405.75f}, {1, -12.75f}, {2, 312.75f}, {3, 142.25f},
                                 {126, 96.5f}, {127, -1.5f}, {128, 523.5f}, {129, -3.0f},
                                 {254, 48.25f}, {255, 54.25f}});

        auto q6_k = pattern(210, 53, 7); set_half(q6_k, 208, 0x3800);
        check("q6_K", 14, q6_k, {{0, -655.5f}, {1, 570.0f}, {2, 427.5f}, {3, -171.0f},
                                 {126, 377.0f}, {127, 493.0f}, {128, 1276.5f}, {129, -1110.0f},
                                 {254, 225.0f}, {255, -75.0f}});

        // F32 is a straight copy.
        const float source[4] = {1.5f, -2.0f, 0.0f, 3.25f};
        float copied[4] = {};
        CHECK(dequantize(0, source, 4, copied));
        CHECK(std::equal(std::begin(source), std::end(source), copied));
#ifdef INSTINCT_HAVE_BENCHMARK
        {
            float reference[4] = {};
            CHECK(benchmark::dequantize(0, source, 4, reference));
            CHECK(benchmark::compare_exact(copied, reference, sizeof(copied)).exact);
        }
#endif

        // Unsupported type and misaligned element count are rejected.
        CHECK(!dequantize(1, source, 4, copied));
        CHECK(!dequantize(8, source, 31, copied));

#ifdef INSTINCT_HAVE_BENCHMARK
        // Whole-stream bitwise parity with ggml, across several blocks per type.
        for (const std::int32_t type : {2, 3, 8, 13, 14}) {
            const std::size_t blocks = 3;
            const std::size_t elements = dequant_block_size(type) * blocks;
            const std::vector<std::uint8_t> data = pattern_blocks(type, blocks, 37, 11);
            std::vector<float> actual(elements);
            std::vector<float> reference(elements);
            CHECK(dequantize(type, data.data(), elements, actual.data()));
            CHECK(benchmark::dequantize(type, data.data(), elements, reference.data()));
            const benchmark::Diff diff =
                benchmark::compare_exact(actual.data(), reference.data(), elements * sizeof(float));
            if (!diff.exact) {
                throw std::runtime_error("dequant type " + std::to_string(type) +
                                         ": first differing byte " +
                                         std::to_string(diff.first_bad));
            }
        }
#endif
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "dequant tests passed\n";
}
