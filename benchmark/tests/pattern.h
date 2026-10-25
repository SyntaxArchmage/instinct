#pragma once

#include <cstddef>
#include <vector>

namespace benchmark::testing {
// Deterministic values in multiples of 1/divisor, exactly representable in
// float so both the f32 kernel and the reference see identical inputs.
inline float pattern_value(int index, int mul, int add, int modulus, float divisor) {
    return static_cast<float>((index * mul + add) % modulus - modulus / 2) / divisor;
}

inline std::vector<float> make_pattern(std::size_t count, int mul, int add, int modulus,
                                       float divisor) {
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = pattern_value(static_cast<int>(i), mul, add, modulus, divisor);
    }
    return values;
}
}  // namespace benchmark::testing
