#include "instinct/kernel/ops.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace instinct::kernel;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

void expect_near(float actual, double expected, const char* name, double tolerance = 1e-6) {
    if (std::fabs(static_cast<double>(actual) - expected) > tolerance) {
        throw std::runtime_error(std::string(name) + ": got " + std::to_string(actual) +
                                 ", want " + std::to_string(expected));
    }
}
}  // namespace

int main() {
    try {
        // rms_norm: x / sqrt(mean(x^2) + eps) * weight.
        const float x[] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float ones[] = {1.0f, 1.0f, 1.0f, 1.0f};
        float out[4] = {};
        rms_norm(x, ones, 4, 0.0f, out);
        const double scale = 1.0 / std::sqrt(7.5);
        for (int i = 0; i < 4; ++i) expect_near(out[i], x[i] * scale, "rms_norm");

        // linear: y[o] = W[o*in + i] * x[i].
        const float w[] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float in[] = {1.0f, 1.0f};
        float y[2] = {};
        linear(w, in, 2, 2, y);
        expect_near(y[0], 3.0, "linear[0]");
        expect_near(y[1], 7.0, "linear[1]");

        expect_near(sigmoid(0.0f), 0.5, "sigmoid");
        expect_near(sigmoid(2.0f), 0.8807970779778823, "sigmoid(2)");
        expect_near(silu(1.0f), 0.7310585786300049, "silu");
        expect_near(softplus(0.0f), 0.6931471805599453, "softplus");
        expect_near(softplus(30.0f), 30.0, "softplus large");

        const float a[] = {1.0f, 2.0f};
        const float b[] = {3.0f, 4.0f};
        float sum[2] = {};
        residual_add(a, b, 2, sum);
        expect_near(sum[0], 4.0, "residual_add[0]");
        expect_near(sum[1], 6.0, "residual_add[1]");

        float head[] = {3.0f, 4.0f};
        l2_normalize_heads(head, 1, 2, 0.0f);
        expect_near(head[0], 0.6, "l2[0]", 1e-5);
        expect_near(head[1], 0.8, "l2[1]", 1e-5);

        // Partial NeoX rope: rot/2 frequencies, pair i with i + rot/2.
        float inv_freq[2] = {};
        rope_inv_freq(4, 10000.0f, inv_freq);
        expect_near(inv_freq[0], 1.0, "inv_freq[0]");
        expect_near(inv_freq[1], 0.01, "inv_freq[1]");
        float cos_table[2] = {};
        float sin_table[2] = {};
        rope_tables(inv_freq, 4, 2, cos_table, sin_table);
        float v[] = {1.0f, 2.0f, 3.0f, 4.0f};
        apply_rope(v, 4, cos_table, sin_table);
        expect_near(v[0], 1.0 * std::cos(2.0) - 3.0 * std::sin(2.0), "rope[0]");
        expect_near(v[2], 1.0 * std::sin(2.0) + 3.0 * std::cos(2.0), "rope[2]");
        expect_near(v[1], 2.0 * std::cos(0.02) - 4.0 * std::sin(0.02), "rope[1]");
        expect_near(v[3], 2.0 * std::sin(0.02) + 4.0 * std::cos(0.02), "rope[3]");
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "kernel ops tests passed\n";
}
