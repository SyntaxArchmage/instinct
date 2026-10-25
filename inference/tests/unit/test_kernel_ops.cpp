#include "kernel/ops.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef INSTINCT_HAVE_BENCHMARK
#include "benchmark/compare.h"
#include "benchmark/reference.h"
#include "pattern.h"
#endif

using namespace instinct::kernel;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

void expect_near(float actual, double expected, const char* name, double tolerance = 1e-6) {
    if (std::fabs(static_cast<double>(actual) - expected) > tolerance) {
        throw std::runtime_error(std::string(name) + ": got " + std::to_string(actual) +
                                 ", want " + std::to_string(expected));
    }
}

#ifdef INSTINCT_HAVE_BENCHMARK
void expect_close(const std::vector<float>& actual, const std::vector<float>& expected,
                  const char* name, double atol, double rtol) {
    CHECK(actual.size() == expected.size());
    const benchmark::Diff diff =
        benchmark::compare_floats(actual.data(), expected.data(), actual.size(), atol, rtol);
    if (diff.mismatches != 0) {
        throw std::runtime_error(std::string(name) + ": " + std::to_string(diff.mismatches) +
                                 " mismatches, max_abs=" + std::to_string(diff.max_abs) +
                                 " max_rel=" + std::to_string(diff.max_rel) + ", first_bad=" +
                                 std::to_string(diff.first_bad));
    }
}

using benchmark::testing::make_pattern;

// Operator-level parity against the ggml reference. Tolerances are explicit per
// operator: f32 sums and transcendentals differ in the last bits.
void check_against_reference() {
    {
        const std::vector<float> x = {1.0f, -2.0f, 3.5f, 0.25f, -0.75f, 4.0f, -1.0f, 2.0f};
        const std::vector<float> weight = {0.5f, 1.5f, -0.25f, 2.0f, 0.75f, -1.0f, 1.25f, 0.3f};
        std::vector<float> actual(x.size());
        std::vector<float> expected(x.size());
        rms_norm(x.data(), weight.data(), static_cast<int>(x.size()), 1e-5f, actual.data());
        CHECK(benchmark::rms_norm(x.data(), weight.data(), static_cast<int>(x.size()), 1e-5f,
                                  expected.data()));
        expect_close(actual, expected, "reference rms_norm", 1e-6, 1e-5);
    }

    {
        constexpr int heads = 2;
        constexpr int dim = 4;
        const std::vector<float> x = {3.0f, 4.0f, 0.0f, 5.0f, -1.0f, 2.0f, -2.0f, 1.0f};
        std::vector<float> actual = x;
        std::vector<float> expected(x.size());
        l2_normalize_heads(actual.data(), heads, dim, 1e-5f);
        CHECK(benchmark::l2_normalize_heads(x.data(), heads, dim, 1e-5f, expected.data()));
        expect_close(actual, expected, "reference l2_normalize_heads", 1e-6, 1e-5);
    }

    {
        constexpr int out_dim = 3;
        constexpr int in_dim = 5;
        const std::vector<float> w = {1.0f,  -0.5f, 2.0f,  0.25f, -1.5f, 0.5f, 1.5f,
                                      -2.0f, 0.75f, 0.125f, -1.0f, 2.5f, 0.5f, -0.25f,
                                      1.25f};
        const std::vector<float> x = {0.5f, -1.0f, 1.5f, 2.0f, -0.25f};
        std::vector<float> actual(out_dim);
        std::vector<float> expected(out_dim);
        linear(w.data(), x.data(), out_dim, in_dim, actual.data());
        CHECK(benchmark::linear(w.data(), 0, x.data(), out_dim, in_dim, expected.data()));
        expect_close(actual, expected, "reference linear", 1e-5, 1e-5);
    }

    {
        const std::vector<float> x = {-8.0f, -2.5f, -0.5f, 0.0f, 0.75f, 2.0f, 7.5f, 25.0f};
        std::vector<float> actual(x.size());
        std::vector<float> expected(x.size());
        for (int i = 0; i < static_cast<int>(x.size()); ++i) actual[i] = sigmoid(x[i]);
        CHECK(benchmark::sigmoid(x.data(), static_cast<int>(x.size()), expected.data()));
        expect_close(actual, expected, "reference sigmoid", 1e-6, 1e-6);

        for (int i = 0; i < static_cast<int>(x.size()); ++i) actual[i] = silu(x[i]);
        CHECK(benchmark::silu(x.data(), static_cast<int>(x.size()), expected.data()));
        expect_close(actual, expected, "reference silu", 1e-6, 1e-6);

        for (int i = 0; i < static_cast<int>(x.size()); ++i) actual[i] = softplus(x[i]);
        CHECK(benchmark::softplus(x.data(), static_cast<int>(x.size()), expected.data()));
        expect_close(actual, expected, "reference softplus", 1e-6, 1e-6);
    }

    {
        // Element-wise add is IEEE single-precision addition on both sides.
        const std::vector<float> a = {1.0f, -2.5f, 0.0f, 3.25f, -0.125f};
        const std::vector<float> b = {0.5f, 2.5f, -0.0f, -3.0f, 0.125f};
        std::vector<float> actual(a.size());
        std::vector<float> expected(a.size());
        residual_add(a.data(), b.data(), static_cast<int>(a.size()), actual.data());
        CHECK(benchmark::residual_add(a.data(), b.data(), static_cast<int>(a.size()),
                                      expected.data()));
        CHECK(benchmark::compare_exact(actual.data(), expected.data(),
                                       actual.size() * sizeof(float)).exact);
    }

    {
        constexpr int rot = 8;
        constexpr int position = 7;
        constexpr float freq_base = 10000.0f;
        std::vector<float> v = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, -0.25f, 2.5f, -3.5f};
        std::vector<float> actual = v;
        std::vector<float> expected(v.size());
        std::vector<float> inv_freq(rot / 2);
        std::vector<float> cos_table(rot / 2);
        std::vector<float> sin_table(rot / 2);
        rope_inv_freq(rot, freq_base, inv_freq.data());
        rope_tables(inv_freq.data(), rot, position, cos_table.data(), sin_table.data());
        apply_rope(actual.data(), rot, cos_table.data(), sin_table.data());
        CHECK(benchmark::rope(v.data(), rot, freq_base, position, expected.data()));
        expect_close(actual, expected, "reference rope", 1e-5, 1e-5);
    }

    {
        constexpr int vocab = 3;
        constexpr int hidden = 32;     // one Q4_0 block per row
        constexpr int row_bytes = 18;  // GGML_TYPE_Q4_0::type_size
        std::vector<std::uint8_t> table(static_cast<std::size_t>(vocab) * row_bytes);
        for (int token = 0; token < vocab; ++token) {
            std::uint8_t* row = table.data() + static_cast<std::size_t>(token) * row_bytes;
            row[0] = 0x00;
            row[1] = 0x38;  // f16 scale 0.5
            for (int i = 2; i < row_bytes; ++i) {
                row[i] = static_cast<std::uint8_t>((i * 37 + token * 11) & 0xFF);
            }
        }
        for (int token = 0; token < vocab; ++token) {
            std::vector<float> actual(hidden);
            std::vector<float> expected(hidden);
            CHECK(embedding_lookup(table.data(), 2, token, hidden, actual.data()));
            CHECK(benchmark::embedding_lookup(table.data(), 2, token, hidden,
                                              expected.data()));
            CHECK(benchmark::compare_exact(actual.data(), expected.data(),
                                           hidden * sizeof(float)).exact);
        }

        const std::vector<float> f32_table = {1.0f, -2.0f, 0.5f, 3.0f, -0.25f, 1.5f};
        std::vector<float> actual(3);
        std::vector<float> expected(3);
        CHECK(embedding_lookup(f32_table.data(), 0, 1, 3, actual.data()));
        CHECK(benchmark::embedding_lookup(f32_table.data(), 0, 1, 3, expected.data()));
        CHECK(actual == expected);

        CHECK(!embedding_lookup(f32_table.data(), 1, 0, 3, actual.data()));   // F16
        CHECK(!embedding_lookup(f32_table.data(), 2, 0, 30, actual.data()));  // misaligned
    }

    {
        constexpr int q_len = 3;
        constexpr int heads = 4;
        constexpr int kv_heads = 2;
        constexpr int head_dim = 4;
        const auto q = make_pattern(q_len * heads * head_dim, 7, 3, 17, 4.0f);
        const auto k = make_pattern(q_len * kv_heads * head_dim, 5, 1, 13, 4.0f);
        const auto v = make_pattern(q_len * kv_heads * head_dim, 11, 7, 19, 4.0f);
        std::vector<float> actual(q.size());
        std::vector<float> expected(q.size());
        std::vector<float> scratch(static_cast<std::size_t>(q_len));
        attention(q.data(), k.data(), v.data(), q_len, q_len, heads, kv_heads, head_dim,
                  scratch.data(), actual.data());
        CHECK(benchmark::attention(q.data(), k.data(), v.data(), q_len, heads, kv_heads,
                                   head_dim, expected.data()));
        expect_close(actual, expected, "reference attention", 1e-5, 1e-5);

        // Decode: one query at the end must equal the last row of the full run.
        std::vector<float> decode(static_cast<std::size_t>(heads) * head_dim);
        attention(q.data() + static_cast<std::size_t>(q_len - 1) * heads * head_dim,
                  k.data(), v.data(), 1, q_len, heads, kv_heads, head_dim, scratch.data(),
                  decode.data());
        const std::size_t last_row =
            static_cast<std::size_t>(q_len - 1) * heads * head_dim;
        for (std::size_t i = 0; i < decode.size(); ++i) {
            CHECK(decode[i] == actual[last_row + i]);
        }
    }

    {
        constexpr int channels = 3;
        constexpr int kernel_size = 3;
        constexpr int seq = 4;
        const auto input = make_pattern(seq * channels, 7, 5, 17, 4.0f);
        const auto kernel = make_pattern(channels * kernel_size, 3, 2, 11, 4.0f);
        std::vector<float> window(static_cast<std::size_t>(kernel_size) * channels, 0.0f);
        std::vector<float> actual(static_cast<std::size_t>(seq) * channels);
        for (int t = 0; t < seq; ++t) {
            const int row = t % kernel_size;
            for (int c = 0; c < channels; ++c) {
                window[static_cast<std::size_t>(row) * channels + c] =
                    input[static_cast<std::size_t>(t) * channels + c];
            }
            conv1d(window.data(), kernel.data(), channels, kernel_size, row,
                   actual.data() + static_cast<std::size_t>(t) * channels);
        }
        std::vector<float> expected(actual.size());
        CHECK(benchmark::conv1d(input.data(), kernel.data(), channels, kernel_size, seq,
                                expected.data()));
        expect_close(actual, expected, "reference conv1d", 1e-6, 1e-6);
    }

    {
        constexpr int seq = 3;
        constexpr int k_heads = 2;
        constexpr int v_heads = 4;
        constexpr int state_dim = 3;
        const std::size_t q_size =
            static_cast<std::size_t>(seq) * k_heads * state_dim;
        const std::size_t v_size =
            static_cast<std::size_t>(seq) * v_heads * state_dim;
        const std::size_t state_size =
            static_cast<std::size_t>(v_heads) * state_dim * state_dim;

        const auto q = make_pattern(q_size, 7, 3, 17, 8.0f);
        const auto k = make_pattern(q_size, 5, 9, 13, 8.0f);
        const auto v = make_pattern(v_size, 11, 7, 19, 8.0f);
        const auto gate = make_pattern(static_cast<std::size_t>(seq) * v_heads, 3, 1, 7, 8.0f);
        const auto beta = make_pattern(static_cast<std::size_t>(seq) * v_heads, 5, 2, 11, 8.0f);
        const auto initial_state = make_pattern(state_size, 3, 5, 17, 8.0f);

        std::vector<float> actual_out(v_size);
        std::vector<float> actual_state = initial_state;
        std::vector<float> scratch(static_cast<std::size_t>(state_dim));
        for (int t = 0; t < seq; ++t) {
            for (int h = 0; h < v_heads; ++h) {
                const int kh = h % k_heads;
                const std::size_t q_offset =
                    (static_cast<std::size_t>(t) * k_heads + kh) * state_dim;
                const std::size_t v_offset =
                    (static_cast<std::size_t>(t) * v_heads + h) * state_dim;
                gdn_step(actual_state.data() + static_cast<std::size_t>(h) * state_dim *
                                                   state_dim,
                         q.data() + q_offset, k.data() + q_offset, v.data() + v_offset,
                         gate[static_cast<std::size_t>(t) * v_heads + h],
                         beta[static_cast<std::size_t>(t) * v_heads + h], state_dim,
                         state_dim, scratch.data(), actual_out.data() + v_offset);
            }
        }

        std::vector<float> expected_out(v_size);
        std::vector<float> expected_state = initial_state;
        CHECK(benchmark::gdn(q.data(), k.data(), v.data(), gate.data(), beta.data(), seq,
                             k_heads, v_heads, state_dim, expected_out.data(),
                             expected_state.data()));
        expect_close(actual_out, expected_out, "reference gdn output", 1e-5, 1e-5);
        expect_close(actual_state, expected_state, "reference gdn state", 1e-5, 1e-5);
    }
}
#endif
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

#ifdef INSTINCT_HAVE_BENCHMARK
        check_against_reference();
#endif
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "kernel ops tests passed\n";
}
