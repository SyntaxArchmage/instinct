// Self-tests for the ggml-backed reference. These validate the reference itself
// against scalar implementations and comparison semantics; operator parity with
// the inference kernel lives in inference/tests/unit.

#include "benchmark/compare.h"
#include "benchmark/reference.h"

#include "pattern.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)
using benchmark::testing::pattern_value;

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

void check_infinity_semantics() {
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> same_a = {1.0f, inf};
    const std::vector<float> same_b = {1.0f, inf};
    CHECK(benchmark::compare_floats(same_a.data(), same_b.data(), same_a.size(), 0.0, 1e-5)
              .mismatches == 0);

    const std::vector<float> positive = {inf};
    const std::vector<float> negative = {-inf};
    const std::vector<float> finite = {1.0f};
    CHECK(benchmark::compare_floats(positive.data(), negative.data(), 1, 0.0, 1e-5).mismatches == 1);
    CHECK(benchmark::compare_floats(finite.data(), positive.data(), 1, 0.0, 1e-5).mismatches == 1);
    CHECK(benchmark::compare_floats(positive.data(), finite.data(), 1, 0.0, 1e-5).mismatches == 1);
}

// Row `token` of a quantized table must be exactly the dequantized row.
void check_embedding_lookup() {
    constexpr int hidden = 32;     // one Q4_0 block per row
    constexpr int row_bytes = 18;  // GGML_TYPE_Q4_0::type_size
    constexpr int rows = 3;

    std::vector<std::uint8_t> table(row_bytes * rows, 0);
    for (int token = 0; token < rows; ++token) {
        std::uint8_t* row = table.data() + static_cast<std::size_t>(token) * row_bytes;
        row[0] = 0x00;
        row[1] = 0x38;  // f16 scale 0.5
        for (int i = 2; i < row_bytes; ++i) {
            row[i] = static_cast<std::uint8_t>((i * 37 + token * 11) & 0xFF);
        }
    }

    for (int token = 0; token < rows; ++token) {
        std::vector<float> actual(hidden);
        std::vector<float> expected(hidden);
        CHECK(benchmark::embedding_lookup(table.data(), 2, token, hidden, actual.data()));
        CHECK(benchmark::dequantize(2, table.data() + static_cast<std::size_t>(token) * row_bytes,
                                    hidden, expected.data()));
        CHECK(benchmark::compare_exact(actual.data(), expected.data(), hidden * sizeof(float))
                  .exact);
    }

    // F32 rows are copied verbatim.
    std::vector<float> f32_table = {1.0f, -2.0f, 0.5f, 3.0f, -0.25f, 1.5f};
    std::vector<float> actual(3);
    CHECK(benchmark::embedding_lookup(f32_table.data(), 0, 1, 3, actual.data()));
    CHECK(benchmark::compare_exact(actual.data(), f32_table.data() + 3, 3 * sizeof(float)).exact);
}

// Causal GQA attention: repeated KV heads, per-head scaling and the mask.
void check_attention() {
    constexpr int seq = 3;
    constexpr int heads = 4;
    constexpr int kv_heads = 2;
    constexpr int head_dim = 4;
    constexpr int group = heads / kv_heads;

    std::vector<float> q(static_cast<std::size_t>(seq) * heads * head_dim);
    std::vector<float> k(static_cast<std::size_t>(seq) * kv_heads * head_dim);
    std::vector<float> v(q.size() / group);
    for (int i = 0; i < static_cast<int>(q.size()); ++i) q[i] = pattern_value(i, 7, 3, 17, 4.0f);
    for (int i = 0; i < static_cast<int>(k.size()); ++i) k[i] = pattern_value(i, 5, 1, 13, 4.0f);
    for (int i = 0; i < static_cast<int>(v.size()); ++i) v[i] = pattern_value(i, 11, 7, 19, 4.0f);

    std::vector<float> actual(q.size());
    CHECK(benchmark::attention(q.data(), k.data(), v.data(), seq, heads, kv_heads, head_dim,
                               actual.data()));

    std::vector<float> expected(q.size(), 0.0f);
    std::vector<float> scores(seq);
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int t = 0; t < seq; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int kv = h / group;
            const std::size_t q_offset =
                (static_cast<std::size_t>(t) * heads + h) * head_dim;
            for (int j = 0; j <= t; ++j) {
                const std::size_t k_offset =
                    (static_cast<std::size_t>(j) * kv_heads + kv) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q[q_offset + d] * k[k_offset + d];
                scores[j] = dot * scale;
            }
            float max_score = scores[0];
            for (int j = 1; j <= t; ++j) max_score = std::max(max_score, scores[j]);
            float sum = 0.0f;
            for (int j = 0; j <= t; ++j) {
                scores[j] = std::exp(scores[j] - max_score);
                sum += scores[j];
            }
            for (int j = 0; j <= t; ++j) {
                const float weight = scores[j] / sum;
                const std::size_t v_offset =
                    (static_cast<std::size_t>(j) * kv_heads + kv) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    expected[q_offset + d] += weight * v[v_offset + d];
                }
            }
        }
    }
    expect_close(actual, expected, "reference attention", 1e-5, 1e-5);
}

// Causal depthwise conv1d with [channels, kernel_size] taps and zero history.
void check_conv1d() {
    constexpr int channels = 3;
    constexpr int kernel_size = 3;
    constexpr int seq = 4;

    std::vector<float> input(static_cast<std::size_t>(seq) * channels);
    std::vector<float> kernel(static_cast<std::size_t>(channels) * kernel_size);
    for (int i = 0; i < static_cast<int>(input.size()); ++i) {
        input[i] = pattern_value(i, 7, 5, 17, 4.0f);
    }
    for (int i = 0; i < static_cast<int>(kernel.size()); ++i) {
        kernel[i] = pattern_value(i, 3, 2, 11, 4.0f);
    }

    std::vector<float> actual(static_cast<std::size_t>(seq) * channels);
    CHECK(benchmark::conv1d(input.data(), kernel.data(), channels, kernel_size, seq,
                            actual.data()));

    std::vector<float> expected(actual.size(), 0.0f);
    for (int c = 0; c < channels; ++c) {
        for (int t = 0; t < seq; ++t) {
            for (int j = 0; j < kernel_size; ++j) {
                const int source = t - (kernel_size - 1) + j;
                if (source < 0) continue;
                expected[static_cast<std::size_t>(t) * channels + c] +=
                    kernel[static_cast<std::size_t>(c) * kernel_size + j] *
                    input[static_cast<std::size_t>(source) * channels + c];
            }
        }
    }
    expect_close(actual, expected, "reference conv1d", 1e-6, 1e-6);
}

// Gated delta net: v-head to k-head mapping and the transposed state layout,
// including a non-zero initial state so both directions are exercised.
void check_gdn() {
    constexpr int seq = 3;
    constexpr int k_heads = 2;
    constexpr int v_heads = 4;
    constexpr int state_dim = 3;

    std::vector<float> q(static_cast<std::size_t>(seq) * k_heads * state_dim);
    std::vector<float> k(q.size());
    std::vector<float> v(static_cast<std::size_t>(seq) * v_heads * state_dim);
    std::vector<float> gate(static_cast<std::size_t>(seq) * v_heads);
    std::vector<float> beta(gate.size());
    for (int i = 0; i < static_cast<int>(q.size()); ++i) q[i] = pattern_value(i, 7, 3, 17, 8.0f);
    for (int i = 0; i < static_cast<int>(k.size()); ++i) k[i] = pattern_value(i, 5, 9, 13, 8.0f);
    for (int i = 0; i < static_cast<int>(v.size()); ++i) v[i] = pattern_value(i, 11, 7, 19, 8.0f);
    for (int i = 0; i < static_cast<int>(gate.size()); ++i) {
        gate[i] = pattern_value(i, 3, 1, 7, 8.0f);
        beta[i] = pattern_value(i, 5, 2, 11, 8.0f);
    }

    std::vector<float> initial_state(
        static_cast<std::size_t>(v_heads) * state_dim * state_dim);
    for (int i = 0; i < static_cast<int>(initial_state.size()); ++i) {
        initial_state[i] = pattern_value(i, 3, 5, 17, 8.0f);
    }

    std::vector<float> actual_out(static_cast<std::size_t>(seq) * v_heads * state_dim);
    std::vector<float> actual_state = initial_state;
    CHECK(benchmark::gdn(q.data(), k.data(), v.data(), gate.data(), beta.data(), seq, k_heads,
                         v_heads, state_dim, actual_out.data(), actual_state.data()));

    std::vector<float> expected_out(actual_out.size(), 0.0f);
    std::vector<float> expected_state = initial_state;
    const float scale = 1.0f / std::sqrt(static_cast<float>(state_dim));
    std::vector<float> sk(state_dim);
    std::vector<float> delta(state_dim);
    for (int h = 0; h < v_heads; ++h) {
        const int kh = h % k_heads;
        float* state = expected_state.data() + static_cast<std::size_t>(h) * state_dim * state_dim;
        for (int t = 0; t < seq; ++t) {
            const float decay = std::exp(gate[static_cast<std::size_t>(t) * v_heads + h]);
            const std::size_t k_offset =
                (static_cast<std::size_t>(t) * k_heads + kh) * state_dim;
            for (int j = 0; j < state_dim; ++j) {
                sk[j] = 0.0f;
                for (int i = 0; i < state_dim; ++i) {
                    sk[j] += state[i * state_dim + j] * decay * k[k_offset + i];
                }
            }
            const float beta_t = beta[static_cast<std::size_t>(t) * v_heads + h];
            for (int j = 0; j < state_dim; ++j) {
                delta[j] =
                    (v[(static_cast<std::size_t>(t) * v_heads + h) * state_dim + j] - sk[j]) *
                    beta_t;
            }
            for (int i = 0; i < state_dim; ++i) {
                for (int j = 0; j < state_dim; ++j) {
                    state[i * state_dim + j] =
                        state[i * state_dim + j] * decay + k[k_offset + i] * delta[j];
                }
            }
            const std::size_t q_offset =
                (static_cast<std::size_t>(t) * k_heads + kh) * state_dim;
            for (int j = 0; j < state_dim; ++j) {
                float sum = 0.0f;
                for (int i = 0; i < state_dim; ++i) {
                    sum += state[i * state_dim + j] * q[q_offset + i];
                }
                expected_out[(static_cast<std::size_t>(t) * v_heads + h) * state_dim + j] =
                    sum * scale;
            }
        }
    }
    expect_close(actual_out, expected_out, "reference gdn output", 1e-5, 1e-5);
    expect_close(actual_state, expected_state, "reference gdn state", 1e-5, 1e-5);
}

void check_token_sequences() {
    const std::int32_t a[] = {1, 2, 3};
    const std::int32_t b[] = {1, 2, 3};
    const auto same = benchmark::compare_token_sequences(a, 3, b, 3);
    CHECK(same.same);
    CHECK(same.matched_prefix == 3);
    CHECK(same.actual_size == 3 && same.expected_size == 3);

    // A prefix match that diverges later is not `same` but keeps the prefix.
    const std::int32_t c[] = {1, 2, 4};
    const auto diverged = benchmark::compare_token_sequences(a, 3, c, 3);
    CHECK(!diverged.same);
    CHECK(diverged.matched_prefix == 2);

    // A shorter actual stream (EOS early) reports its own length, not an error.
    const std::int32_t short_stream[] = {1, 2};
    const auto truncated = benchmark::compare_token_sequences(short_stream, 2, b, 3);
    CHECK(!truncated.same);
    CHECK(truncated.matched_prefix == 2);
    CHECK(truncated.actual_size == 2 && truncated.expected_size == 3);

    const auto empty = benchmark::compare_token_sequences(nullptr, 0, nullptr, 0);
    CHECK(empty.same);
    CHECK(empty.matched_prefix == 0);
}

void check_distributions() {
    using benchmark::compare_distributions;

    // Identical buffers: zero KL, identical ranks and margins, full overlap.
    const float flat[] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto same = compare_distributions(flat, flat, 4, 2);
    CHECK(same.kl_expected_actual == 0.0);
    CHECK(same.top1_actual == 0 && same.top1_expected == 0);
    CHECK(same.margin_actual == 0.0 && same.margin_expected == 0.0);
    CHECK(same.topk_overlap == 2);
    CHECK(same.topk_actual == std::vector<std::size_t>({0, 1}));
    CHECK(same.topk_expected == std::vector<std::size_t>({0, 1}));

    // KL(P_expected || P_actual) for expected [0.75, 0.25] and actual
    // [0.5, 0.5] is 0.13081203594113696.
    const float actual[] = {std::log(0.5f), std::log(0.5f)};
    const float expected[] = {std::log(0.75f), std::log(0.25f)};
    const auto shifted = compare_distributions(actual, expected, 2, 2);
    CHECK(std::fabs(shifted.kl_expected_actual - 0.13081203594113696) < 1e-6);
    CHECK(shifted.top1_actual == 0 && shifted.top1_expected == 0);
    CHECK(std::fabs(shifted.margin_actual) < 1e-6);
    CHECK(std::fabs(shifted.margin_expected - std::log(3.0f)) < 1e-6);
    CHECK(shifted.topk_overlap == 2);

    // Top-k overlap compares sets, not ranks; ties take lower indices.
    const float ranked_a[] = {5.0f, 4.0f, 3.0f, 2.0f};
    const float ranked_b[] = {5.0f, 3.0f, 4.0f, 1.0f};
    const auto ranked = compare_distributions(ranked_a, ranked_b, 4, 2);
    CHECK(ranked.topk_actual == std::vector<std::size_t>({0, 1}));
    CHECK(ranked.topk_expected == std::vector<std::size_t>({0, 2}));
    CHECK(ranked.topk_overlap == 1);
    CHECK(std::fabs(ranked.margin_actual - 1.0) < 1e-6);
    CHECK(std::fabs(ranked.margin_expected - 1.0) < 1e-6);

    // A token that actual effectively rules out dominates the KL.
    const float narrow[] = {0.0f, -1000.0f};
    const float uniform[] = {0.0f, 0.0f};
    const auto large = compare_distributions(narrow, uniform, 2, 1);
    CHECK(std::fabs(large.kl_expected_actual - 499.30685281944005) < 1e-6);

    // top_k == 0 reports no sets; a single token has an infinite margin.
    const auto none = compare_distributions(flat, flat, 4, 0);
    CHECK(none.topk_actual.empty() && none.topk_expected.empty());
    CHECK(none.topk_overlap == 0);
    const auto single = compare_distributions(flat, flat, 1, 1);
    CHECK(std::isinf(single.margin_actual));
}

}  // namespace

int main() {
    try {
        check_infinity_semantics();
        check_embedding_lookup();
        check_attention();
        check_conv1d();
        check_gdn();
        check_token_sequences();
        check_distributions();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "benchmark reference tests passed\n";
}
