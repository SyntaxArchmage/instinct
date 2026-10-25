#include "qwen3.8-27b/full_attention.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::models::qwen38::Config;
using instinct::models::qwen38::FullAttentionWeights;
using instinct::models::qwen38::full_attention_block;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

constexpr int kHidden = 4;
constexpr int kHeads = 2;
constexpr int kKvHeads = 1;
constexpr int kHeadDim = 2;
constexpr int kSeq = 2;
constexpr int kRopeDim = 2;

constexpr int kWideHidden = 8;
constexpr int kWideHeads = 4;
constexpr int kWideKvHeads = 2;
constexpr int kWideHeadDim = 8;
constexpr int kWideRopeDim = 4;
constexpr int kWideSeq = 3;

Config make_config(int hidden, int heads, int kv_heads, int head_dim, int rope_dim) {
    Config config;
    config.embedding_length = static_cast<std::uint32_t>(hidden);
    config.head_count = static_cast<std::uint32_t>(heads);
    config.head_count_kv = static_cast<std::uint32_t>(kv_heads);
    config.key_length = static_cast<std::uint32_t>(head_dim);
    config.value_length = static_cast<std::uint32_t>(head_dim);
    config.rope_dimension_count = static_cast<std::uint32_t>(rope_dim);
    config.rms_epsilon = 1e-6f;
    config.rope_freq_base = 10000.0f;
    return config;
}

struct Model {
    std::vector<float> attn_norm;
    std::vector<float> wq;
    std::vector<float> wk;
    std::vector<float> wv;
    std::vector<float> wo;
    std::vector<float> q_norm;
    std::vector<float> k_norm;

    FullAttentionWeights view() const {
        return {attn_norm.data(), wq.data(), wk.data(), wv.data(), wo.data(),
                q_norm.data(), k_norm.data()};
    }
};

// Deterministic values in multiples of 1/8, exactly representable in float so the
// float64 reference sees identical inputs.
std::vector<float> patterned_vector(int count, int stride, int offset, int modulus,
                                    float divisor = 8.0f) {
    std::vector<float> values(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        values[static_cast<std::size_t>(i)] =
            static_cast<float>((i * stride + offset) % modulus - modulus / 2) / divisor;
    }
    return values;
}

Model tiny_model() {
    return Model{
        {1.0f, 0.5f, -0.25f, 2.0f},
        {0.1f,  -0.2f,  0.3f,   0.0f,
         -0.1f,  0.2f,  0.0f,   0.4f,
         0.25f,  0.0f, -0.5f,   0.1f,
         0.0f,   0.3f,  0.2f,  -0.4f,
         -0.3f,  0.15f, 0.1f,   0.05f,
         0.2f,  -0.25f, 0.35f,  0.0f,
         0.05f,  0.4f,  0.0f,  -0.15f,
         -0.2f,  0.1f,  0.25f,  0.3f},
        {0.2f,  -0.1f,  0.3f,  0.0f,
         -0.15f, 0.25f, 0.1f,  0.35f},
        {0.4f,   0.1f, -0.2f,  0.05f,
         -0.05f, 0.3f,  0.15f, -0.25f},
        {0.2f,  -0.1f,  0.05f,  0.3f,
         -0.25f, 0.15f, 0.4f,  -0.05f,
         0.1f,   0.2f, -0.3f,   0.25f,
         0.0f,  -0.4f,  0.1f,   0.35f},
        {1.0f, 0.5f},
        {0.75f, 1.25f},
    };
}

// Non-degenerate fixture: 4 query heads sharing 2 KV heads (group = 2), head_dim 8
// with only the first 4 dims rotated, and a 3-token sequence at positions {0, 3, 7}.
Model wide_model() {
    return Model{
        patterned_vector(kWideHidden, 7, 3, 19, 4.0f),
        patterned_vector(2 * kWideHeads * kWideHeadDim * kWideHidden, 37, 11, 23),
        patterned_vector(kWideKvHeads * kWideHeadDim * kWideHidden, 29, 5, 23),
        patterned_vector(kWideKvHeads * kWideHeadDim * kWideHidden, 41, 17, 23),
        patterned_vector(kWideHidden * kWideHeads * kWideHeadDim, 31, 3, 23),
        {1.0f, 0.5f, -0.25f, 2.0f, 0.75f, -1.5f, 0.125f, -0.5f},
        {0.75f, 1.25f, -0.5f, 0.25f, 1.5f, -0.125f, 0.5f, -1.0f},
    };
}

const std::vector<float>& input() {
    static const std::vector<float> x = {0.5f, -1.0f, 0.25f, 2.0f,
                                         1.5f, 0.5f, -0.75f, 0.0f};
    return x;
}

const std::vector<float>& wide_input() {
    static const std::vector<float> x =
        patterned_vector(kWideSeq * kWideHidden, 13, 5, 17, 4.0f);
    return x;
}

std::vector<float> run_block(const Config& config, const Model& model,
                             const std::vector<float>& x,
                             const std::vector<int>& positions) {
    const int seq = static_cast<int>(positions.size());
    std::vector<float> out(static_cast<std::size_t>(seq) * config.embedding_length);
    full_attention_block(config, model.view(), x.data(), positions.data(), seq, out.data());
    return out;
}

void expect_close(const float* out, const double* expected, int count, double tolerance) {
    for (int i = 0; i < count; ++i) {
        const double diff = std::fabs(static_cast<double>(out[i]) - expected[i]);
        if (diff > tolerance) {
            throw std::runtime_error("out[" + std::to_string(i) + "] = " +
                                     std::to_string(out[i]) + ", expected " +
                                     std::to_string(expected[i]));
        }
    }
}

void test_output_shape(const Model& model) {
    const float sentinel = 12345.0f;
    std::vector<float> out(static_cast<std::size_t>(kSeq) * kHidden + 2, sentinel);
    const int positions[kSeq] = {0, 1};
    full_attention_block(make_config(kHidden, kHeads, kKvHeads, kHeadDim, kRopeDim),
                         model.view(), input().data(), positions, kSeq, out.data());

    CHECK(out[out.size() - 2] == sentinel);
    CHECK(out[out.size() - 1] == sentinel);
    for (int i = 0; i < kSeq * kHidden; ++i) CHECK(std::isfinite(out[i]));

    // One token run equals the first row of the two-token run (causal).
    std::vector<float> single(static_cast<std::size_t>(kHidden) + 1, sentinel);
    const int first_position = 0;
    full_attention_block(make_config(kHidden, kHeads, kKvHeads, kHeadDim, kRopeDim),
                         model.view(), input().data(), &first_position, 1, single.data());
    CHECK(single[kHidden] == sentinel);
    for (int i = 0; i < kHidden; ++i) CHECK(single[i] == out[i]);
}

void test_zero_weights_residual() {
    // Zero weights leave only the residual. Size the shared buffer for wq, the
    // largest weight: [2 * n_heads * head_dim, hidden].
    std::vector<float> zeros(2 * kHeads * kHeadDim * kHidden, 0.0f);
    const FullAttentionWeights weights{zeros.data(), zeros.data(), zeros.data(), zeros.data(),
                                       zeros.data(), zeros.data(), zeros.data()};
    const int positions[kSeq] = {0, 1};
    std::vector<float> out(input().size());
    full_attention_block(make_config(kHidden, kHeads, kKvHeads, kHeadDim, kRopeDim), weights,
                         input().data(), positions, kSeq, out.data());
    CHECK(out == input());
}

void test_causal_mask(const Model& model) {
    const Config config = make_config(kHidden, kHeads, kKvHeads, kHeadDim, kRopeDim);
    const std::vector<float> base = run_block(config, model, input(), {0, 1});
    const std::vector<float> shifted = run_block(config, model, input(), {0, 7});

    for (int i = 0; i < kHidden; ++i) CHECK(base[i] == shifted[i]);
    bool changed = false;
    for (int i = kHidden; i < kSeq * kHidden; ++i) changed = changed || (base[i] != shifted[i]);
    CHECK(changed);
}

void test_full_numeric_vector(const Model& model) {
    // Independently computed with a float64 numpy reference (/tmp script, not committed).
    const double expected[kSeq * kHidden] = {
        0.34348005650665636,  -0.997054738364339,   0.018424358454440265, 1.8282929863481876,
        1.5315325592768714,    0.5072600825651485,  -0.9121936767301266,  0.05948520029717165,
    };
    const std::vector<float> out =
        run_block(make_config(kHidden, kHeads, kKvHeads, kHeadDim, kRopeDim), model, input(),
                  {0, 1});
    expect_close(out.data(), expected, kSeq * kHidden, 1e-5);
}

void test_wide_numeric_vector(const Model& model) {
    // Interleaved/GPT-J rope, a wrong rope_freq_base or theta exponent, rotating all
    // head_dim, kv_head = h % n_kv_heads, or K-norm over the whole kv_dim each move an
    // output by at least ~0.1 here, far above the tolerance.
    const double expected[kWideSeq * kWideHidden] = {
        1.4318559643940412,    -9.2080266479198425,   -6.6539096896916412,
        -13.376849618457129,   -10.661274082293142,   10.565076906945855,
        19.237669082812712,    6.6042257060135352,    1.9220305048622217,
        0.73176532122284321,   -3.1577287958525986,   -13.710115681075902,
        -12.257926351327527,   8.6460719921162905,    5.3972494990915472,
        6.604070912133218,     4.8109916589315036,    -4.1657531704124366,
        -0.78654042454860407,  -2.8417146585088062,   -3.0105795436745053,
        2.2365846426341536,    -4.9312420433983792,   5.2593349291866556,
    };
    const std::vector<float> out =
        run_block(make_config(kWideHidden, kWideHeads, kWideKvHeads, kWideHeadDim, kWideRopeDim),
                  model, wide_input(), {0, 3, 7});
    expect_close(out.data(), expected, kWideSeq * kWideHidden, 1e-4);
}
}  // namespace

int main() {
    try {
        const Model model = tiny_model();
        const Model wide = wide_model();
        test_output_shape(model);
        test_zero_weights_residual();
        test_causal_mask(model);
        test_full_numeric_vector(model);
        test_wide_numeric_vector(wide);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "qwen38 attention tests passed\n";
}
