#include "qwen3.8-27b/swiglu_mlp.h"

#include "gguf_fixture.h"
#include "kernel/dequant.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::kernel::dequantize;
using instinct::kernel::kTypeF32;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::SwiGluWeights;
using instinct::models::qwen38::swiglu_mlp_block;
using instinct::test::kQ4_0;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

constexpr int kHidden = 4;
constexpr int kFfn = 6;
constexpr int kSeq = 2;

Config make_config() {
    Config config;
    config.embedding_length = kHidden;
    config.feed_forward_length = kFfn;
    config.rms_epsilon = 1e-6f;
    return config;
}

const std::vector<float> kInput = {0.5f, -1.0f, 0.25f, 2.0f,
                                   1.5f, 0.5f, -0.75f, 0.0f};

struct MlpModel {
    std::vector<float> post_attention_norm = {1.0f, 0.5f, -0.25f, 2.0f};
    std::vector<float> gate = {
        0.1f,  -0.2f,  0.3f,   0.0f,
        -0.1f,  0.2f,  0.0f,   0.4f,
        0.25f,  0.0f, -0.5f,   0.1f,
        0.0f,   0.3f,  0.2f,  -0.4f,
        -0.3f,  0.15f, 0.1f,   0.05f,
        0.2f,  -0.25f, 0.35f,  0.0f,
    };
    std::vector<float> up = {
        0.05f,  0.1f, -0.15f,  0.2f,
        -0.25f, 0.3f,  0.0f,   0.1f,
        0.15f, -0.05f, 0.4f,   0.0f,
        0.2f,   0.0f, -0.1f,   0.25f,
        -0.3f,  0.35f, 0.1f,  -0.2f,
        0.0f,   0.2f, -0.25f,  0.15f,
    };
    std::vector<float> down = {
        0.2f,  -0.1f,  0.05f,  0.3f, -0.25f, 0.15f,
        0.4f,  -0.05f, 0.1f,   0.2f, -0.3f,  0.25f,
        0.0f,  -0.4f,  0.1f,   0.35f, 0.05f, -0.15f,
        0.3f,   0.2f, -0.25f,  0.0f,  0.4f,  -0.1f,
    };

    SwiGluWeights view() const {
        return {post_attention_norm.data(), {gate.data(), kTypeF32}, {up.data(), kTypeF32},
                {down.data(), kTypeF32}};
    }
};

void expect_close(const std::vector<float>& out, const double* expected) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(out[i]) - expected[i]);
        if (diff > 1e-5) {
            throw std::runtime_error("out[" + std::to_string(i) + "] = " +
                                     std::to_string(out[i]) + ", expected " +
                                     std::to_string(expected[i]));
        }
    }
}

void check_quantized_equal_to_f32() {
    constexpr int hidden = 32;
    constexpr int ffn = 64;
    constexpr int seq = 2;
    Config config;
    config.embedding_length = hidden;
    config.feed_forward_length = ffn;
    config.rms_epsilon = 1e-6f;

    std::vector<float> norm(hidden);
    for (int i = 0; i < hidden; ++i) norm[i] = 0.5f + 0.1f * static_cast<float>(i % 7);
    std::vector<float> x(static_cast<std::size_t>(seq) * hidden);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((static_cast<int>(i) * 7 + 3) % 11 - 5) / 16.0f;
    }

    const auto gate_q = instinct::test::q4_0_data(ffn * hidden, 1);
    const auto up_q = instinct::test::q4_0_data(ffn * hidden, 2);
    const auto down_q = instinct::test::q4_0_data(hidden * ffn, 3);
    std::vector<float> gate_f(ffn * hidden);
    std::vector<float> up_f(ffn * hidden);
    std::vector<float> down_f(hidden * ffn);
    CHECK(dequantize(kQ4_0, gate_q.data(), gate_f.size(), gate_f.data()));
    CHECK(dequantize(kQ4_0, up_q.data(), up_f.size(), up_f.data()));
    CHECK(dequantize(kQ4_0, down_q.data(), down_f.size(), down_f.data()));

    const SwiGluWeights quantized{norm.data(), {gate_q.data(), kQ4_0},
                                  {up_q.data(), kQ4_0}, {down_q.data(), kQ4_0}};
    const SwiGluWeights f32{norm.data(), {gate_f.data(), kTypeF32},
                            {up_f.data(), kTypeF32}, {down_f.data(), kTypeF32}};
    std::vector<float> quantized_out(x.size());
    std::vector<float> f32_out(x.size());
    swiglu_mlp_block(config, quantized, x.data(), seq, quantized_out.data());
    swiglu_mlp_block(config, f32, x.data(), seq, f32_out.data());
    CHECK(quantized_out == f32_out);
}
}  // namespace

int main() {
    try {
        const MlpModel model;

        // Numeric fixture computed independently with numpy in float64 (/tmp script,
        // not committed).
        const double expected[kSeq * kHidden] = {
            0.42325594524965093,  -1.0324894111505705,  0.11215083735888748,
            2.0296485831348705,   1.4923084263691715,   0.49232240547850248,
            -0.74023798100407112, 0.018246644293290749,
        };
        std::vector<float> out(kInput.size());
        swiglu_mlp_block(make_config(), model.view(), kInput.data(), kSeq, out.data());
        expect_close(out, expected);

        // Zero weights leave only the residual. Size the shared buffer for `gate`,
        // the largest weight: [ffn, hidden].
        std::vector<float> zeros(kFfn * kHidden, 0.0f);
        const SwiGluWeights weights{
            zeros.data(), {zeros.data(), kTypeF32}, {zeros.data(), kTypeF32},
            {zeros.data(), kTypeF32}};
        std::vector<float> residual(kInput.size());
        swiglu_mlp_block(make_config(), weights, kInput.data(), kSeq, residual.data());
        CHECK(residual == kInput);

        // Exactly seq*hidden values are written.
        const float sentinel = 12345.0f;
        std::vector<float> guarded(kInput.size() + 2, sentinel);
        swiglu_mlp_block(make_config(), model.view(), kInput.data(), kSeq, guarded.data());
        CHECK(guarded[guarded.size() - 2] == sentinel);
        CHECK(guarded[guarded.size() - 1] == sentinel);
        for (int i = 0; i < kSeq * kHidden; ++i) CHECK(std::isfinite(guarded[i]));

        check_quantized_equal_to_f32();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "qwen38 MLP tests passed\n";
}
