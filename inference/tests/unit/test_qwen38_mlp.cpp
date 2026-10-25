#include "qwen3.8-27b/swiglu_mlp.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::models::qwen38::Config;
using instinct::models::qwen38::SwiGluWeights;
using instinct::models::qwen38::swiglu_mlp_block;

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
        return {post_attention_norm.data(), gate.data(), up.data(), down.data()};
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
        const SwiGluWeights weights{zeros.data(), zeros.data(), zeros.data(), zeros.data()};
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
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "qwen38 MLP tests passed\n";
}
