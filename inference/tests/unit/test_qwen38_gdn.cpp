#include "qwen3.8-27b/gdn.h"

#include "kernel/dequant.h"

#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::kernel::kTypeF32;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::GdnState;
using instinct::models::qwen38::GdnWeights;
using instinct::models::qwen38::gdn_block;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

constexpr int kHidden = 4;
constexpr int kInner = 4;
constexpr int kState = 2;
constexpr int kKHeads = 1;
constexpr int kVHeads = 2;
constexpr int kKernel = 2;
constexpr int kSeq = 3;
constexpr int kConvChannels = kInner + 2 * kKHeads * kState;

Config make_config() {
    Config config;
    config.embedding_length = kHidden;
    config.ssm_inner_size = kInner;
    config.ssm_state_size = kState;
    config.ssm_group_count = kKHeads;
    config.ssm_time_step_rank = kVHeads;
    config.ssm_conv_kernel = kKernel;
    config.rms_epsilon = 1e-6f;
    return config;
}

struct Model {
    std::vector<float> attn_norm;
    std::vector<float> wqkv;
    std::vector<float> z_proj;
    std::vector<float> conv1d;
    std::vector<float> beta_proj;
    std::vector<float> alpha_proj;
    std::vector<float> dt_bias;
    std::vector<float> a;
    std::vector<float> ssm_norm;
    std::vector<float> ssm_out;

    GdnWeights view() const {
        return {attn_norm.data(), {wqkv.data(), kTypeF32}, {z_proj.data(), kTypeF32},
                conv1d.data(), {beta_proj.data(), kTypeF32},
                {alpha_proj.data(), kTypeF32}, dt_bias.data(), a.data(),
                ssm_norm.data(), {ssm_out.data(), kTypeF32}};
    }
};

// Deterministic values in multiples of 1/8, exactly representable in float so the
// float64 reference sees identical inputs.
Model tiny_model() {
    return Model{
        {-1.25f, -0.875f, -0.5f, -0.125f},
        {-1.0f,  -0.375f, 0.25f, 0.875f,
         -1.25f, -0.625f, 0.0f,  0.625f,
         1.25f,  -0.875f, -0.25f, 0.375f,
         1.0f,   -1.125f, -0.5f, 0.125f,
         0.75f,  -1.375f, -0.75f, -0.125f,
         0.5f,   1.125f, -1.0f,  -0.375f,
         0.25f,  0.875f, -1.25f, -0.625f,
         0.0f,   0.625f, 1.25f,  -0.875f},
        {-1.125f, -0.25f, 0.625f, -1.25f,
         -0.375f, 0.5f,   -1.375f, -0.5f,
         0.375f,  1.25f,  -0.625f, 0.25f,
         1.125f,  -0.75f, 0.125f,  1.0f},
        {-0.75f, -0.5f,  -0.375f, -0.125f,
         0.0f,   0.25f,  0.375f,  0.625f,
         0.75f,  1.0f,   1.125f,  -1.375f,
         -1.25f, -1.0f,  -0.875f, -0.625f},
        {-0.5f, 0.125f, 0.75f, -1.375f,
         -0.75f, -0.125f, 0.5f, 1.125f},
        {-1.25f, -0.375f, 0.5f, -1.375f,
         -0.5f,  0.375f,  1.25f, -0.625f},
        {-0.875f, -0.5f},
        {-0.5f, -0.75f},
        {1.25f, 0.75f},
        {-0.25f, 0.375f, 1.0f, -1.125f,
         -0.5f,  0.125f, 0.75f, -1.375f,
         -0.75f, -0.125f, 0.5f, 1.125f,
         -1.0f,  -0.375f, 0.25f, 0.875f},
    };
}

const std::vector<float> kInput = {
    -1.0f, -0.125f, 0.75f, -1.125f,
    -0.25f, 0.625f, -1.25f, -0.375f,
    0.5f,  -1.375f, -0.5f, 0.375f,
};

std::vector<float> run_block(const Model& model, const std::vector<float>& x) {
    std::vector<float> out(x.size());
    GdnState state;
    gdn_block(make_config(), model.view(), x.data(), kSeq, 0, state, out.data());
    return out;
}

void test_numeric_vector() {
    // Independently computed with a float64 numpy reference (/tmp script, not committed).
    const double expected[kSeq * kHidden] = {
        -3.0399427095539537,  -2.062652831509129,   1.6389248146079938,
        -0.13378530734718164, -1.3548637981474712,  -0.45609072220395364,
        -0.90456728981237244, -0.0057942138688552025, 2.4579443239605112,
        -0.055917570584342213, 0.34873936852659493, 0.58487747398174206,
    };
    const std::vector<float> out = run_block(tiny_model(), kInput);
    for (std::size_t i = 0; i < out.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(out[i]) - expected[i]);
        if (diff > 1e-5) {
            throw std::runtime_error("out[" + std::to_string(i) + "] = " +
                                     std::to_string(out[i]) + ", expected " +
                                     std::to_string(expected[i]));
        }
    }
}

void test_zero_weights_residual() {
    // Zero weights leave only the residual. Size the shared buffer for wqkv, the
    // largest weight: [conv_channels, hidden].
    std::vector<float> zeros(kConvChannels * kHidden, 0.0f);
    const GdnWeights weights{
        zeros.data(), {zeros.data(), kTypeF32}, {zeros.data(), kTypeF32}, zeros.data(),
        {zeros.data(), kTypeF32}, {zeros.data(), kTypeF32}, zeros.data(), zeros.data(),
        zeros.data(), {zeros.data(), kTypeF32}};
    GdnState state;
    std::vector<float> out(kInput.size());
    gdn_block(make_config(), weights, kInput.data(), kSeq, 0, state, out.data());
    CHECK(out == kInput);
}

void test_causality() {
    const Model model = tiny_model();
    const std::vector<float> base = run_block(model, kInput);

    // Replace token 2; tokens 0 and 1 must be untouched.
    std::vector<float> modified = kInput;
    for (int i = 2 * kHidden; i < kSeq * kHidden; ++i) modified[i] = 1.0f - modified[i];
    const std::vector<float> shifted = run_block(model, modified);

    for (int i = 0; i < 2 * kHidden; ++i) CHECK(base[i] == shifted[i]);
    bool token2_changed = false;
    for (int i = 2 * kHidden; i < kSeq * kHidden; ++i) {
        token2_changed = token2_changed || (base[i] != shifted[i]);
    }
    CHECK(token2_changed);
}
void test_state_matches_full(const Model& model) {
    const std::vector<float> full = run_block(model, kInput);
    GdnState state;
    std::vector<float> stepped(kInput.size());
    for (int t = 0; t < kSeq; ++t) {
        gdn_block(make_config(), model.view(), kInput.data() + t * kHidden, 1, t, state,
                  stepped.data() + t * kHidden);
    }
    CHECK(stepped == full);
}

}  // namespace

int main() {
    try {
        test_numeric_vector();
        test_zero_weights_residual();
        test_causality();
        test_state_matches_full(tiny_model());
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "qwen38 GDN tests passed\n";
}
