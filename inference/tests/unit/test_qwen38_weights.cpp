#include "qwen3.8-27b/weights.h"

#include "qwen3.8-27b/model.h"

#include "gguf_fixture.h"
#include "qwen38_fixture.h"

#include "kernel/dequant.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using instinct::loader::GgufError;
using instinct::loader::GgufModel;
using instinct::loader::MappedFile;
using instinct::models::qwen38::BlockWeights;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::FullAttentionState;
using instinct::models::qwen38::GdnState;
using instinct::models::qwen38::bind_block;
using instinct::models::qwen38::full_attention_block;
using instinct::models::qwen38::gdn_block;
using instinct::models::qwen38::is_full_attention_layer;
using instinct::models::qwen38::LayerState;
using instinct::models::qwen38::main_layer_count;
using instinct::models::qwen38::parse_config;
using instinct::models::qwen38::resolve_block;
using instinct::models::qwen38::run_layer;
using instinct::models::qwen38::swiglu_mlp_block;
using instinct::test::TempFile;
using instinct::test::TensorSpec;
using instinct::test::add_layer;
using instinct::test::erase_spec;
using instinct::test::f32_data;
using instinct::test::make_file;
using instinct::test::tiny_config;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

const TensorSpec& spec_named(const std::vector<TensorSpec>& specs, const std::string& name) {
    for (const TensorSpec& spec : specs) {
        if (spec.name == name) return spec;
    }
    throw std::runtime_error("missing spec " + name);
}

TensorSpec& spec_mut(std::vector<TensorSpec>& specs, const std::string& name) {
    return const_cast<TensorSpec&>(spec_named(specs, name));
}

void expect_tensor(const std::vector<float>& actual, const TensorSpec& spec) {
    std::uint64_t elements = 1;
    for (const std::uint64_t dim : spec.dims) elements *= dim;
    CHECK(actual.size() == elements);
    std::vector<float> expected(actual.size());
    CHECK(instinct::kernel::dequantize(spec.type, spec.data.data(), expected.size(),
                                       expected.data()));
    CHECK(actual == expected);
}

void expect_matrix(const instinct::models::qwen38::MatrixView& view,
                   const TensorSpec& spec) {
    CHECK(view.type == spec.type);
    CHECK(view.data != nullptr);
    CHECK(std::memcmp(view.data, spec.data.data(), spec.data.size()) == 0);
}

std::vector<TensorSpec> make_specs(const Config& config) {
    std::vector<TensorSpec> specs;
    add_layer(specs, config, 0, 0);
    add_layer(specs, config, 3, 7);
    return specs;
}

void expect_common(const std::vector<TensorSpec>& specs, std::uint32_t layer,
                   const BlockWeights& weights) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    expect_tensor(weights.attn_norm, spec_named(specs, prefix + "attn_norm.weight"));
    expect_tensor(weights.post_attention_norm,
                  spec_named(specs, prefix + "post_attention_norm.weight"));
    expect_matrix(weights.gate, spec_named(specs, prefix + "ffn_gate.weight"));
    expect_matrix(weights.up, spec_named(specs, prefix + "ffn_up.weight"));
    expect_matrix(weights.down, spec_named(specs, prefix + "ffn_down.weight"));
}

std::vector<float> make_input(std::uint32_t hidden) {
    std::vector<float> x(2 * static_cast<std::size_t>(hidden));
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((static_cast<int>(i) * 7 + 3) % 11 - 5) / 16.0f;
    }
    return x;
}

void smoke_gdn(const Config& config, const BlockWeights& weights) {
    std::vector<float> x = make_input(config.embedding_length);
    std::vector<float> attn(x.size());
    std::vector<float> expected(x.size());
    std::vector<float> scratch(x.size());
    std::vector<float> actual(x.size());
    GdnState block_state;
    gdn_block(config, weights.gdn_view(), x.data(), 2, 0, block_state, attn.data());
    swiglu_mlp_block(config, weights.mlp_view(), attn.data(), 2, expected.data());
    LayerState layer_state;
    run_layer(config, weights, x.data(), 2, 0, layer_state, scratch.data(), actual.data());
    CHECK(actual == expected);
    CHECK(actual != attn);
    for (const float value : actual) CHECK(std::isfinite(value));
}

void smoke_full_attention(const Config& config, const BlockWeights& weights) {
    std::vector<float> x = make_input(config.embedding_length);
    std::vector<float> attn(x.size());
    std::vector<float> expected(x.size());
    std::vector<float> scratch(x.size());
    std::vector<float> actual(x.size());
    FullAttentionState block_state;
    full_attention_block(config, weights.attention_view(), x.data(), 2, 0, block_state,
                         attn.data());
    swiglu_mlp_block(config, weights.mlp_view(), attn.data(), 2, expected.data());
    LayerState layer_state;
    run_layer(config, weights, x.data(), 2, 0, layer_state, scratch.data(), actual.data());
    CHECK(actual == expected);
    CHECK(actual != attn);
    for (const float value : actual) CHECK(std::isfinite(value));
}

void expect_bind_error(const std::vector<TensorSpec>& specs, const Config& config,
                       std::uint32_t layer, const std::string& needle) {
    TempFile temp(make_file(specs));
    const auto model = instinct::loader::parse_gguf(temp.path);
    CHECK(model.has_value());
    MappedFile file(temp.path);
    std::string error;
    CHECK(!bind_block(*model, file, config, layer, &error));
    CHECK(error.find(needle) != std::string::npos);
}

void check_binding(const std::vector<TensorSpec>& specs, const Config& config,
                   const GgufModel& model, const MappedFile& file) {
    std::string error;
    {
        auto weights = bind_block(model, file, config, 0, &error);
        CHECK(weights.has_value());
        CHECK(!weights->full_attention);
        expect_common(specs, 0, *weights);
        expect_tensor(weights->wqkv, spec_named(specs, "blk.0.attn_qkv.weight"));
        expect_tensor(weights->z, spec_named(specs, "blk.0.attn_gate.weight"));
        expect_tensor(weights->conv1d, spec_named(specs, "blk.0.ssm_conv1d.weight"));
        expect_tensor(weights->beta, spec_named(specs, "blk.0.ssm_beta.weight"));
        expect_tensor(weights->alpha, spec_named(specs, "blk.0.ssm_alpha.weight"));
        expect_tensor(weights->dt_bias, spec_named(specs, "blk.0.ssm_dt.bias"));
        expect_tensor(weights->a, spec_named(specs, "blk.0.ssm_a"));
        expect_tensor(weights->ssm_norm, spec_named(specs, "blk.0.ssm_norm.weight"));
        expect_tensor(weights->ssm_out, spec_named(specs, "blk.0.ssm_out.weight"));
        CHECK(weights->wq.empty() && weights->wk.empty() && weights->wv.empty() &&
              weights->wo.empty() && weights->q_norm.empty() && weights->k_norm.empty());
        smoke_gdn(config, *weights);
    }

    {
        auto weights = bind_block(model, file, config, 3, &error);
        CHECK(weights.has_value());
        CHECK(weights->full_attention);
        expect_common(specs, 3, *weights);
        expect_tensor(weights->wq, spec_named(specs, "blk.3.attn_q.weight"));
        expect_tensor(weights->wk, spec_named(specs, "blk.3.attn_k.weight"));
        expect_tensor(weights->wv, spec_named(specs, "blk.3.attn_v.weight"));
        expect_tensor(weights->wo, spec_named(specs, "blk.3.attn_output.weight"));
        expect_tensor(weights->q_norm, spec_named(specs, "blk.3.attn_q_norm.weight"));
        expect_tensor(weights->k_norm, spec_named(specs, "blk.3.attn_k_norm.weight"));
        CHECK(weights->wqkv.empty() && weights->z.empty() && weights->ssm_out.empty());
        smoke_full_attention(config, *weights);
    }

    CHECK(!is_full_attention_layer(config, 0));
    CHECK(is_full_attention_layer(config, 3));
    CHECK(is_full_attention_layer(config, 7));
    CHECK(!is_full_attention_layer(config, 4));

    CHECK(!bind_block(model, file, config, 4, &error));
    CHECK(error.find("MTP") != std::string::npos);
    CHECK(!bind_block(model, file, config, 5, &error));
    CHECK(error.find("range") != std::string::npos);
}

void check_errors(const std::vector<TensorSpec>& specs, const Config& config) {
    {
        std::vector<TensorSpec> missing = specs;
        erase_spec(missing, "blk.0.ssm_norm.weight");
        expect_bind_error(missing, config, 0, "ssm_norm");
    }
    {
        std::vector<TensorSpec> wrong = specs;
        TensorSpec& tensor = spec_mut(wrong, "blk.3.attn_q_norm.weight");
        tensor.dims = {3};
        tensor.data = f32_data(3, 5, 1);
        expect_bind_error(wrong, config, 3, "shape");
    }
    {
        std::vector<TensorSpec> unsupported = specs;
        TensorSpec& tensor = spec_mut(unsupported, "blk.0.ssm_a");
        tensor.type = 1;  // F16: valid layout, unsupported by kernel::dequantize
        tensor.data.assign(2 * sizeof(std::uint16_t), 0);
        expect_bind_error(unsupported, config, 0, "unsupported quant");
    }
}

void check_real_model() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    if (path == nullptr) {
        std::cout << "real model binding skipped (set INSTINCT_TEST_MODEL)\n";
        return;
    }
    GgufError gguf_error;
    const auto model = instinct::loader::parse_gguf(std::filesystem::path(path), &gguf_error);
    CHECK(model.has_value());
    std::string error;
    const auto config = parse_config(*model, &error);
    CHECK(config.has_value());

    const std::uint32_t main_layers = main_layer_count(*config);
    std::uint32_t full = 0;
    std::uint32_t gdn = 0;
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        const auto tensors = resolve_block(*model, *config, layer, &error);
        CHECK(tensors.has_value());
        CHECK(tensors->full_attention == is_full_attention_layer(*config, layer));
        if (tensors->full_attention) {
            ++full;
            CHECK(tensors->wq != nullptr && tensors->wk != nullptr && tensors->wv != nullptr);
            CHECK(tensors->wo != nullptr && tensors->wqkv == nullptr);
        } else {
            ++gdn;
            CHECK(tensors->wqkv != nullptr && tensors->ssm_out != nullptr);
            CHECK(tensors->wq == nullptr);
        }
    }
    CHECK(full > 0 && gdn > 0);

    const std::uint32_t first_full = config->full_attention_interval - 1;
    CHECK(!is_full_attention_layer(*config, 0));
    CHECK(is_full_attention_layer(*config, first_full));
    CHECK(first_full < main_layers);

    MappedFile file{std::filesystem::path(path)};
    {
        auto weights = bind_block(*model, file, *config, 0, &error);
        CHECK(weights.has_value());
        CHECK(!weights->full_attention);
        const std::uint64_t hidden = config->embedding_length;
        const std::uint64_t inner = config->ssm_inner_size;
        const std::uint64_t conv_channels =
            inner + 2 * static_cast<std::uint64_t>(config->ssm_group_count) *
                        config->ssm_state_size;
        CHECK(weights->wqkv.size() == hidden * conv_channels);
        CHECK(weights->z.size() == hidden * inner);
        CHECK(weights->conv1d.size() == config->ssm_conv_kernel * conv_channels);
        CHECK(weights->ssm_out.size() == inner * hidden);
        for (const float value : weights->attn_norm) CHECK(std::isfinite(value));
        smoke_gdn(*config, *weights);
    }
    {
        auto weights = bind_block(*model, file, *config, first_full, &error);
        CHECK(weights.has_value());
        CHECK(weights->full_attention);
        const std::uint64_t hidden = config->embedding_length;
        const std::uint64_t q_dim =
            static_cast<std::uint64_t>(config->head_count) * config->key_length;
        const std::uint64_t kv_dim =
            static_cast<std::uint64_t>(config->head_count_kv) * config->key_length;
        CHECK(weights->wq.size() == 2 * q_dim * hidden);
        CHECK(weights->wk.size() == kv_dim * hidden);
        CHECK(weights->wo.size() == q_dim * hidden);
        for (const float value : weights->wq) CHECK(std::isfinite(value));
        smoke_full_attention(*config, *weights);
    }
    if (config->nextn_predict_layers != 0) {
        CHECK(!bind_block(*model, file, *config, config->block_count - 1, &error));
        CHECK(error.find("MTP") != std::string::npos);
    }
    std::cout << "real model binding passed (" << full << " full, " << gdn << " GDN)\n";
}
}  // namespace

int main() {
    try {
        const Config config = tiny_config();
        const std::vector<TensorSpec> specs = make_specs(config);
        TempFile temp(make_file(specs));
        const auto model = instinct::loader::parse_gguf(temp.path);
        CHECK(model.has_value());
        MappedFile file(temp.path);

        check_binding(specs, config, *model, file);
        check_errors(specs, config);
        check_real_model();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "qwen38 weight binding tests passed\n";
}
