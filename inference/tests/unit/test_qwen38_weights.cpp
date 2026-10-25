#include "qwen3.8-27b/weights.h"

#include "kernel/dequant.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <unistd.h>

using instinct::loader::GgufError;
using instinct::loader::GgufModel;
using instinct::loader::MappedFile;
using instinct::models::qwen38::BlockWeights;
using instinct::models::qwen38::Config;
using instinct::models::qwen38::bind_block;
using instinct::models::qwen38::full_attention_block;
using instinct::models::qwen38::gdn_block;
using instinct::models::qwen38::is_full_attention_layer;
using instinct::models::qwen38::parse_config;
using instinct::models::qwen38::resolve_block;
using instinct::models::qwen38::swiglu_mlp_block;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

using Bytes = std::vector<std::uint8_t>;

struct TensorSpec {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::int32_t type;
    Bytes data;
};

struct TempFile {
    std::filesystem::path path;
    explicit TempFile(const Bytes& bytes) {
        static int counter = 0;
        path = std::filesystem::temp_directory_path() /
               ("instinct_weights_test_" + std::to_string(::getpid()) + "_" +
                std::to_string(counter++));
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        CHECK(out.good());
    }
    ~TempFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

void put(Bytes& out, std::string_view text) { out.insert(out.end(), text.begin(), text.end()); }
void le(Bytes& out, std::uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}
void u32(Bytes& out, std::uint32_t value) { le(out, value, 4); }
void u64(Bytes& out, std::uint64_t value) { le(out, value, 8); }
void f32(Bytes& out, float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    u32(out, bits);
}
void str(Bytes& out, std::string_view text) {
    u64(out, text.size());
    put(out, text);
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

void tensor_meta(Bytes& out, const TensorSpec& spec, std::uint64_t offset) {
    str(out, spec.name);
    u32(out, static_cast<std::uint32_t>(spec.dims.size()));
    for (const std::uint64_t dim : spec.dims) u64(out, dim);
    u32(out, static_cast<std::uint32_t>(spec.type));
    u64(out, offset);
}

Bytes make_file(const std::vector<TensorSpec>& specs) {
    Bytes out;
    put(out, "GGUF");
    u32(out, 3);
    u64(out, specs.size());
    u64(out, 0);

    std::uint64_t offset = 0;
    for (const TensorSpec& spec : specs) {
        tensor_meta(out, spec, offset);
        offset = align_up(offset + spec.data.size(), 32);
    }
    while (out.size() % 32 != 0) out.push_back(0);
    for (const TensorSpec& spec : specs) {
        out.insert(out.end(), spec.data.begin(), spec.data.end());
        while (out.size() % 32 != 0) out.push_back(0);
    }
    return out;
}

Bytes f32_data(std::size_t elements, int mul, int add) {
    Bytes out;
    out.reserve(elements * sizeof(float));
    for (std::size_t i = 0; i < elements; ++i) {
        const int value = (static_cast<int>(i) * mul + add) % 17 - 8;
        f32(out, static_cast<float>(value) / 8.0f);
    }
    return out;
}

Bytes q4_0_data(std::size_t elements) {
    const std::size_t block = instinct::kernel::dequant_block_size(2);
    const std::size_t bytes = instinct::kernel::dequant_block_bytes(2);
    CHECK(block != 0 && bytes >= 2);
    CHECK(elements % block == 0);
    Bytes out;
    for (std::size_t offset = 0; offset < elements / block; ++offset) {
        out.push_back(0x00);
        out.push_back(0x38);  // f16 scale 0.5
        for (std::size_t i = 2; i < bytes; ++i) {
            out.push_back(static_cast<std::uint8_t>(
                (static_cast<int>(offset) * 37 + static_cast<int>(i) * 11) & 0xFF));
        }
    }
    return out;
}

void add(std::vector<TensorSpec>& specs, std::string name,
         std::initializer_list<std::uint64_t> dims, std::int32_t type, Bytes data) {
    std::uint64_t elements = 1;
    for (const std::uint64_t dim : dims) elements *= dim;
    const std::size_t block = instinct::kernel::dequant_block_size(type);
    const std::size_t bytes = instinct::kernel::dequant_block_bytes(type);
    CHECK(block != 0 && bytes != 0);
    CHECK(elements % block == 0);
    CHECK(data.size() == static_cast<std::size_t>(elements / block) * bytes);
    specs.push_back({std::move(name), std::vector<std::uint64_t>(dims), type, std::move(data)});
}

void add_f32(std::vector<TensorSpec>& specs, const std::string& name,
             std::initializer_list<std::uint64_t> dims, int mul, int seed) {
    std::uint64_t elements = 1;
    for (const std::uint64_t dim : dims) elements *= dim;
    add(specs, name, dims, 0, f32_data(static_cast<std::size_t>(elements), mul, seed));
}

const TensorSpec& spec_named(const std::vector<TensorSpec>& specs, const std::string& name) {
    for (const TensorSpec& spec : specs) {
        if (spec.name == name) return spec;
    }
    throw std::runtime_error("missing spec " + name);
}

TensorSpec& spec_mut(std::vector<TensorSpec>& specs, const std::string& name) {
    return const_cast<TensorSpec&>(spec_named(specs, name));
}

void erase_spec(std::vector<TensorSpec>& specs, const std::string& name) {
    specs.erase(std::remove_if(specs.begin(), specs.end(),
                               [&](const TensorSpec& spec) { return spec.name == name; }),
                specs.end());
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

Config make_config() {
    Config config;
    config.block_count = 5;
    config.nextn_predict_layers = 1;
    config.full_attention_interval = 4;
    config.embedding_length = 32;
    config.feed_forward_length = 64;
    config.head_count = 2;
    config.head_count_kv = 1;
    config.key_length = 4;
    config.value_length = 4;
    config.rope_dimension_count = 4;
    config.ssm_conv_kernel = 2;
    config.ssm_state_size = 4;
    config.ssm_group_count = 1;
    config.ssm_time_step_rank = 2;
    config.ssm_inner_size = 8;
    config.rms_epsilon = 1e-6f;
    config.rope_freq_base = 10000.0f;
    return config;
}

std::vector<TensorSpec> make_specs(const Config& config) {
    const std::uint64_t hidden = config.embedding_length;
    const std::uint64_t ffn = config.feed_forward_length;
    const std::uint64_t head_dim = config.key_length;
    const std::uint64_t q_dim =
        static_cast<std::uint64_t>(config.head_count) * head_dim;
    const std::uint64_t kv_dim =
        static_cast<std::uint64_t>(config.head_count_kv) * head_dim;
    const std::uint64_t inner = config.ssm_inner_size;
    const std::uint64_t rank = config.ssm_time_step_rank;
    const std::uint64_t conv_kernel = config.ssm_conv_kernel;
    const std::uint64_t conv_channels =
        inner + 2 * static_cast<std::uint64_t>(config.ssm_group_count) *
                    config.ssm_state_size;
    const std::uint64_t head_v_dim = inner / rank;

    std::vector<TensorSpec> specs;
    auto add_common = [&](std::uint32_t layer, int seed) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        add_f32(specs, prefix + "attn_norm.weight", {hidden}, 7, seed);
        add_f32(specs, prefix + "post_attention_norm.weight", {hidden}, 5, seed + 1);
        add_f32(specs, prefix + "ffn_gate.weight", {hidden, ffn}, 3, seed + 2);
        add_f32(specs, prefix + "ffn_up.weight", {hidden, ffn}, 11, seed + 3);
        add_f32(specs, prefix + "ffn_down.weight", {ffn, hidden}, 13, seed + 4);
    };

    add_common(0, 0);
    add(specs, "blk.0.attn_qkv.weight", {hidden, conv_channels}, 2,
        q4_0_data(hidden * conv_channels));
    add_f32(specs, "blk.0.attn_gate.weight", {hidden, inner}, 9, 0);
    add_f32(specs, "blk.0.ssm_conv1d.weight", {conv_kernel, conv_channels}, 3, 1);
    add_f32(specs, "blk.0.ssm_beta.weight", {hidden, rank}, 7, 2);
    add_f32(specs, "blk.0.ssm_alpha.weight", {hidden, rank}, 5, 3);
    add_f32(specs, "blk.0.ssm_dt.bias", {rank}, 3, 4);
    add_f32(specs, "blk.0.ssm_a", {rank}, 5, 5);
    add_f32(specs, "blk.0.ssm_norm.weight", {head_v_dim}, 7, 6);
    add_f32(specs, "blk.0.ssm_out.weight", {inner, hidden}, 11, 7);

    add_common(3, 7);
    add(specs, "blk.3.attn_q.weight", {hidden, 2 * q_dim}, 2, q4_0_data(hidden * 2 * q_dim));
    add_f32(specs, "blk.3.attn_k.weight", {hidden, kv_dim}, 5, 8);
    add_f32(specs, "blk.3.attn_v.weight", {hidden, kv_dim}, 7, 9);
    add_f32(specs, "blk.3.attn_output.weight", {q_dim, hidden}, 9, 10);
    add_f32(specs, "blk.3.attn_q_norm.weight", {head_dim}, 3, 11);
    add_f32(specs, "blk.3.attn_k_norm.weight", {head_dim}, 5, 12);
    return specs;
}

void expect_common(const std::vector<TensorSpec>& specs, std::uint32_t layer,
                   const BlockWeights& weights) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    expect_tensor(weights.attn_norm, spec_named(specs, prefix + "attn_norm.weight"));
    expect_tensor(weights.post_attention_norm,
                  spec_named(specs, prefix + "post_attention_norm.weight"));
    expect_tensor(weights.gate, spec_named(specs, prefix + "ffn_gate.weight"));
    expect_tensor(weights.up, spec_named(specs, prefix + "ffn_up.weight"));
    expect_tensor(weights.down, spec_named(specs, prefix + "ffn_down.weight"));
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
    std::vector<float> out(x.size());
    gdn_block(config, weights.gdn_view(), x.data(), 2, out.data());
    for (const float value : out) CHECK(std::isfinite(value));
}

void smoke_full_attention(const Config& config, const BlockWeights& weights) {
    std::vector<float> x = make_input(config.embedding_length);
    const int positions[2] = {0, 1};
    std::vector<float> out(x.size());
    full_attention_block(config, weights.attention_view(), x.data(), positions, 2,
                         out.data());
    for (const float value : out) CHECK(std::isfinite(value));
    swiglu_mlp_block(config, weights.mlp_view(), x.data(), 2, out.data());
    for (const float value : out) CHECK(std::isfinite(value));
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

    const std::uint32_t main_layers = config->block_count - config->nextn_predict_layers;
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
        CHECK(weights->down.size() == config->feed_forward_length * hidden);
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
        CHECK(weights->down.size() == config->feed_forward_length * hidden);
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
        const Config config = make_config();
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
