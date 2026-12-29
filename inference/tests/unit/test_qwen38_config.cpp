#include "qwen3.8-27b/config.h"

#include "loader/gguf.h"

#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using instinct::loader::GgufModel;
using instinct::loader::GgufType;
using instinct::loader::GgufValue;
using instinct::models::qwen38::parse_config;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

GgufValue string_value(std::string text) {
    GgufValue value;
    value.type = GgufType::String;
    value.text = std::move(text);
    return value;
}
GgufValue u32_value(std::uint32_t number) {
    GgufValue value;
    value.type = GgufType::U32;
    value.scalar = static_cast<std::uint64_t>(number);
    return value;
}
GgufValue f32_value(float number) {
    GgufValue value;
    value.type = GgufType::F32;
    value.scalar = static_cast<double>(number);
    return value;
}
GgufValue i32_array(std::initializer_list<std::int32_t> numbers) {
    GgufValue value;
    value.type = GgufType::Array;
    for (const std::int32_t number : numbers) {
        GgufValue element;
        element.type = GgufType::I32;
        element.scalar = static_cast<std::int64_t>(number);
        value.array.push_back(std::move(element));
    }
    return value;
}
GgufValue u32_array(std::initializer_list<std::uint32_t> numbers) {
    GgufValue value;
    value.type = GgufType::Array;
    for (const std::uint32_t number : numbers) {
        value.array.push_back(u32_value(number));
    }
    return value;
}
GgufValue string_array(std::size_t count) {
    GgufValue value;
    value.type = GgufType::Array;
    value.array.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        value.array.push_back(string_value("token" + std::to_string(i)));
    }
    return value;
}
GgufModel make_model() {
    GgufModel model;
    auto& metadata = model.metadata;
    metadata["general.architecture"] = string_value("qwen35");
    metadata["qwen35.block_count"] = u32_value(3);
    metadata["qwen35.context_length"] = u32_value(100);
    metadata["qwen35.embedding_length"] = u32_value(11);
    metadata["qwen35.feed_forward_length"] = u32_value(12);
    metadata["qwen35.attention.head_count"] = u32_value(13);
    metadata["qwen35.attention.head_count_kv"] = u32_value(14);
    metadata["qwen35.attention.key_length"] = u32_value(15);
    metadata["qwen35.attention.value_length"] = u32_value(16);
    metadata["qwen35.attention.layer_norm_rms_epsilon"] = f32_value(1.5e-5f);
    metadata["qwen35.rope.freq_base"] = f32_value(5.0e6f);
    metadata["qwen35.rope.dimension_count"] = u32_value(17);
    metadata["qwen35.rope.dimension_sections"] = i32_array({1, 2, 3, 0});
    metadata["qwen35.ssm.conv_kernel"] = u32_value(18);
    metadata["qwen35.ssm.state_size"] = u32_value(19);
    metadata["qwen35.ssm.group_count"] = u32_value(20);
    metadata["qwen35.ssm.time_step_rank"] = u32_value(21);
    metadata["qwen35.ssm.inner_size"] = u32_value(22);
    metadata["qwen35.full_attention_interval"] = u32_value(23);
    metadata["qwen35.nextn_predict_layers"] = u32_value(24);
    metadata["tokenizer.ggml.tokens"] = string_array(4);
    return model;
}

void expect_error(const GgufModel& model, std::string_view message) {
    std::string error;
    CHECK(!parse_config(model, &error));
    CHECK(error == message);
}
void expect_metadata_error(const char* key, GgufValue value, std::string_view message) {
    GgufModel model = make_model();
    model.metadata[key] = std::move(value);
    expect_error(model, message);
}
void expect_missing(const char* key, std::string_view message) {
    GgufModel model = make_model();
    model.metadata.erase(key);
    expect_error(model, message);
}
}  // namespace

int main() {
    try {
        const auto config = parse_config(make_model(), nullptr);
        CHECK(config.has_value());
        CHECK(config->block_count == 3);
        CHECK(config->context_length == 100);
        CHECK(config->embedding_length == 11);
        CHECK(config->feed_forward_length == 12);
        CHECK(config->head_count == 13);
        CHECK(config->head_count_kv == 14);
        CHECK(config->key_length == 15);
        CHECK(config->value_length == 16);
        CHECK(config->rope_dimension_count == 17);
        CHECK((config->rope_sections == std::vector<std::uint32_t>{1, 2, 3, 0}));
        CHECK(config->ssm_conv_kernel == 18);
        CHECK(config->ssm_state_size == 19);
        CHECK(config->ssm_group_count == 20);
        CHECK(config->ssm_time_step_rank == 21);
        CHECK(config->ssm_inner_size == 22);
        CHECK(config->full_attention_interval == 23);
        CHECK(config->nextn_predict_layers == 24);
        CHECK(config->vocab_size == 4);
        CHECK(config->rms_epsilon == 1.5e-5f);
        CHECK(config->rope_freq_base == 5.0e6f);

        // rope.dimension_sections is optional.
        GgufModel optional_sections = make_model();
        optional_sections.metadata.erase("qwen35.rope.dimension_sections");
        const auto without_sections = parse_config(optional_sections, nullptr);
        CHECK(without_sections.has_value() && without_sections->rope_sections.empty());

        expect_metadata_error("general.architecture", string_value("llama"),
                              "unsupported architecture: llama");
        expect_missing("general.architecture", "missing general.architecture");
        expect_metadata_error("general.architecture", u32_value(1),
                              "general.architecture is not a string");

        const std::string u32_keys[] = {
            "qwen35.block_count",
            "qwen35.context_length",
            "qwen35.embedding_length",
            "qwen35.feed_forward_length",
            "qwen35.attention.head_count",
            "qwen35.attention.head_count_kv",
            "qwen35.attention.key_length",
            "qwen35.attention.value_length",
            "qwen35.rope.dimension_count",
            "qwen35.ssm.conv_kernel",
            "qwen35.ssm.state_size",
            "qwen35.ssm.group_count",
            "qwen35.ssm.time_step_rank",
            "qwen35.ssm.inner_size",
            "qwen35.full_attention_interval",
        };
        for (const std::string& key : u32_keys) {
            expect_missing(key.c_str(), "missing " + key);
            expect_metadata_error(key.c_str(), f32_value(1.0f), "wrong type for " + key);
            expect_metadata_error(key.c_str(), u32_value(0), "non-positive " + key);
        }

        // Zero MTP layers is a legal checkpoint: a model without a draft head
        // is served, just not speculatively. An absent key means zero (the
        // Qwen3.5-9B GGUF omits it); a present key still needs its type.
        expect_metadata_error("qwen35.nextn_predict_layers", f32_value(1.0f),
                              "wrong type for qwen35.nextn_predict_layers");
        GgufModel missing_mtp = make_model();
        missing_mtp.metadata.erase("qwen35.nextn_predict_layers");
        const auto absent_mtp = parse_config(missing_mtp, nullptr);
        CHECK(absent_mtp.has_value());
        CHECK(absent_mtp->nextn_predict_layers == 0);
        GgufModel without_mtp = make_model();
        without_mtp.metadata["qwen35.nextn_predict_layers"] = u32_value(0);
        const auto no_mtp = parse_config(without_mtp, nullptr);
        CHECK(no_mtp.has_value());
        CHECK(no_mtp->nextn_predict_layers == 0);

        const std::string f32_keys[] = {
            "qwen35.attention.layer_norm_rms_epsilon",
            "qwen35.rope.freq_base",
        };
        for (const std::string& key : f32_keys) {
            expect_missing(key.c_str(), "missing " + key);
            expect_metadata_error(key.c_str(), u32_value(1), "wrong type for " + key);
        }

        expect_metadata_error("qwen35.rope.dimension_sections", u32_value(1),
                              "qwen35.rope.dimension_sections is not an array");
        expect_metadata_error("qwen35.rope.dimension_sections", u32_array({1, 2}),
                              "qwen35.rope.dimension_sections is not int32");

        expect_missing("tokenizer.ggml.tokens", "missing tokenizer.ggml.tokens");
        expect_metadata_error("tokenizer.ggml.tokens", u32_value(1),
                              "tokenizer.ggml.tokens is not an array");
        expect_metadata_error("tokenizer.ggml.tokens", string_array(0),
                              "empty tokenizer.ggml.tokens");
        expect_metadata_error("tokenizer.ggml.tokens", u32_array({1, 2}),
                              "tokenizer.ggml.tokens is not an array of strings");

        // Rejections must be visible in the return value even without an error sink.
        GgufModel no_error_sink = make_model();
        no_error_sink.metadata.erase("qwen35.block_count");
        CHECK(!parse_config(no_error_sink, nullptr));
        CHECK(!parse_config(no_error_sink));
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "model config tests passed\n";
}
