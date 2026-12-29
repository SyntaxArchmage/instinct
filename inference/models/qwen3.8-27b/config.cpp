#include "qwen3.8-27b/config.h"

#include "error.h"
#include "loader/gguf.h"

#include <utility>

namespace instinct::models::qwen38 {
namespace {
using detail::fail;
using instinct::loader::GgufModel;
using instinct::loader::GgufType;
using instinct::loader::GgufValue;

// Reads a u32 shape. `positive` is the rule for every field but
// `nextn_predict_layers`, where zero is a legal "no MTP head" and not a
// broken shape. `optional` makes an absent key read as zero: llama.cpp's
// qwen35 loader treats nextn_predict_layers as optional, and models without an
// MTP head (Qwen3.5-9B) omit it.
bool read_u32_value(const GgufModel& model, const char* key,
                    std::uint32_t& field, bool positive, bool optional,
                    std::string* error) {
    const GgufValue* value = model.find(key);
    if (value == nullptr) {
        if (optional) {
            field = 0;
            return true;
        }
        return fail(error, std::string("missing ") + key);
    }
    if (value->type != GgufType::U32) return fail(error, std::string("wrong type for ") + key);
    field = static_cast<std::uint32_t>(std::get<std::uint64_t>(value->scalar));
    if (positive && field == 0) return fail(error, std::string("non-positive ") + key);
    return true;
}

bool read_u32(const GgufModel& model, const char* key, std::uint32_t& field,
              std::string* error) {
    return read_u32_value(model, key, field, true, false, error);
}

bool read_u32_optional(const GgufModel& model, const char* key,
                       std::uint32_t& field, std::string* error) {
    return read_u32_value(model, key, field, false, true, error);
}

bool read_f32(const GgufModel& model, const char* key, float& field, std::string* error) {
    const GgufValue* value = model.find(key);
    if (value == nullptr) return fail(error, std::string("missing ") + key);
    if (value->type != GgufType::F32) return fail(error, std::string("wrong type for ") + key);
    field = static_cast<float>(std::get<double>(value->scalar));
    return true;
}
}  // namespace

std::optional<Config> parse_config(const GgufModel& model, std::string* error) {
    auto reject = [&](std::string message) -> std::optional<Config> {
        fail(error, std::move(message));
        return std::nullopt;
    };
    const GgufValue* architecture = model.find("general.architecture");
    if (architecture == nullptr) return reject("missing general.architecture");
    if (architecture->type != GgufType::String) {
        return reject("general.architecture is not a string");
    }
    if (architecture->text != "qwen35") {
        return reject("unsupported architecture: " + architecture->text);
    }

    Config config;
    if (!read_u32(model, "qwen35.block_count", config.block_count, error) ||
        !read_u32(model, "qwen35.context_length", config.context_length, error) ||
        !read_u32(model, "qwen35.embedding_length", config.embedding_length, error) ||
        !read_u32(model, "qwen35.feed_forward_length", config.feed_forward_length, error) ||
        !read_u32(model, "qwen35.attention.head_count", config.head_count, error) ||
        !read_u32(model, "qwen35.attention.head_count_kv", config.head_count_kv, error) ||
        !read_u32(model, "qwen35.attention.key_length", config.key_length, error) ||
        !read_u32(model, "qwen35.attention.value_length", config.value_length, error) ||
        !read_u32(model, "qwen35.rope.dimension_count", config.rope_dimension_count, error) ||
        !read_u32(model, "qwen35.ssm.conv_kernel", config.ssm_conv_kernel, error) ||
        !read_u32(model, "qwen35.ssm.state_size", config.ssm_state_size, error) ||
        !read_u32(model, "qwen35.ssm.group_count", config.ssm_group_count, error) ||
        !read_u32(model, "qwen35.ssm.time_step_rank", config.ssm_time_step_rank, error) ||
        !read_u32(model, "qwen35.ssm.inner_size", config.ssm_inner_size, error) ||
        !read_u32(model, "qwen35.full_attention_interval", config.full_attention_interval,
                  error) ||
        !read_u32_optional(model, "qwen35.nextn_predict_layers",
                           config.nextn_predict_layers, error) ||
        !read_f32(model, "qwen35.attention.layer_norm_rms_epsilon", config.rms_epsilon,
                  error) ||
        !read_f32(model, "qwen35.rope.freq_base", config.rope_freq_base, error)) {
        return std::nullopt;
    }

    if (const GgufValue* sections = model.find("qwen35.rope.dimension_sections")) {
        if (sections->type != GgufType::Array) {
            return reject("qwen35.rope.dimension_sections is not an array");
        }
        config.rope_sections.reserve(sections->array.size());
        for (const GgufValue& section : sections->array) {
            if (section.type != GgufType::I32) {
                return reject("qwen35.rope.dimension_sections is not int32");
            }
            config.rope_sections.push_back(
                static_cast<std::uint32_t>(std::get<std::int64_t>(section.scalar)));
        }
    }

    const GgufValue* tokens = model.find("tokenizer.ggml.tokens");
    if (tokens == nullptr) return reject("missing tokenizer.ggml.tokens");
    if (tokens->type != GgufType::Array) return reject("tokenizer.ggml.tokens is not an array");
    if (tokens->array.empty()) return reject("empty tokenizer.ggml.tokens");
    if (tokens->array.front().type != GgufType::String) {
        return reject("tokenizer.ggml.tokens is not an array of strings");
    }
    config.vocab_size = static_cast<std::uint32_t>(tokens->array.size());
    return config;
}
}  // namespace instinct::models::qwen38
