#pragma once

#include "gguf_fixture.h"
#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/weights.h"
#include "loader/gguf.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace instinct::test {
inline instinct::models::qwen38::Config tiny_config() {
    instinct::models::qwen38::Config config;
    config.block_count = 5;
    config.context_length = 256;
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
    config.vocab_size = 64;
    config.rms_epsilon = 1e-6f;
    config.rope_freq_base = 10000.0f;
    return config;
}

inline void add_layer(std::vector<TensorSpec>& specs,
                      const instinct::models::qwen38::Config& config, std::uint32_t layer,
                      int seed) {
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
    const std::string prefix = "blk." + std::to_string(layer) + ".";

    add_f32(specs, prefix + "attn_norm.weight", {hidden}, 7, seed);
    add_f32(specs, prefix + "post_attention_norm.weight", {hidden}, 5, seed + 1);
    add_f32(specs, prefix + "ffn_gate.weight", {hidden, ffn}, 3, seed + 2);
    add_f32(specs, prefix + "ffn_up.weight", {hidden, ffn}, 11, seed + 3);
    add_f32(specs, prefix + "ffn_down.weight", {ffn, hidden}, 13, seed + 4);

    if (instinct::models::qwen38::is_full_attention_layer(config, layer)) {
        add(specs, prefix + "attn_q.weight", {hidden, 2 * q_dim}, 2,
            q4_0_data(hidden * 2 * q_dim));
        add_f32(specs, prefix + "attn_k.weight", {hidden, kv_dim}, 5, seed + 5);
        add_f32(specs, prefix + "attn_v.weight", {hidden, kv_dim}, 7, seed + 6);
        add_f32(specs, prefix + "attn_output.weight", {q_dim, hidden}, 9, seed + 7);
        add_f32(specs, prefix + "attn_q_norm.weight", {head_dim}, 3, seed + 8);
        add_f32(specs, prefix + "attn_k_norm.weight", {head_dim}, 5, seed + 9);
    } else {
        add(specs, prefix + "attn_qkv.weight", {hidden, conv_channels}, 2,
            q4_0_data(hidden * conv_channels));
        add_f32(specs, prefix + "attn_gate.weight", {hidden, inner}, 9, seed + 5);
        add_f32(specs, prefix + "ssm_conv1d.weight", {conv_kernel, conv_channels}, 3,
                seed + 6);
        add_f32(specs, prefix + "ssm_beta.weight", {hidden, rank}, 7, seed + 7);
        add_f32(specs, prefix + "ssm_alpha.weight", {hidden, rank}, 5, seed + 8);
        add_f32(specs, prefix + "ssm_dt.bias", {rank}, 3, seed + 9);
        add_f32(specs, prefix + "ssm_a", {rank}, 5, seed + 10);
        add_f32(specs, prefix + "ssm_norm.weight", {head_v_dim}, 7, seed + 11);
        add_f32(specs, prefix + "ssm_out.weight", {inner, hidden}, 11, seed + 12);
    }
}

inline void add_model_tensors(std::vector<TensorSpec>& specs,
                              const instinct::models::qwen38::Config& config) {
    const std::uint64_t hidden = config.embedding_length;
    const std::uint64_t vocab = config.vocab_size;
    add(specs, "token_embd.weight", {hidden, vocab}, 2, q4_0_data(hidden * vocab));
    add_f32(specs, "output_norm.weight", {hidden}, 7, 3);
    add(specs, "output.weight", {hidden, vocab}, 2, q4_0_data(hidden * vocab));
}

inline std::vector<TensorSpec> tiny_model_specs(
    const instinct::models::qwen38::Config& config) {
    std::vector<TensorSpec> specs;
    add_model_tensors(specs, config);
    const std::uint32_t main_layers = instinct::models::qwen38::main_layer_count(config);
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        add_layer(specs, config, layer, static_cast<int>(layer) * 13);
    }
    return specs;
}

inline void add_key(Metadata& metadata, std::string_view name,
                    instinct::loader::GgufType type) {
    str(metadata.bytes, name);
    u32(metadata.bytes, static_cast<std::uint32_t>(type));
    ++metadata.count;
}

inline Metadata qwen38_metadata(const instinct::models::qwen38::Config& config) {
    using instinct::loader::GgufType;
    Metadata metadata;
    add_key(metadata, "general.architecture", GgufType::String);
    str(metadata.bytes, "qwen35");

    auto add_u32 = [&](const char* name, std::uint32_t value) {
        add_key(metadata, name, GgufType::U32);
        u32(metadata.bytes, value);
    };
    auto add_f32 = [&](const char* name, float value) {
        add_key(metadata, name, GgufType::F32);
        f32(metadata.bytes, value);
    };

    add_u32("qwen35.block_count", config.block_count);
    add_u32("qwen35.context_length", config.context_length);
    add_u32("qwen35.embedding_length", config.embedding_length);
    add_u32("qwen35.feed_forward_length", config.feed_forward_length);
    add_u32("qwen35.attention.head_count", config.head_count);
    add_u32("qwen35.attention.head_count_kv", config.head_count_kv);
    add_u32("qwen35.attention.key_length", config.key_length);
    add_u32("qwen35.attention.value_length", config.value_length);
    add_u32("qwen35.rope.dimension_count", config.rope_dimension_count);
    add_u32("qwen35.ssm.conv_kernel", config.ssm_conv_kernel);
    add_u32("qwen35.ssm.state_size", config.ssm_state_size);
    add_u32("qwen35.ssm.group_count", config.ssm_group_count);
    add_u32("qwen35.ssm.time_step_rank", config.ssm_time_step_rank);
    add_u32("qwen35.ssm.inner_size", config.ssm_inner_size);
    add_u32("qwen35.full_attention_interval", config.full_attention_interval);
    add_u32("qwen35.nextn_predict_layers", config.nextn_predict_layers);
    add_f32("qwen35.attention.layer_norm_rms_epsilon", config.rms_epsilon);
    add_f32("qwen35.rope.freq_base", config.rope_freq_base);

    add_key(metadata, "tokenizer.ggml.tokens", GgufType::Array);
    u32(metadata.bytes, static_cast<std::uint32_t>(GgufType::String));
    u64(metadata.bytes, config.vocab_size);
    for (std::uint32_t token = 0; token < config.vocab_size; ++token) {
        str(metadata.bytes, "token_" + std::to_string(token));
    }
    return metadata;
}
}  // namespace instinct::test
