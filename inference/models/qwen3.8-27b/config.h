#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace instinct::loader {
struct GgufModel;
}

namespace instinct::models::qwen38 {
struct Config {
    std::uint32_t block_count = 0;
    std::uint32_t context_length = 0;
    std::uint32_t embedding_length = 0;
    std::uint32_t feed_forward_length = 0;
    std::uint32_t head_count = 0;
    std::uint32_t head_count_kv = 0;
    std::uint32_t key_length = 0;
    std::uint32_t value_length = 0;
    std::uint32_t rope_dimension_count = 0;
    std::vector<std::uint32_t> rope_sections;
    std::uint32_t ssm_conv_kernel = 0;
    std::uint32_t ssm_state_size = 0;
    std::uint32_t ssm_group_count = 0;
    std::uint32_t ssm_time_step_rank = 0;
    std::uint32_t ssm_inner_size = 0;
    std::uint32_t full_attention_interval = 0;
    std::uint32_t nextn_predict_layers = 0;
    std::uint32_t vocab_size = 0;
    float rms_epsilon = 0.0f;
    float rope_freq_base = 0.0f;
};

std::optional<Config> parse_config(const instinct::loader::GgufModel& model,
                                   std::string* error = nullptr);
}  // namespace instinct::models::qwen38
