#include "qwen3.8-27b/chat_template.h"

#include "error.h"
#include "loader/gguf.h"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace instinct::models::qwen38 {
namespace {
using detail::reject;

// Verbatim strings from the hot model's GGUF tokenizer.chat_template. The
// FNV-1a digest pins the template revision the renderer was compiled from;
// test_qwen38_chat_template verifies it whenever INSTINCT_TEST_MODEL is set.
constexpr std::uint64_t kTemplateFnv1a64 = 0xc802de29cc4a52cdULL;

constexpr std::string_view kXhighInstructions =
    "Reasoning effort is set to xhigh. Please think carefully through the task, "
    "validate key assumptions, consider plausible alternatives, and prioritize "
    "correctness, consistency, and clarity in the final answer.";
constexpr std::string_view kLowInstructions =
    "Reasoning effort is set to low. Keep your thinking brief and focused, "
    "moving directly to the conclusion without unnecessary elaboration.";

bool is_system_role(ChatRole role) {
    return role == ChatRole::System || role == ChatRole::Developer;
}

std::string_view trim(std::string_view text) {
    const auto is_space = [](char character) {
        return std::isspace(static_cast<unsigned char>(character)) != 0;
    };
    while (!text.empty() && is_space(text.front())) text.remove_prefix(1);
    while (!text.empty() && is_space(text.back())) text.remove_suffix(1);
    return text;
}

// Empty string means "no instruction block" (thinking off or medium effort).
std::optional<std::string_view> reasoning_instructions(
    const ChatOptions& options, std::string* error) {
    if (!options.enable_thinking) return std::string_view();
    const std::string& effort = options.reasoning_effort;
    if (effort == "xhigh" || effort == "high") return kXhighInstructions;
    if (effort == "medium") return std::string_view();
    if (effort == "low") return kLowInstructions;
    return reject(error, "unsupported reasoning effort: " + options.reasoning_effort);
}

// Assistant turns after the last user turn keep their <think> block when
// preserve_thinking is false. With no user turn the last message wins, matching
// the template's initial last_query_index.
std::size_t last_user_index(const std::vector<ChatMessage>& messages) {
    for (std::size_t index = messages.size(); index-- > 0;) {
        if (messages[index].role == ChatRole::User) return index;
    }
    return messages.size() - 1;
}
}  // namespace

std::optional<std::string> render_chat(
    const std::vector<ChatMessage>& messages, const ChatOptions& options,
    bool add_generation_prompt, std::string* error) {
    if (messages.empty()) return reject(error, "no messages provided");
    const auto instructions = reasoning_instructions(options, error);
    if (!instructions) return std::nullopt;

    // Leading system/developer content merges into one system block; later
    // system messages are rejected below.
    std::size_t system_count = 0;
    std::vector<std::string_view> system_parts;
    for (const ChatMessage& message : messages) {
        if (!is_system_role(message.role)) break;
        const std::string_view content = trim(message.content);
        if (!content.empty()) system_parts.push_back(content);
        ++system_count;
    }
    std::string out;
    if (!system_parts.empty() || !instructions->empty()) {
        out += "<|im_start|>system\n";
        if (!instructions->empty()) {
            out += *instructions;
            if (!system_parts.empty()) out += "\n\n";
        }
        for (std::size_t index = 0; index < system_parts.size(); ++index) {
            if (index != 0) out += '\n';
            out += system_parts[index];
        }
        out += "<|im_end|>\n";
    }

    const std::size_t last_query =
        options.preserve_thinking ? messages.size() : last_user_index(messages);
    for (std::size_t index = system_count; index < messages.size(); ++index) {
        const ChatMessage& message = messages[index];
        const std::string_view content = trim(message.content);
        switch (message.role) {
        case ChatRole::System:
        case ChatRole::Developer:
            return reject(error, "system message must be at the beginning");
        case ChatRole::User:
            out += "<|im_start|>user\n";
            out += content;
            out += "<|im_end|>\n";
            break;
        case ChatRole::Assistant:
            out += "<|im_start|>assistant\n";
            if (options.preserve_thinking || index > last_query) {
                out += "<think>\n";
                out += trim(message.reasoning_content);
                out += "\n</think>\n\n";
            }
            out += content;
            out += "<|im_end|>\n";
            break;
        }
    }

    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        out += options.enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n";
    }
    return out;
}

int resolve_chat_tokens(const instinct::loader::GgufModel& model,
                        ChatTokens* tokens) {
    const auto* vocab = model.find("tokenizer.ggml.tokens");
    std::int32_t start = -1;
    std::int32_t end = -1;
    if (vocab != nullptr && vocab->type == instinct::loader::GgufType::Array) {
        // Stops at the first occurrence of each literal, so a duplicated
        // literal early in the vocab cannot hide the other one behind it.
        for (std::size_t index = 0;
             index < vocab->array.size() && (start < 0 || end < 0); ++index) {
            const std::string& text = vocab->array[index].text;
            if (start < 0 && text == kImStartLiteral) {
                start = static_cast<std::int32_t>(index);
            } else if (end < 0 && text == kImEndLiteral) {
                end = static_cast<std::int32_t>(index);
            }
        }
    }
    // The pair is reported whole or not at all: one delimiter can render a
    // chat request but cannot end the turn it opens, so a client given the
    // single id it found would send a request the renderer never produces.
    const int found = (start >= 0 ? 1 : 0) + (end >= 0 ? 1 : 0);
    tokens->im_start = found == 2 ? start : -1;
    tokens->im_end = found == 2 ? end : -1;
    return found;
}

}  // namespace instinct::models::qwen38
