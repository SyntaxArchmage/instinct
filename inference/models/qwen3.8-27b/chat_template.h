#pragma once

#include <optional>
#include <string>
#include <vector>

namespace instinct::models::qwen38 {

// Text-only subset of the GGUF's tokenizer.chat_template for Qwen3.8. Images,
// tool calls, and tool turns are outside the 27B text MVP and rejected by the
// type: there is no role or content variant for them. The template's
// <tool_response> content heuristic is deliberately not interpreted; a user
// turn is always a user turn, so no request can change earlier turns' output.
enum class ChatRole { System, Developer, User, Assistant };

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::string content;
    // Assistant "thinking" text rendered inside <think>.
    std::string reasoning_content;
};

struct ChatOptions {
    bool enable_thinking = true;
    bool preserve_thinking = true;
    // "xhigh" (default), "medium", or "low"; only used when thinking is on.
    // "high" is accepted as an alias of "xhigh", matching the template.
    std::string reasoning_effort = "xhigh";
};

// Renders the precompiled Qwen3.8 chat template. Returns nullopt and fills
// `error` for empty conversations, system messages after the leading run, or
// invalid options. `add_generation_prompt` appends the assistant header (and
// an empty or open <think> block, depending on enable_thinking).
std::optional<std::string> render_chat(
    const std::vector<ChatMessage>& messages, const ChatOptions& options,
    bool add_generation_prompt, std::string* error = nullptr);

}  // namespace instinct::models::qwen38
