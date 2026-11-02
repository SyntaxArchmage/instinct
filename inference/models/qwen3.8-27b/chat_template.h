#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace instinct::loader {
struct GgufModel;
}

namespace instinct::models::qwen38 {

// The turn delimiters the template is compiled around, resolved from a vocab by
// exact token text. One value so a half-configured pair cannot exist.
struct ChatTokens {
    std::int32_t im_start = -1;
    std::int32_t im_end = -1;
};

// The literals this renderer emits; the vocab lookup uses the same text so a
// template edit and /model cannot disagree.
inline constexpr std::string_view kImStartLiteral = "<|im_start|>";
inline constexpr std::string_view kImEndLiteral = "<|im_end|>";

// Resolves both delimiters in one pass over the model's GGUF vocab. The pair
// is all-or-nothing: when only one literal is present the struct keeps the
// sentinel pair and the return value says how many were found, so a caller can
// warn about a half-configured vocab without ever publishing half a pair.
int resolve_chat_tokens(const instinct::loader::GgufModel& model,
                        ChatTokens* tokens);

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
