#include "qwen3.8-27b/chat_template.h"

#include "loader/gguf.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using instinct::models::qwen38::ChatMessage;
using instinct::models::qwen38::ChatOptions;
using instinct::models::qwen38::ChatRole;
using instinct::models::qwen38::ChatTokens;
using instinct::models::qwen38::kImEndLiteral;
using instinct::models::qwen38::kImStartLiteral;
using instinct::models::qwen38::resolve_chat_tokens;
using instinct::models::qwen38::render_chat;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

// Reference strings from the GGUF's tokenizer.chat_template.
const std::string kXhigh =
    "Reasoning effort is set to xhigh. Please think carefully through the task, "
    "validate key assumptions, consider plausible alternatives, and prioritize "
    "correctness, consistency, and clarity in the final answer.";
const std::string kLow =
    "Reasoning effort is set to low. Keep your thinking brief and focused, "
    "moving directly to the conclusion without unnecessary elaboration.";

// Same pin as the renderer; catches a changed tokenizer.chat_template when the
// real model is available.
constexpr std::uint64_t kTemplateFnv1a64 = 0xc802de29cc4a52cdULL;
// Qwen3.5-9B's GGUF template: a different revision the renderer is not
// compiled from yet (design 22). Recognized here so the pin still fails on any
// unknown template, while a 9B real-model run can exercise the rest.
constexpr std::uint64_t kTemplate9bFnv1a64 = 0xec78de75eacfb478ULL;

void expect_render(const std::vector<ChatMessage>& messages,
                   const ChatOptions& options, const std::string& expected,
                   bool add_generation_prompt = true) {
    std::string error;
    const auto rendered =
        render_chat(messages, options, add_generation_prompt, &error);
    if (!rendered) throw std::runtime_error("render failed: " + error);
    if (!error.empty()) throw std::runtime_error("unexpected error: " + error);
    if (*rendered != expected) {
        throw std::runtime_error("unexpected render:\n" + *rendered);
    }
}

void expect_error(const std::vector<ChatMessage>& messages,
                  const ChatOptions& options, const std::string& message) {
    std::string error;
    CHECK(!render_chat(messages, options, true, &error));
    if (error != message) throw std::runtime_error("unexpected error: " + error);
    CHECK(!render_chat(messages, options, true));
}

std::uint64_t fnv1a64(std::string_view text) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const char character : text) {
        hash ^= static_cast<unsigned char>(character);
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

// A vocab with only one of the two literals must yield the sentinel pair, not
// the one id that was found: half a pair renders a turn nothing can close.
void check_half_configured_vocab() {
    for (const std::string_view present : {kImStartLiteral, kImEndLiteral}) {
        instinct::loader::GgufModel model;
        instinct::loader::GgufValue vocab;
        vocab.type = instinct::loader::GgufType::Array;
        for (const std::string_view text : {std::string_view("token"), present}) {
            instinct::loader::GgufValue element;
            element.type = instinct::loader::GgufType::String;
            element.text = std::string(text);
            vocab.array.push_back(std::move(element));
        }
        model.metadata["tokenizer.ggml.tokens"] = std::move(vocab);

        ChatTokens tokens;
        CHECK(resolve_chat_tokens(model, &tokens) == 1);
        CHECK(tokens.im_start == -1);
        CHECK(tokens.im_end == -1);
    }

    // A duplicated literal must not pass as a complete pair: the scan looks
    // for one of each, not for two matches.
    instinct::loader::GgufModel duplicated;
    instinct::loader::GgufValue vocab;
    vocab.type = instinct::loader::GgufType::Array;
    for (const std::string_view text : {std::string_view(kImStartLiteral),
                                        std::string_view(kImStartLiteral)}) {
        instinct::loader::GgufValue element;
        element.type = instinct::loader::GgufType::String;
        element.text = std::string(text);
        vocab.array.push_back(std::move(element));
    }
    duplicated.metadata["tokenizer.ggml.tokens"] = std::move(vocab);
    ChatTokens tokens;
    CHECK(resolve_chat_tokens(duplicated, &tokens) == 1);
    CHECK(tokens.im_start == -1);
    CHECK(tokens.im_end == -1);

    // A vocab with no usable array is the "no chat surface" case, not a half
    // pair; it reports the same sentinel pair.
    instinct::loader::GgufModel absent;
    CHECK(resolve_chat_tokens(absent, &tokens) == 0);
    CHECK(tokens.im_start == -1);
    CHECK(tokens.im_end == -1);
}

// The delimiters resolved from a real vocab must address the same literals the
// renderer emits; a drift here means /model would report ids for a different
// template.
void check_chat_tokens() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    if (path == nullptr) return;
    instinct::loader::GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(
        std::filesystem::path(path), &gguf_error);
    if (!gguf) throw std::runtime_error("parse_gguf: " + gguf_error.message);
    ChatTokens tokens;
    CHECK(resolve_chat_tokens(*gguf, &tokens) == 2);
    CHECK(tokens.im_start >= 0);
    CHECK(tokens.im_end >= 0);
    CHECK(tokens.im_start != tokens.im_end);
    const auto* vocab = gguf->find("tokenizer.ggml.tokens");
    CHECK(vocab != nullptr);
    CHECK(vocab->array[static_cast<std::size_t>(tokens.im_start)].text ==
          kImStartLiteral);
    CHECK(vocab->array[static_cast<std::size_t>(tokens.im_end)].text ==
          kImEndLiteral);
}

void check_template_pin() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    if (path == nullptr) return;
    instinct::loader::GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(
        std::filesystem::path(path), &gguf_error);
    if (!gguf) throw std::runtime_error("parse_gguf: " + gguf_error.message);
    const auto* value = gguf->find("tokenizer.chat_template");
    if (value == nullptr) {
        throw std::runtime_error("missing tokenizer.chat_template");
    }
    CHECK(value->type == instinct::loader::GgufType::String);
    const std::uint64_t hash = fnv1a64(value->text);
    if (hash == kTemplateFnv1a64) return;
    if (hash == kTemplate9bFnv1a64) {
        std::cout << "Qwen3.5-9B chat template recognized; renderer is still the 27B template\n";
        return;
    }
    throw std::runtime_error(
        "tokenizer.chat_template changed; recompile the renderer");
}
}  // namespace

int main() {
    try {
        check_half_configured_vocab();
        check_chat_tokens();
        const ChatOptions defaults;
        // With no system message the default xhigh instructions still form one.
        expect_render({ChatMessage{ChatRole::User, "hello", {}}}, defaults,
                      "<|im_start|>system\n" + kXhigh + "<|im_end|>\n"
                      "<|im_start|>user\nhello<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n");
        expect_render({{ChatRole::System, "be nice", {}},
                       {ChatRole::User, "hi", {}}},
                      defaults,
                      "<|im_start|>system\n" + kXhigh + "\n\nbe nice<|im_end|>\n"
                      "<|im_start|>user\nhi<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n");

        // Thinking off drops the instruction block and closes an empty <think>.
        ChatOptions no_thinking;
        no_thinking.enable_thinking = false;
        expect_render({{ChatRole::User, "hi", {}}}, no_thinking,
                      "<|im_start|>user\nhi<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\n");

        ChatOptions low;
        low.reasoning_effort = "low";
        expect_render({{ChatRole::User, "hi", {}}}, low,
                      "<|im_start|>system\n" + kLow + "<|im_end|>\n"
                      "<|im_start|>user\nhi<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n");

        // "high" is the template's alias for xhigh.
        ChatOptions high;
        high.reasoning_effort = "high";
        expect_render({{ChatRole::User, "hi", {}}}, high,
                      "<|im_start|>system\n" + kXhigh + "<|im_end|>\n"
                      "<|im_start|>user\nhi<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n");

        // Medium adds no instruction text; the user's system message remains.
        ChatOptions medium;
        medium.reasoning_effort = "medium";
        expect_render({{ChatRole::System, "sys", {}}, {ChatRole::User, "hi", {}}},
                      medium,
                      "<|im_start|>system\nsys<|im_end|>\n"
                      "<|im_start|>user\nhi<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n");

        // Assistant turns keep their reasoning by default.
        expect_render({{ChatRole::User, "q1", {}},
                       {ChatRole::Assistant, "a1", "r1"},
                       {ChatRole::User, "q2", {}}},
                      defaults,
                      "<|im_start|>system\n" + kXhigh + "<|im_end|>\n"
                      "<|im_start|>user\nq1<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\nr1\n</think>\n\na1<|im_end|>\n"
                      "<|im_start|>user\nq2<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n");

        // Without preserve_thinking only turns after the last query keep <think>.
        ChatOptions no_preserve;
        no_preserve.preserve_thinking = false;
        expect_render({{ChatRole::User, "q1", {}},
                       {ChatRole::Assistant, "a1", "r1"},
                       {ChatRole::User, "q2", {}},
                       {ChatRole::Assistant, "a2", "r2"}},
                      no_preserve,
                      "<|im_start|>system\n" + kXhigh + "<|im_end|>\n"
                      "<|im_start|>user\nq1<|im_end|>\n"
                      "<|im_start|>assistant\na1<|im_end|>\n"
                      "<|im_start|>user\nq2<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\nr2\n</think>\n\na2<|im_end|>\n",
                      false);

        // Deliberate divergence: the template's <tool_response> content
        // heuristic is not interpreted, so this is an ordinary last user turn
        // and no earlier assistant turn keeps its <think> block.
        expect_render({{ChatRole::User, "q1", {}},
                       {ChatRole::Assistant, "a1", "r1"},
                       {ChatRole::User, "q2", {}},
                       {ChatRole::Assistant, "a2", "r2"},
                       {ChatRole::User, "<tool_response>x</tool_response>", {}}},
                      no_preserve,
                      "<|im_start|>system\n" + kXhigh + "<|im_end|>\n"
                      "<|im_start|>user\nq1<|im_end|>\n"
                      "<|im_start|>assistant\na1<|im_end|>\n"
                      "<|im_start|>user\nq2<|im_end|>\n"
                      "<|im_start|>assistant\na2<|im_end|>\n"
                      "<|im_start|>user\n<tool_response>x</tool_response><|im_end|>\n",
                      false);

        // Developer and system messages merge in order; whitespace-only and
        // empty system messages are skipped but still count as the leading run.
        expect_render({{ChatRole::Developer, "dev", {}},
                       {ChatRole::System, "sys", {}},
                       {ChatRole::User, "hi", {}}},
                      defaults,
                      "<|im_start|>system\n" + kXhigh + "\n\ndev\nsys<|im_end|>\n"
                      "<|im_start|>user\nhi<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n");
        expect_render({{ChatRole::System, "  ", {}},
                       {ChatRole::System, "s", {}},
                       {ChatRole::User, "hi", {}}},
                      medium,
                      "<|im_start|>system\ns<|im_end|>\n"
                      "<|im_start|>user\nhi<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n");

        // Message content is trimmed.
        expect_render({{ChatRole::User, "  hi there \n", {}}}, no_thinking,
                      "<|im_start|>user\nhi there<|im_end|>\n", false);

        expect_error({}, defaults, "no messages provided");
        expect_error({{ChatRole::User, "hi", {}},
                      {ChatRole::System, "s", {}}},
                     defaults, "system message must be at the beginning");
        ChatOptions invalid;
        invalid.reasoning_effort = "huge";
        expect_error({{ChatRole::User, "hi", {}}}, invalid,
                     "unsupported reasoning effort: huge");

        check_template_pin();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "chat template tests passed\n";
}
