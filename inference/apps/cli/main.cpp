// Token-id CLI: prefill a prompt, then generate with the frontend loop.
// Text tokenization is not wired yet; prompt and output are token IDs.

#include "frontend/generate.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/model.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <variant>
#include <vector>

namespace {
void usage() {
    std::fprintf(
        stderr,
        "usage: instinct-cli --model <gguf> --tokens <id,id,...> [options]\n"
        "  --max-new-tokens N   default 1\n"
        "  --temperature T      default 0 (greedy)\n"
        "  --top-k K            default 0 (disabled)\n"
        "  --top-p P            default 1 (disabled)\n"
        "  --seed S             default 0\n"
        "  --eos ID             default: model EOS; -1 disables\n"
        "  --stream             print each generated token as it is sampled\n"
        "  --logits-out FILE    dump last-token logits and exit (parity mode)\n");
}

bool parse_int_prefix(const char* text, char** end, long min, long max, long* value) {
    if (text == nullptr) return false;
    errno = 0;
    char* parsed_end = nullptr;
    const long parsed = std::strtol(text, &parsed_end, 10);
    if (parsed_end == text || errno != 0 || parsed < min || parsed > max) return false;
    *end = parsed_end;
    *value = parsed;
    return true;
}

bool parse_long(const char* text, long min, long max, long* value) {
    char* end = nullptr;
    long parsed = 0;
    if (!parse_int_prefix(text, &end, min, max, &parsed) || *end != '\0') return false;
    *value = parsed;
    return true;
}

bool parse_double(const char* text, double min, double max, double* value) {
    if (text == nullptr) return false;
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(text, &end);
    if (end == text || *end != '\0' || errno != 0 || !std::isfinite(parsed) ||
        parsed < min || parsed > max) {
        return false;
    }
    *value = parsed;
    return true;
}

bool parse_unsigned(const char* text, std::uint64_t* value) {
    if (text == nullptr || *text == '-') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long parsed = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0' || errno != 0) return false;
    *value = static_cast<std::uint64_t>(parsed);
    return true;
}

// Keep this grammar in sync with benchmark/tool/llama_logits.cpp.
bool parse_tokens(const char* text, std::vector<std::int32_t>* tokens) {
    if (text == nullptr) return false;
    constexpr long kMaxToken = std::numeric_limits<std::int32_t>::max();
    const char* cursor = text;
    while (true) {
        char* end = nullptr;
        long value = 0;
        if (!parse_int_prefix(cursor, &end, 0, kMaxToken, &value)) return false;
        tokens->push_back(static_cast<std::int32_t>(value));
        if (*end == '\0') break;
        if (*end != ',') return false;
        cursor = end + 1;
        if (*cursor == '\0') return false;
    }
    return !tokens->empty();
}
}  // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    std::vector<std::int32_t> tokens;
    bool tokens_set = false;
    long max_new_tokens = 1;
    double temperature = 0.0;
    long top_k = 0;
    double top_p = 1.0;
    std::uint64_t seed = 0;
    long eos_token = -1;
    bool eos_set = false;
    bool stream = false;
    const char* logits_out = nullptr;

    for (int i = 1; i < argc; ++i) {
        const char* option = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        auto invalid = [&]() {
            std::fprintf(stderr, "error: %s requires a valid value\n", option);
            return 2;
        };

        if (std::strcmp(option, "--model") == 0) {
            model_path = value();
            if (model_path == nullptr) return invalid();
        } else if (std::strcmp(option, "--tokens") == 0) {
            tokens.clear();
            if (!parse_tokens(value(), &tokens)) return invalid();
            tokens_set = true;
        } else if (std::strcmp(option, "--max-new-tokens") == 0) {
            if (!parse_long(value(), 1, 1 << 20, &max_new_tokens)) return invalid();
        } else if (std::strcmp(option, "--temperature") == 0) {
            if (!parse_double(value(), 0.0, 1e6, &temperature)) return invalid();
        } else if (std::strcmp(option, "--top-k") == 0) {
            if (!parse_long(value(), 0, 1 << 20, &top_k)) return invalid();
        } else if (std::strcmp(option, "--top-p") == 0) {
            if (!parse_double(value(), 0.0, 1.0, &top_p) || top_p <= 0.0) return invalid();
        } else if (std::strcmp(option, "--seed") == 0) {
            if (!parse_unsigned(value(), &seed)) return invalid();
        } else if (std::strcmp(option, "--eos") == 0) {
            constexpr long kMaxToken = std::numeric_limits<std::int32_t>::max();
            if (!parse_long(value(), -1, kMaxToken, &eos_token)) return invalid();
            eos_set = true;
        } else if (std::strcmp(option, "--stream") == 0) {
            stream = true;
        } else if (std::strcmp(option, "--logits-out") == 0) {
            logits_out = value();
            if (logits_out == nullptr) return invalid();
        } else if (std::strcmp(option, "--help") == 0 || std::strcmp(option, "-h") == 0) {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown option: %s\n", option);
            usage();
            return 2;
        }
    }

    if (model_path == nullptr || !tokens_set) {
        usage();
        return 2;
    }

    try {
        const std::filesystem::path path(model_path);
        instinct::loader::GgufError gguf_error;
        const auto gguf = instinct::loader::parse_gguf(path, &gguf_error);
        if (!gguf) {
            std::fprintf(stderr, "gguf: %s\n", gguf_error.message.c_str());
            return 1;
        }
        instinct::loader::MappedFile file(path);
        std::string error;
        auto model = instinct::models::qwen38::Model::load(*gguf, file, &error);
        if (!model) {
            std::fprintf(stderr, "model: %s\n", error.c_str());
            return 1;
        }

        if (logits_out != nullptr) {
            std::vector<float> logits(model->config().vocab_size);
            if (!model->forward(tokens.data(), static_cast<int>(tokens.size()), logits.data(),
                                &error)) {
                std::fprintf(stderr, "forward: %s\n", error.c_str());
                return 1;
            }
            std::ofstream output(logits_out, std::ios::binary | std::ios::trunc);
            output.write(reinterpret_cast<const char*>(logits.data()),
                         static_cast<std::streamsize>(logits.size()) * sizeof(float));
            output.close();
            if (!output) {
                std::fprintf(stderr, "error: cannot write %s\n", logits_out);
                return 1;
            }
            std::printf("logits: %zu floats -> %s\n", logits.size(), logits_out);
            return 0;
        }

        if (!eos_set) {
            const auto* value = gguf->find("tokenizer.ggml.eos_token_id");
            if (value != nullptr && value->type == instinct::loader::GgufType::U32) {
                const auto id = std::get<std::uint64_t>(value->scalar);
                if (id <= static_cast<std::uint64_t>(
                              std::numeric_limits<std::int32_t>::max())) {
                    eos_token = static_cast<std::int32_t>(id);
                }
            }
        }

        const instinct::frontend::GenerateRequest request{
            tokens.data(), static_cast<int>(tokens.size()), static_cast<int>(max_new_tokens),
            static_cast<std::int32_t>(eos_token),
            {static_cast<float>(temperature), static_cast<int>(top_k),
             static_cast<float>(top_p), seed}};
        const auto print_step = [](const instinct::frontend::StepResult& step) {
            std::printf("stream: %d %.6f%s\n", step.token, step.logprob,
                        step.done ? " done" : "");
            std::fflush(stdout);
            return true;
        };
        const auto result =
            stream ? instinct::frontend::generate_stream(*model, request, print_step, &error)
                   : instinct::frontend::generate(*model, request, &error);
        if (!result) {
            std::fprintf(stderr, "generate: %s\n", error.c_str());
            return 1;
        }

        std::printf("prompt:");
        for (const std::int32_t token : tokens) std::printf(" %d", token);
        std::printf("\ntokens:");
        for (const std::int32_t token : result->tokens) std::printf(" %d", token);
        std::printf("\nlogprobs:");
        for (const float logprob : result->logprobs) std::printf(" %.6f", logprob);
        const char* finish = "unknown";
        switch (result->finish_reason) {
            case instinct::frontend::FinishReason::Eos: finish = "eos"; break;
            case instinct::frontend::FinishReason::MaxTokens: finish = "max_tokens"; break;
            case instinct::frontend::FinishReason::Cancelled: finish = "cancelled"; break;
            case instinct::frontend::FinishReason::None: break;
        }
        std::printf("\nfinish: %s\n", finish);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return 0;
}
