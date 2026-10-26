// llama.cpp last-token logits dumper for end-to-end parity.
//
//   llama-logits --model <gguf> --tokens <id,id,...> --out <raw.f32>
//
// The same token IDs are fed to the engine's `instinct-cli --logits-out`; the
// raw files are compared with `benchmark-tool compare`.

#include "llama.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

namespace {
void usage() {
    std::fprintf(stderr,
                 "usage: llama-logits --model <gguf> --tokens <id,id,...> --out <raw.f32>\n");
}

// Keep this grammar in sync with inference/apps/cli/main.cpp --tokens.
bool parse_tokens(const char* text, std::vector<llama_token>* tokens) {
    if (text == nullptr) return false;
    constexpr long kMaxToken = std::numeric_limits<llama_token>::max();
    const char* cursor = text;
    while (true) {
        errno = 0;
        char* end = nullptr;
        const long value = std::strtol(cursor, &end, 10);
        if (end == cursor || errno != 0 || value < 0 || value > kMaxToken) return false;
        tokens->push_back(static_cast<llama_token>(value));
        if (*end == '\0') break;
        if (*end != ',') return false;
        cursor = end + 1;
        if (*cursor == '\0') return false;
    }
    return !tokens->empty();
}

struct Backend {
    Backend() {
        llama_backend_init();
        llama_log_set([](enum ggml_log_level, const char*, void*) {}, nullptr);
    }
    ~Backend() { llama_backend_free(); }
};

struct ModelDeleter {
    void operator()(llama_model* model) const { llama_model_free(model); }
};
struct ContextDeleter {
    void operator()(llama_context* context) const { llama_free(context); }
};
}  // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* token_text = nullptr;
    const char* output_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        const char* option = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (std::strcmp(option, "--model") == 0) {
            model_path = value();
        } else if (std::strcmp(option, "--tokens") == 0) {
            token_text = value();
        } else if (std::strcmp(option, "--out") == 0) {
            output_path = value();
        } else if (std::strcmp(option, "--help") == 0 || std::strcmp(option, "-h") == 0) {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown option: %s\n", option);
            usage();
            return 2;
        }
    }

    std::vector<llama_token> tokens;
    if (model_path == nullptr || output_path == nullptr || !parse_tokens(token_text, &tokens)) {
        usage();
        return 2;
    }

    try {
        Backend backend;
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        std::unique_ptr<llama_model, ModelDeleter> model(
            llama_model_load_from_file(model_path, model_params));
        if (!model) {
            std::fprintf(stderr, "error: cannot load model %s\n", model_path);
            return 1;
        }

        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = static_cast<std::uint32_t>(tokens.size());
        context_params.n_batch = static_cast<std::uint32_t>(tokens.size());
        const unsigned hardware = std::thread::hardware_concurrency();
        const int threads = hardware > 0 ? static_cast<int>(hardware) : 1;
        context_params.n_threads = threads;
        context_params.n_threads_batch = threads;
        context_params.type_k = GGML_TYPE_F32;
        context_params.type_v = GGML_TYPE_F32;
        context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        std::unique_ptr<llama_context, ContextDeleter> context(
            llama_init_from_model(model.get(), context_params));
        if (!context) {
            std::fprintf(stderr, "error: cannot create llama context\n");
            return 1;
        }

        llama_batch batch =
            llama_batch_get_one(tokens.data(), static_cast<std::int32_t>(tokens.size()));
        const int32_t status = llama_decode(context.get(), batch);
        if (status != 0) {
            std::fprintf(stderr, "error: llama_decode failed: %d\n", status);
            return 1;
        }

        const float* logits = llama_get_logits_ith(context.get(), -1);
        const int32_t vocab =
            llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        if (logits == nullptr || vocab <= 0) {
            std::fprintf(stderr, "error: llama logits unavailable\n");
            return 1;
        }

        std::ofstream output(output_path, std::ios::binary | std::ios::trunc);
        output.write(reinterpret_cast<const char*>(logits),
                     static_cast<std::streamsize>(vocab) * sizeof(float));
        output.close();
        if (!output) {
            std::fprintf(stderr, "error: cannot write %s\n", output_path);
            return 1;
        }
        std::printf("logits: %d floats -> %s\n", vocab, output_path);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return 0;
}
