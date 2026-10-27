// llama.cpp reference dumper for end-to-end parity.
//
//   llama-logits --model <gguf> --tokens <id,id,...> [--out <raw.f32>]
//       [--gen-tokens N --gen-out <raw.i32>]
//       [--penalty-last-n N] [--penalty-repeat V] [--penalty-freq V]
//       [--penalty-present V]
//
// The same token IDs are fed to the engine's `instinct-cli --logits-out`; the
// raw files are compared with `benchmark-tool compare`. With --gen-tokens the
// reference keeps decoding greedily for N tokens (stopping at EOS) and dumps
// the sampled IDs, so the engine's greedy generation can be compared token by
// token with `benchmark-tool tokens`.

#include "llama.h"

#include <cerrno>
#include <cmath>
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
                 "usage: llama-logits --model <gguf> --tokens <id,id,...> [--out <raw.f32>]\n"
                 "       [--gen-tokens N --gen-out <raw.i32>]\n"
                 "       [--penalty-last-n N] [--penalty-repeat V] [--penalty-freq V]\n"
                 "       [--penalty-present V]\n"
                 "at least one of --out / --gen-out is required\n");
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
struct SamplerDeleter {
    void operator()(llama_sampler* sampler) const { llama_sampler_free(sampler); }
};

// Same bool + out-param shape as parse_tokens and frontend/parse.h.
bool parse_long_option(const char* text, long min, long max, long* out) {
    if (text == nullptr) return false;
    char* end = nullptr;
    errno = 0;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || errno != 0 || value < min || value > max) {
        return false;
    }
    *out = value;
    return true;
}

bool parse_float_option(const char* text, double min, double max, float* out) {
    if (text == nullptr) return false;
    char* end = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !std::isfinite(value) || value < min ||
        value > max) {
        return false;
    }
    *out = static_cast<float>(value);
    return true;
}

bool write_raw(const char* path, const void* data, std::size_t bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(static_cast<const char*>(data),
                 static_cast<std::streamsize>(bytes));
    output.close();
    if (!output) std::fprintf(stderr, "error: cannot write %s\n", path);
    return static_cast<bool>(output);
}

struct Penalties {
    std::int32_t last_n = 0;
    float repeat = 1.0f;
    float freq = 0.0f;
    float present = 0.0f;
    bool enabled() const { return last_n > 0; }
};

// Penalties then greedy, matching llama.cpp's own chain order for the
// deterministic case. The prompt occupies the penalty window exactly as it does
// in llama.cpp's server (`common_sampler_accept(..., is_generated=false)`).
bool dump_generation(llama_context* context, const llama_model* model, int32_t vocab,
                     long gen_tokens, const Penalties& penalties,
                     const std::vector<llama_token>& prompt, const char* path) {
    const llama_token eos = llama_vocab_eos(llama_model_get_vocab(model));
    std::unique_ptr<llama_sampler, SamplerDeleter> sampler(
        llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!sampler) {
        std::fprintf(stderr, "error: cannot create sampler chain\n");
        return false;
    }
    if (penalties.enabled()) {
        llama_sampler_chain_add(sampler.get(),
                                llama_sampler_init_penalties(vocab, penalties.last_n,
                                                             penalties.repeat, penalties.freq,
                                                             penalties.present));
        for (const llama_token token : prompt) {
            llama_sampler_accept(sampler.get(), token);
        }
    }
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    std::vector<llama_token> sampled;
    sampled.reserve(static_cast<std::size_t>(gen_tokens));
    while (true) {
        const llama_token next = llama_sampler_sample(sampler.get(), context, -1);
        sampled.push_back(next);
        if (next == eos || sampled.size() == static_cast<std::size_t>(gen_tokens)) break;
        if (llama_decode(context, llama_batch_get_one(&sampled.back(), 1)) != 0) {
            std::fprintf(stderr, "error: llama_decode failed during generation\n");
            return false;
        }
    }
    if (!write_raw(path, sampled.data(), sampled.size() * sizeof(llama_token))) {
        return false;
    }
    std::printf("generated: %zu tokens -> %s\n", sampled.size(), path);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* token_text = nullptr;
    const char* output_path = nullptr;
    const char* gen_output_path = nullptr;
    long gen_tokens = 0;
    Penalties penalties;
    for (int i = 1; i < argc; ++i) {
        const char* option = argv[i];
        auto value = [&]() -> const char* { return i + 1 < argc ? argv[++i] : nullptr; };
        if (std::strcmp(option, "--model") == 0) {
            model_path = value();
        } else if (std::strcmp(option, "--tokens") == 0) {
            token_text = value();
        } else if (std::strcmp(option, "--out") == 0) {
            output_path = value();
        } else if (std::strcmp(option, "--gen-tokens") == 0) {
            if (!parse_long_option(value(), 1, 1 << 20, &gen_tokens)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--gen-out") == 0) {
            gen_output_path = value();
            if (gen_output_path == nullptr) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--penalty-last-n") == 0) {
            long parsed = 0;
            if (!parse_long_option(value(), 0, 1 << 20, &parsed)) {
                usage();
                return 2;
            }
            penalties.last_n = static_cast<std::int32_t>(parsed);
        } else if (std::strcmp(option, "--penalty-repeat") == 0) {
            // Strictly positive; 1 disables the repeat term.
            if (!parse_float_option(value(), 1e-6, 1e6, &penalties.repeat)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--penalty-freq") == 0) {
            if (!parse_float_option(value(), -1e6, 1e6, &penalties.freq)) {
                usage();
                return 2;
            }
        } else if (std::strcmp(option, "--penalty-present") == 0) {
            if (!parse_float_option(value(), -1e6, 1e6, &penalties.present)) {
                usage();
                return 2;
            }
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
    if (model_path == nullptr || !parse_tokens(token_text, &tokens) ||
        (output_path == nullptr && gen_output_path == nullptr) ||
        (gen_tokens > 0) != (gen_output_path != nullptr)) {
        usage();
        return 2;
    }

    std::printf("llama_build: %s\n", INSTINCT_REF_BUILD_TYPE);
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
        // Greedy generation appends gen_tokens more positions.
        context_params.n_ctx =
            static_cast<std::uint32_t>(tokens.size() + static_cast<std::size_t>(gen_tokens));
        // Only the prompt is a multi-token batch; generation submits one token.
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
        // The logits buffer aliases llama.cpp's decode output, so dump it
        // before any generation step overwrites it.
        if (output_path != nullptr) {
            if (!write_raw(output_path, logits,
                           static_cast<std::size_t>(vocab) * sizeof(float))) {
                return 1;
            }
            std::printf("logits: %d floats -> %s\n", vocab, output_path);
        }
        if (gen_tokens > 0 &&
            !dump_generation(context.get(), model.get(), vocab, gen_tokens, penalties,
                             tokens, gen_output_path)) {
            return 1;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return 0;
}
