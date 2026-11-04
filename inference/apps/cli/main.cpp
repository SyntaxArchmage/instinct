// Token-id CLI: prefill a prompt, then generate with the frontend loop.
// Text tokenization is not wired yet; prompt and output are token IDs.

#include "build_info.h"
#include "frontend/generate.h"
#include "frontend/parse.h"
#include "frontend/score.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/model.h"
#ifdef INSTINCT_HAVE_CUDA
#include "qwen3.8-27b/cuda/model.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
struct RunOptions {
    long max_new_tokens = 1;
    long samples = 1;
    double temperature = 0.0;
    long top_k = 0;
    double top_p = 1.0;
    double min_p = 0.0;
    double typical_p = 1.0;
    std::uint64_t seed = 0;
    long eos_token = -1;
    bool stream = false;
    const char* logits_out = nullptr;
    const char* tokens_out = nullptr;
    const char* samples_out = nullptr;
    const char* benchmark_json = nullptr;
    long benchmark_steps = 0;
    bool speculative = false;
    long prefill_chunk = instinct::frontend::kDefaultPrefillChunk;
    long penalty_last_n = 0;
    double penalty_repeat = 1.0;
    double penalty_freq = 0.0;
    double penalty_present = 0.0;
    std::vector<std::int32_t> stop_ids;
    std::vector<std::pair<std::int32_t, float>> logit_bias;
    std::vector<std::vector<std::int32_t>> score_continuations;
    const char* score_out = nullptr;
};

instinct::frontend::SamplingParams sampling_params(const RunOptions& options) {
    instinct::frontend::SamplingParams sampling;
    sampling.temperature = static_cast<float>(options.temperature);
    sampling.top_k = static_cast<int>(options.top_k);
    sampling.top_p = static_cast<float>(options.top_p);
    sampling.seed = options.seed;
    sampling.penalty_last_n = static_cast<int>(options.penalty_last_n);
    sampling.penalty_repeat = static_cast<float>(options.penalty_repeat);
    sampling.penalty_freq = static_cast<float>(options.penalty_freq);
    sampling.penalty_present = static_cast<float>(options.penalty_present);
    sampling.min_p = static_cast<float>(options.min_p);
    sampling.logit_bias = options.logit_bias;
    sampling.typical_p = static_cast<float>(options.typical_p);
    return sampling;
}

void usage() {
    std::fprintf(
        stderr,
        "usage: instinct-cli --model <gguf> --tokens <id,id,...> [options]\n"
        "  --backend cpu|cuda   default cpu\n"
        "  --max-new-tokens N   default 1\n"
        "  --samples N          independent samples (default 1)\n"
        "  --samples-out FILE   write concatenated sample tokens as i32\n"
        "                       (shares the run with --tokens-out/--score)\n"
        "  --temperature T      default 0 (greedy)\n"
        "  --top-k K            default 0 (disabled)\n"
        "  --top-p P            default 1 (disabled)\n"
        "  --min-p P            min-p threshold; 0 disables (default 0)\n"
        "  --typical-p P        typical sampling; 1 disables (default 1)\n"
        "  --seed S             default 0\n"
        "  --penalty-last-n N   repetition window; 0 disables (default 0)\n"
        "  --penalty-repeat V   repeat penalty, > 0 (default 1 = disabled)\n"
        "  --penalty-freq V     frequency penalty (default 0 = disabled)\n"
        "  --penalty-present V  presence penalty (default 0 = disabled)\n"
        "  --eos ID             default: model EOS; -1 disables\n"
        "  --stop-ids ID,ID     extra stop tokens (finish_reason=stop)\n"
        "  --score ID,ID        score continuation tokens (repeatable)\n"
        "  --score-out FILE     write logprobs as raw f32 (candidate order)\n"
        "  --logit-bias T:V,..  add V to token T's logit (before penalties)\n"
        "  --stream             print each generated token as it is sampled\n"
        "  --logits-out FILE    dump last-token logits and exit (parity mode)\n"
        "  --tokens-out FILE    generate greedily and dump the token IDs (parity)\n"
        "  --tokens-file FILE   read prompt token IDs as little-endian int32\n"
        "  --benchmark N        prefill the prompt, then time N decode steps\n"
        "                       (with --speculative: N generated tokens)\n"
        "  --speculative        greedy MTP speculative generation/benchmark\n"
        "  --benchmark-json F   write benchmark timings as JSON\n"
        "  --prefill-chunk N    chunk for --benchmark/--logits-out/--tokens-out (default 128)\n"
        "  --build-info         print the source commit this binary was built from and exit\n");
}

// Writes a raw dump; the parity tools read these files back verbatim.
bool write_raw(const char* path, const void* data, std::size_t bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    output.close();
    if (!output) std::fprintf(stderr, "error: cannot write %s\n", path);
    return static_cast<bool>(output);
}

bool parse_long(const char* text, long min, long max, long* value) {
    return text != nullptr &&
           instinct::frontend::parse_integer(std::string_view(text), min, max, value);
}

bool parse_double(const char* text, double min, double max, double* value) {
    return text != nullptr &&
           instinct::frontend::parse_float(std::string_view(text), min, max, value);
}

bool parse_unsigned(const char* text, std::uint64_t* value) {
    return text != nullptr && instinct::frontend::parse_unsigned(text, value);
}

// Keep this grammar in sync with benchmark/tool/llama_logits.cpp.
bool parse_tokens(const char* text, std::vector<std::int32_t>* tokens) {
    return text != nullptr && instinct::frontend::parse_tokens(text, tokens);
}

bool parse_logit_bias(const char* text,
                      std::vector<std::pair<std::int32_t, float>>* biases) {
    return text != nullptr && instinct::frontend::parse_logit_bias(text, biases);
}

// Binary little-endian int32 token IDs, one per 4 bytes. The readout
// harness writes this format so long prompts avoid argv length limits.
bool read_tokens_file(const char* path, std::vector<std::int32_t>* tokens) {
    if (path == nullptr) return false;
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        std::fprintf(stderr, "error: cannot open tokens file %s\n", path);
        return false;
    }
    const std::streamoff bytes = input.tellg();
    if (bytes <= 0 || bytes % static_cast<std::streamoff>(sizeof(std::int32_t)) != 0) {
        std::fprintf(stderr, "error: tokens file must contain a positive multiple of 4 bytes\n");
        return false;
    }
    tokens->resize(static_cast<std::size_t>(bytes) / sizeof(std::int32_t));
    input.seekg(0, std::ios::beg);
    input.read(reinterpret_cast<char*>(tokens->data()), bytes);
    if (!input) {
        std::fprintf(stderr, "error: cannot read tokens file %s\n", path);
        return false;
    }
    return true;
}

double tokens_per_second(long tokens, double seconds) {
    return seconds > 0.0 ? static_cast<double>(tokens) / seconds : 0.0;
}

void report_benchmark(std::size_t prompt_tokens, int chunk, double prefill_s,
                      long decode_tokens, double decode_s) {
    std::printf("benchmark: prefill_tokens=%zu prefill_chunk=%d prefill_s=%.6f "
                "decode_steps=%ld decode_s=%.6f decode_tokens_per_s=%.3f\n",
                prompt_tokens, chunk, prefill_s, decode_tokens, decode_s,
                tokens_per_second(decode_tokens, decode_s));
}

bool write_benchmark_json(const char* path, std::size_t prompt_tokens, int chunk,
                          double prefill_s, long decode_steps, double decode_s,
                          bool speculative) {
    if (path == nullptr) return true;
    std::ostringstream json;
    json << std::setprecision(12);
    json << "{\"schema\":\"instinct-benchmark.v1\","
         << "\"prompt_tokens\":" << prompt_tokens << ','
         << "\"prefill_chunk\":" << chunk << ','
         << "\"prefill_tokens_per_s\":"
         << tokens_per_second(static_cast<long>(prompt_tokens), prefill_s) << ','
         << "\"prefill_s\":" << prefill_s << ','
         << "\"decode_steps\":" << decode_steps << ','
         << "\"decode_s\":" << decode_s << ','
         << "\"decode_tokens_per_s\":"
         << tokens_per_second(decode_steps, decode_s) << ','
         << "\"speculative\":" << (speculative ? "true" : "false") << '}';
    const std::string text = json.str();
    return write_raw(path, text.data(), text.size());
}

// The benchmark workload is N measured decodes, so its KV budget is prompt + N.
// Validate it -- and, for MTP, the draft head -- with the shared frontend
// contract before paying for the prefill, and return the request it accepted.
template <typename ModelT>
std::optional<instinct::frontend::GenerateRequest> validated_benchmark_request(
    const ModelT& model, const std::vector<std::int32_t>& tokens, int budget,
    int prefill_chunk, bool speculative) {
    const instinct::frontend::GenerateRequest request{
        tokens.data(), static_cast<int>(tokens.size()), budget, -1,
        instinct::frontend::kGreedySampling, prefill_chunk};
    std::string error;
    const bool ok =
        speculative
            ? instinct::frontend::validate_speculative_request(model, request,
                                                               &error)
            : instinct::frontend::validate_request(model, request, &error);
    if (!ok) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return std::nullopt;
    }
    return request;
}

template <typename ModelT>
int benchmark_speculative_cli(const ModelT& model,
                              const std::vector<std::int32_t>& tokens,
                              long decode_steps, int prefill_chunk,
                              const char* json_path) {
    using Clock = std::chrono::steady_clock;
    if (decode_steps <= 0 || prefill_chunk <= 0) return 2;
    if (!validated_benchmark_request(model, tokens,
                                     static_cast<int>(decode_steps),
                                     prefill_chunk, true)) {
        return 2;
    }
    std::string error;
    auto state = model.new_state();
    typename ModelT::Snapshot scratch;
    std::vector<float> logits(model.config().vocab_size);
    const auto prefill_start = Clock::now();
    if (!instinct::frontend::prefill_forward(
            model, &state, tokens.data(), static_cast<int>(tokens.size()),
            prefill_chunk, logits.data(), &error)) {
        std::fprintf(stderr, "benchmark prefill failed: %s\n", error.c_str());
        return 1;
    }
    const auto prefill_end = Clock::now();
    const long spec_steps = decode_steps / 2;  // each step emits two tokens
    long accepted_drafts = 0;
    for (long step = 0; step < spec_steps; ++step) {
        std::int32_t pair[2];
        bool accepted = false;
        if (!model.speculative_step(logits.data(), &state, &scratch, logits.data(),
                                    pair, &accepted, &error)) {
            std::fprintf(stderr, "benchmark speculative step failed: %s\n",
                         error.c_str());
            return 1;
        }
        accepted_drafts += accepted;
    }
    long emitted = spec_steps * 2;
    if (decode_steps % 2 != 0) {
        const auto best = std::max_element(logits.begin(), logits.end());
        const auto token = static_cast<std::int32_t>(best - logits.begin());
        if (!model.decode(token, &state, logits.data(), &error)) {
            std::fprintf(stderr, "benchmark decode failed: %s\n", error.c_str());
            return 1;
        }
        ++emitted;
    }
    const auto decode_end = Clock::now();
    const double prefill_s =
        std::chrono::duration<double>(prefill_end - prefill_start).count();
    const double decode_s =
        std::chrono::duration<double>(decode_end - prefill_end).count();
    report_benchmark(tokens.size(), prefill_chunk, prefill_s, emitted, decode_s);
    std::printf("speculative: drafts=%ld accepted=%ld\n", spec_steps,
                accepted_drafts);
    return write_benchmark_json(json_path, tokens.size(), prefill_chunk, prefill_s,
                                emitted, decode_s, true)
               ? 0
               : 1;
}

template <typename ModelT>
int benchmark_cli(const ModelT& model, const std::vector<std::int32_t>& tokens,
                  long decode_steps, int prefill_chunk, bool speculative,
                  const char* json_path) {
    if (speculative) {
        return benchmark_speculative_cli(model, tokens, decode_steps, prefill_chunk,
                                         json_path);
    }
    using Clock = std::chrono::steady_clock;
    if (decode_steps <= 0 || prefill_chunk <= 0) return 2;
    // max_new_tokens = N + 1 so all N measured steps include a model decode.
    auto request = validated_benchmark_request(
        model, tokens, static_cast<int>(decode_steps), prefill_chunk, false);
    if (!request) return 2;
    // The measured tokens are N; the session horizon is one past them because
    // the last sampled token is never decoded.
    ++request->max_new_tokens;
    std::string error;
    auto session = instinct::frontend::make_session(
        model, *request, request->sampling, &error);
    if (!session) {
        std::fprintf(stderr, "benchmark: %s\n", error.c_str());
        return 1;
    }
    const auto prefill_start = Clock::now();
    if (!instinct::frontend::prefill_prompt(
            *session, tokens.data(), static_cast<int>(tokens.size()),
            prefill_chunk, &error)) {
        std::fprintf(stderr, "benchmark prefill failed: %s\n", error.c_str());
        return 1;
    }
    const auto prefill_end = Clock::now();
    for (long step = 0; step < decode_steps; ++step) {
        instinct::frontend::StepResult result;
        if (!session->step(&result)) {
            std::fprintf(stderr, "benchmark decode failed: %s\n",
                         session->error().c_str());
            return 1;
        }
    }
    const auto decode_end = Clock::now();
    const double prefill_s =
        std::chrono::duration<double>(prefill_end - prefill_start).count();
    const double decode_s =
        std::chrono::duration<double>(decode_end - prefill_end).count();
    report_benchmark(tokens.size(), prefill_chunk, prefill_s, decode_steps, decode_s);
    return write_benchmark_json(json_path, tokens.size(), prefill_chunk, prefill_s,
                                decode_steps, decode_s, false)
               ? 0
               : 1;
}

template <typename ModelT>
int run_cli(const ModelT& model, const std::vector<std::int32_t>& tokens,
            const RunOptions& options) {
    if (options.benchmark_steps > 0) {
        return benchmark_cli(model, tokens, options.benchmark_steps,
                             static_cast<int>(options.prefill_chunk),
                             options.speculative, options.benchmark_json);
    }
    const auto print_ids = [](const char* label,
                              const std::vector<std::int32_t>& ids) {
        std::printf("%s:", label);
        for (const std::int32_t token : ids) std::printf(" %d", token);
    };
    const auto print_logprobs = [](const std::vector<float>& logprobs) {
        std::printf("logprobs:");
        for (const float logprob : logprobs) std::printf(" %.6f", logprob);
    };
    std::string error;
    const auto run_scoring = [&]() -> bool {
        print_ids("prompt", tokens);
        std::printf("\n");
        const bool multiple = options.score_continuations.size() > 1;
        std::vector<float> dump;
        for (std::size_t index = 0;
             index < options.score_continuations.size(); ++index) {
            const auto& continuation = options.score_continuations[index];
            const instinct::frontend::ScoreRequest request{
                tokens.data(), static_cast<int>(tokens.size()),
                continuation.data(), static_cast<int>(continuation.size()),
                static_cast<int>(options.prefill_chunk)};
            const auto result =
                instinct::frontend::score_continuation(model, request, &error);
            if (!result) {
                std::fprintf(stderr, "score: %s\n", error.c_str());
                return false;
            }
            if (multiple) std::printf("candidate %zu:\n", index);
            print_ids("continuation", continuation);
            std::printf("\n");
            print_logprobs(result->logprobs);
            std::printf("\ntotal: %.6f\n", result->total_logprob());
            if (options.score_out != nullptr) {
                dump.insert(dump.end(), result->logprobs.begin(),
                            result->logprobs.end());
            }
        }
        if (options.score_out != nullptr &&
            !write_raw(options.score_out, dump.data(),
                       dump.size() * sizeof(float))) {
            return false;
        }
        return true;
    };
    if (options.logits_out != nullptr) {
        // Same chunked-prefill path as generation, so parity runs cover the
        // KV/GDN state continuation. Only the final chunk computes logits.
        // A parity dump never decodes, so the prompt-only contract applies.
        const instinct::frontend::GenerateRequest request{
            tokens.data(), static_cast<int>(tokens.size()), 1, -1,
            instinct::frontend::kGreedySampling,
            static_cast<int>(options.prefill_chunk)};
        if (!instinct::frontend::validate_prefill_request(model, request,
                                                          &error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            return 2;
        }
        instinct::frontend::Session<ModelT> session(model, 1, -1,
                                                    instinct::frontend::kGreedySampling);
        if (!instinct::frontend::prefill_prompt(
                session, tokens.data(), static_cast<int>(tokens.size()),
                static_cast<int>(options.prefill_chunk), &error)) {
            std::fprintf(stderr, "forward: %s\n", error.c_str());
            return 1;
        }
        const std::vector<float>& logits = session.logits();
        if (!write_raw(options.logits_out, logits.data(), logits.size() * sizeof(float))) {
            return 1;
        }
        std::printf("logits: %zu floats -> %s\n", logits.size(), options.logits_out);
        return 0;
    }

    // --tokens-out dumps a token stream for `benchmark-tool tokens` against the
    // llama.cpp reference, so it runs the same generate() path as serving. The
    // stream is greedy (temperature 0) but keeps the repetition penalties,
    // which is exactly the chain the reference compares against.
    const bool dump_tokens = options.tokens_out != nullptr;
    instinct::frontend::SamplingParams sampling = sampling_params(options);
    if (dump_tokens) sampling.temperature = 0.0f;
    instinct::frontend::GenerateRequest request{
        tokens.data(), static_cast<int>(tokens.size()),
        static_cast<int>(options.max_new_tokens),
        static_cast<std::int32_t>(options.eos_token), sampling,
        static_cast<int>(options.prefill_chunk)};
    request.stop_tokens = options.stop_ids;
    request.speculative = options.speculative;
    const auto print_result = [&](const instinct::frontend::GenerateResult& result) {
        print_ids("tokens", result.tokens);
        std::printf("\n");
        print_logprobs(result.logprobs);
        std::printf("\nfinish: %s\n",
                    instinct::frontend::finish_reason_name(result.finish_reason));
    };
    if (options.samples > 1) {
        // --tokens-out pins the canonical dump to greedy; the group run keeps
        // the requested sampling and seeds sample i with seed + i.
        instinct::frontend::GenerateRequest sample_request = request;
        sample_request.sampling = sampling_params(options);
        const auto results = instinct::frontend::generate_samples(
            model, sample_request, static_cast<int>(options.samples), &error);
        if (!results) {
            std::fprintf(stderr, "generate: %s\n", error.c_str());
            return 1;
        }
        if (options.samples_out == nullptr) {
            print_ids("prompt", tokens);
            std::printf("\n");
            for (std::size_t i = 0; i < results->size(); ++i) {
                std::printf("sample %zu:\n", i);
                print_result((*results)[i]);
            }
            return 0;
        }
        std::vector<std::int32_t> dump;
        for (const auto& result : *results) {
            if (result.tokens.size() !=
                static_cast<std::size_t>(options.max_new_tokens)) {
                std::fprintf(stderr,
                             "error: sample length differs from "
                             "max_new_tokens\n");
                return 1;
            }
            dump.insert(dump.end(), result.tokens.begin(), result.tokens.end());
        }
        if (!write_raw(options.samples_out, dump.data(),
                       dump.size() * sizeof(std::int32_t))) {
            return 1;
        }
        // Without a canonical dump to follow, the group run is the whole
        // request; otherwise fall through and share this process/model load.
        if (options.tokens_out == nullptr &&
            options.score_continuations.empty()) {
            return 0;
        }
    }
    if (!options.score_continuations.empty() && options.tokens_out == nullptr) {
        return run_scoring() ? 0 : 1;
    }
    const auto print_step = [](const instinct::frontend::StepResult& step) {
        std::printf("stream: %d %.6f%s\n", step.token, step.logprob,
                    step.done ? " done" : "");
        std::fflush(stdout);
        return true;
    };
    const auto sink = [&](const instinct::frontend::StepResult& step) {
        return !options.stream || print_step(step);
    };
    const std::optional<instinct::frontend::GenerateResult> result =
        instinct::frontend::generate_stream(model, request, sink, &error);
    if (!result) {
        std::fprintf(stderr, "generate: %s\n", error.c_str());
        return 1;
    }
    if (options.tokens_out != nullptr) {
        if (!write_raw(options.tokens_out, result->tokens.data(),
                       result->tokens.size() * sizeof(std::int32_t))) {
            return 1;
        }
        std::printf("tokens: %zu ids -> %s\n", result->tokens.size(),
                    options.tokens_out);
        if (!options.score_continuations.empty()) {
            return run_scoring() ? 0 : 1;
        }
        return 0;
    }

    std::printf("prompt:");
    for (const std::int32_t token : tokens) std::printf(" %d", token);
    std::printf("\ntokens:");
    for (const std::int32_t token : result->tokens) std::printf(" %d", token);
    std::printf("\nlogprobs:");
    for (const float logprob : result->logprobs) std::printf(" %.6f", logprob);
    std::printf("\nfinish: %s\n",
                instinct::frontend::finish_reason_name(result->finish_reason));
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    const char* tokens_file = nullptr;
    const char* backend = "cpu";
    std::vector<std::int32_t> tokens;
    bool tokens_set = false;
    RunOptions options;
    bool eos_set = false;
    bool max_new_tokens_set = false;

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
        } else if (std::strcmp(option, "--backend") == 0) {
            backend = value();
            if (backend == nullptr ||
                (std::strcmp(backend, "cpu") != 0 && std::strcmp(backend, "cuda") != 0)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--tokens") == 0) {
            tokens.clear();
            if (!parse_tokens(value(), &tokens)) return invalid();
            tokens_set = true;
        } else if (std::strcmp(option, "--stop-ids") == 0) {
            options.stop_ids.clear();
            if (!parse_tokens(value(), &options.stop_ids)) return invalid();
        } else if (std::strcmp(option, "--logit-bias") == 0) {
            options.logit_bias.clear();
            if (!parse_logit_bias(value(), &options.logit_bias)) return invalid();
        } else if (std::strcmp(option, "--score") == 0) {
            std::vector<std::int32_t> continuation;
            if (!parse_tokens(value(), &continuation)) return invalid();
            options.score_continuations.push_back(std::move(continuation));
        } else if (std::strcmp(option, "--score-out") == 0) {
            options.score_out = value();
            if (options.score_out == nullptr) return invalid();
        } else if (std::strcmp(option, "--max-new-tokens") == 0) {
            // Type bound only; generate() enforces the model's context.
            if (!parse_long(value(), 1, std::numeric_limits<int>::max(),
                            &options.max_new_tokens)) {
                return invalid();
            }
            max_new_tokens_set = true;
        } else if (std::strcmp(option, "--samples") == 0) {
            if (!parse_long(value(), 1, instinct::frontend::kMaxGenerateSamples,
                            &options.samples)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--samples-out") == 0) {
            options.samples_out = value();
            if (options.samples_out == nullptr) return invalid();
        } else if (std::strcmp(option, "--temperature") == 0) {
            if (!parse_double(value(), 0.0, 1e6, &options.temperature)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--top-k") == 0) {
            if (!parse_long(value(), 0, 1 << 20, &options.top_k)) return invalid();
        } else if (std::strcmp(option, "--top-p") == 0) {
            if (!parse_double(value(), 0.0, 1.0, &options.top_p) ||
                options.top_p <= 0.0) {
                return invalid();
            }
        } else if (std::strcmp(option, "--min-p") == 0) {
            if (!parse_double(value(), 0.0, 1.0, &options.min_p)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--typical-p") == 0) {
            if (!parse_double(value(), 0.0, 1.0, &options.typical_p)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--seed") == 0) {
            if (!parse_unsigned(value(), &options.seed)) return invalid();
        } else if (std::strcmp(option, "--eos") == 0) {
            constexpr long kMaxToken = std::numeric_limits<std::int32_t>::max();
            if (!parse_long(value(), -1, kMaxToken, &options.eos_token)) {
                return invalid();
            }
            eos_set = true;
        } else if (std::strcmp(option, "--stream") == 0) {
            options.stream = true;
        } else if (std::strcmp(option, "--logits-out") == 0) {
            options.logits_out = value();
            if (options.logits_out == nullptr) return invalid();
        } else if (std::strcmp(option, "--tokens-file") == 0) {
            tokens_file = value();
            if (tokens_file == nullptr) return invalid();
        } else if (std::strcmp(option, "--benchmark-json") == 0) {
            options.benchmark_json = value();
            if (options.benchmark_json == nullptr) return invalid();
        } else if (std::strcmp(option, "--tokens-out") == 0) {
            options.tokens_out = value();
            if (options.tokens_out == nullptr) return invalid();
        } else if (std::strcmp(option, "--speculative") == 0) {
            options.speculative = true;
        } else if (std::strcmp(option, "--benchmark") == 0) {
            if (!parse_long(value(), 1, 1 << 20, &options.benchmark_steps)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--penalty-last-n") == 0) {
            if (!parse_long(value(), 0, 1 << 20, &options.penalty_last_n)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--penalty-repeat") == 0) {
            if (!parse_double(value(), 0.0, 1e6, &options.penalty_repeat) ||
                options.penalty_repeat <= 0.0) {
                return invalid();
            }
        } else if (std::strcmp(option, "--penalty-freq") == 0) {
            if (!parse_double(value(), -1e6, 1e6, &options.penalty_freq)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--penalty-present") == 0) {
            if (!parse_double(value(), -1e6, 1e6, &options.penalty_present)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--prefill-chunk") == 0) {
            if (!parse_long(value(), 1, 1 << 20, &options.prefill_chunk)) {
                return invalid();
            }
        } else if (std::strcmp(option, "--help") == 0 || std::strcmp(option, "-h") == 0) {
            usage();
            return 0;
        } else if (std::strcmp(option, "--build-info") == 0) {
            // Answered before the model/tokens requirement so the readout
            // harness can attest a binary without loading weights.
            print_build_info();
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown option: %s\n", option);
            usage();
            return 2;
        }
    }

    if (tokens_file != nullptr) {
        if (tokens_set) {
            std::fprintf(stderr, "error: --tokens and --tokens-file are exclusive\n");
            return 2;
        }
        if (!read_tokens_file(tokens_file, &tokens)) return 2;
        tokens_set = true;
    }
    if (model_path == nullptr || !tokens_set) {
        usage();
        return 2;
    }
    if (options.benchmark_json != nullptr && options.benchmark_steps <= 0) {
        std::fprintf(stderr, "error: --benchmark-json requires --benchmark\n");
        return 2;
    }
    // The benchmark derives its budget from --benchmark; a separate token
    // budget would be silently ignored, so reject it instead.
    if (options.benchmark_steps > 0 && max_new_tokens_set) {
        std::fprintf(stderr,
                     "error: --benchmark sets its own token budget; "
                     "--max-new-tokens does not apply\n");
        return 2;
    }
    if (options.benchmark_steps > 0 &&
        (options.logits_out != nullptr || options.tokens_out != nullptr)) {
        std::fprintf(stderr,
                     "error: --benchmark is exclusive with --logits-out/--tokens-out\n");
        return 2;
    }
    if (options.speculative && !instinct::frontend::is_greedy(sampling_params(options))) {
        std::fprintf(stderr,
                     "error: --speculative is greedy-only and rejects "
                     "sampling/penalty knobs\n");
        return 2;
    }
    if (options.speculative && options.logits_out != nullptr) {
        std::fprintf(stderr, "error: --speculative is not a logits mode\n");
        return 2;
    }
    if (options.logits_out != nullptr && options.tokens_out != nullptr) {
        std::fprintf(stderr, "error: --logits-out and --tokens-out are exclusive\n");
        return 2;
    }
    // --samples-out turns group sampling into a reference dump that shares the
    // one CLI process (and model load) with --tokens-out/--score. --tokens-out
    // still pins the canonical dump to greedy; the group run keeps the
    // requested sampling.
    const bool group_dumps =
        options.samples > 1 && options.samples_out != nullptr;
    if (options.samples > 1 &&
        (options.stream || options.logits_out != nullptr ||
         options.benchmark_steps > 0 || options.speculative ||
         (!group_dumps &&
          (options.tokens_out != nullptr ||
           !options.score_continuations.empty())))) {
        std::fprintf(stderr,
                     "error: --samples > 1 is exclusive with "
                     "--stream/--logits-out/--benchmark/--speculative, and with "
                     "--tokens-out/--score unless --samples-out is used\n");
        return 2;
    }
    if (options.samples > 1 &&
        !instinct::frontend::supports_group_sampling(sampling_params(options))) {
        std::fprintf(stderr, "error: --samples > 1 requires --temperature > 0\n");
        return 2;
    }
    if (options.samples_out != nullptr) {
        if (options.samples <= 1) {
            std::fprintf(stderr,
                         "error: --samples-out requires --samples > 1\n");
            return 2;
        }
        if (!eos_set || options.eos_token != -1) {
            std::fprintf(stderr,
                         "error: --samples-out requires --eos -1\n");
            return 2;
        }
        if (!options.stop_ids.empty()) {
            std::fprintf(stderr,
                         "error: --samples-out is exclusive with --stop-ids\n");
            return 2;
        }
    }
    if (options.score_out != nullptr && options.score_continuations.empty()) {
        std::fprintf(stderr, "error: --score-out requires --score\n");
        return 2;
    }
    // Scoring reads the raw distribution, so it rejects output/sampling modes
    // it cannot honor. With --tokens-out, generation knobs are owned by the
    // canonical tokens-out rules below; with --samples-out the sampling knobs
    // belong to the group run.
    if (!options.score_continuations.empty()) {
        if (options.stream || (options.samples != 1 && !group_dumps) ||
            options.logits_out != nullptr || options.benchmark_steps > 0 ||
            (!group_dumps &&
             !instinct::frontend::is_greedy(sampling_params(options)))) {
            std::fprintf(stderr,
                         "error: --score rejects stream, grouped samples, "
                         "logits/benchmark output, and non-greedy sampling\n");
            return 2;
        }
        if (options.tokens_out == nullptr && !group_dumps &&
            (options.speculative || options.seed != 0 ||
             !options.stop_ids.empty() || options.max_new_tokens != 1 ||
             eos_set)) {
            std::fprintf(stderr,
                         "error: --score is exclusive with generation options "
                         "unless --tokens-out is used\n");
            return 2;
        }
    }
    // --tokens-out pins temperature to 0 (greedy) for the parity dump, so the
    // knobs that only matter for sampling are rejected rather than ignored.
    // Penalties are intentionally allowed: the dump uses the same chain as
    // serving (see run_cli). Logit bias is rejected because llama-logits has no
    // bias option yet, so the reference could not match it. With --samples-out
    // the sampling knobs feed the group run instead of being ignored.
    if (options.tokens_out != nullptr &&
        (options.stream || !options.logit_bias.empty() ||
         (!group_dumps &&
          (options.seed != 0 ||
           !instinct::frontend::is_greedy_truncation(sampling_params(options)))))) {
        std::fprintf(stderr,
                     "error: --tokens-out rejects sampling, seed and logit-bias "
                     "options\n");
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
        if (!eos_set) options.eos_token = instinct::loader::eos_token_id(*gguf);

        if (std::strcmp(backend, "cuda") == 0) {
#ifdef INSTINCT_HAVE_CUDA
            std::string error;
            auto model = instinct::models::qwen38::cuda::DeviceModel::load(*gguf, file,
                                                                           &error);
            if (!model) {
                std::fprintf(stderr, "model: %s\n", error.c_str());
                return 1;
            }
            return run_cli(*model, tokens, options);
#else
            std::fprintf(stderr, "error: built without CUDA support\n");
            return 2;
#endif
        }

        std::string error;
        auto model = instinct::models::qwen38::Model::load(*gguf, file, &error);
        if (!model) {
            std::fprintf(stderr, "model: %s\n", error.c_str());
            return 1;
        }
        return run_cli(*model, tokens, options);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
