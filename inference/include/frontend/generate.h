#pragma once

#include "runtime/sampler.h"

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <vector>

namespace instinct::frontend {
struct SamplingParams {
    float temperature = 1.0f;
    int top_k = 0;
    float top_p = 1.0f;
    std::uint64_t seed = 0;
};

struct GenerateRequest {
    const std::int32_t* prompt = nullptr;
    int prompt_len = 0;
    int max_new_tokens = 1;       // must be >= 1
    std::int32_t eos_token = -1;  // < 0 disables; EOS is included in the result
    SamplingParams sampling;
};

struct GenerateResult {
    std::vector<std::int32_t> tokens;  // generated only; equals logprobs in size
    std::vector<float> logprobs;
    bool hit_eos = false;              // false means max_new_tokens was reached
};

namespace detail {
// ModelT must provide:
//   config().vocab_size
//   new_state()
//   forward(tokens, seq, ModelState*, logits, error)
//   decode(token, ModelState*, logits, error)
template <typename ModelT>
std::optional<GenerateResult> generate_loop(const ModelT& model, runtime::Sampler& sampler,
                                            const GenerateRequest& request,
                                            std::string* error) {
    auto state = model.new_state();
    std::vector<float> logits(static_cast<std::size_t>(model.config().vocab_size));
    if (!model.forward(request.prompt, request.prompt_len, &state, logits.data(), error)) {
        return std::nullopt;
    }

    GenerateResult result;
    result.tokens.reserve(static_cast<std::size_t>(request.max_new_tokens));
    result.logprobs.reserve(static_cast<std::size_t>(request.max_new_tokens));
    for (int i = 0; i < request.max_new_tokens; ++i) {
        const runtime::SampleResult sample =
            sampler.sample(logits.data(), static_cast<int>(logits.size()));
        result.tokens.push_back(sample.token);
        result.logprobs.push_back(sample.logprob);
        if (request.eos_token >= 0 && sample.token == request.eos_token) {
            result.hit_eos = true;
            break;
        }
        if (i + 1 == request.max_new_tokens) break;
        if (!model.decode(sample.token, &state, logits.data(), error)) {
            return std::nullopt;
        }
    }
    return result;
}
}  // namespace detail

// Request validation and SamplingParams -> SamplerConfig mapping live here; the
// CLI/server only translates transport parameters into GenerateRequest.
template <typename ModelT>
std::optional<GenerateResult> generate(const ModelT& model, const GenerateRequest& request,
                                       std::string* error = nullptr) {
    if (request.prompt == nullptr || request.prompt_len <= 0 ||
        request.max_new_tokens <= 0) {
        if (error != nullptr) *error = "invalid prompt or max_new_tokens";
        return std::nullopt;
    }
    try {
        runtime::Sampler sampler({request.sampling.temperature, request.sampling.top_k,
                                  request.sampling.top_p, request.sampling.seed});
        return detail::generate_loop(model, sampler, request, error);
    } catch (const std::exception& exception) {
        if (error != nullptr) *error = exception.what();
        return std::nullopt;
    }
}
}  // namespace instinct::frontend
