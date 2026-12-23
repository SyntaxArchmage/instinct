#include "frontend/parse.h"
#include "frontend/score.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "qwen3.8-27b/cuda/model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using instinct::models::qwen38::cuda::DeviceModel;
using Tokens = std::vector<std::int32_t>;
namespace frontend = instinct::frontend;

Tokens read_tokens(int vocab) {
    std::string text;
    Tokens tokens;
    if (!(std::cin >> text) || !frontend::parse_tokens(text, &tokens) ||
        !frontend::token_ids_in_range(tokens, vocab)) {
        throw std::runtime_error("expected nonempty in-vocabulary token CSV");
    }
    return tokens;
}

struct Score {
    double nll = 0;
    Tokens top1;
};

Score score(const DeviceModel& model, const Tokens& prefix, const Tokens& tail,
            const Tokens& continuation, bool clone) {
    const int vocab = model.config().vocab_size;
    constexpr int chunk = 128;
    std::string error;
    auto source = model.new_state();
    auto branch = model.new_state();
    if (!frontend::prefill_forward(model, &source, prefix.data(), prefix.size(),
                                   chunk, nullptr, &error)) {
        throw std::runtime_error(error);
    }
    if (clone && !model.clone_state(source, &branch)) throw std::runtime_error("clone failed");
    auto& state = clone ? branch : source;
    std::vector<float> logits(vocab);
    if (!frontend::prefill_forward(model, &state, tail.data(), tail.size(),
                                   chunk, logits.data(), &error)) {
        throw std::runtime_error(error);
    }
    Score result;
    const auto record = [&](const float* row) {
        const auto norm = frontend::detail::log_softmax_stats(row, vocab);
        const auto token = continuation[result.top1.size()];
        const float logprob = frontend::detail::log_softmax_token(row, vocab, token, norm);
        if (!std::isfinite(logprob)) throw std::runtime_error("nonfinite logprob");
        result.nll -= logprob;
        result.top1.push_back(std::max_element(row, row + vocab) - row);
    };
    record(logits.data());
    const int inputs = static_cast<int>(continuation.size()) - 1;
    for (int start = 0; start < inputs; start += frontend::kScoreChunk) {
        const int count = std::min(frontend::kScoreChunk, inputs - start);
        logits.resize(static_cast<std::size_t>(count) * vocab);
        if (!model.forward_all_logits(continuation.data() + start, count, &state,
                                      logits.data(), &error)) {
            throw std::runtime_error(error);
        }
        for (int row = 0; row < count; ++row) record(logits.data() + row * vocab);
    }
    return result;
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: approx-reuse-probe MODEL < cases");
    instinct::loader::GgufError parse_error;
    const auto gguf = instinct::loader::parse_gguf(argv[1], &parse_error);
    if (!gguf) throw std::runtime_error(parse_error.message);
    instinct::loader::MappedFile file{argv[1]};
    std::string error;
    auto model = DeviceModel::load(*gguf, file, &error);
    if (!model) throw std::runtime_error(error);
    const int vocab = model->config().vocab_size;
    while (std::cin >> std::ws && !std::cin.eof()) {
        const auto target = read_tokens(vocab);
        const auto donor = read_tokens(vocab);
        const auto tail = read_tokens(vocab);
        const auto continuation = read_tokens(vocab);
        if (target.size() != donor.size() || target.size() + tail.size() +
                continuation.size() - 1 > model->config().context_length) {
            throw std::runtime_error("invalid prefix or context length");
        }
        const auto exact = score(*model, target, tail, continuation, false);
        const auto reused = score(*model, donor, tail, continuation, true);
        std::cout << std::setprecision(17) << exact.nll << ' ' << reused.nll;
        for (std::size_t pos = 0; pos < continuation.size(); ++pos) {
            std::cout << ' ' << exact.top1[pos] << ' ' << reused.top1[pos];
        }
        std::cout << std::endl;
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
