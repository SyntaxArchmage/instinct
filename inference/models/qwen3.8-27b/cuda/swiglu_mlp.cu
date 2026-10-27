#include "qwen3.8-27b/cuda/swiglu_mlp.h"

#include "qwen3.8-27b/error.h"

#include "kernel/cuda/elementwise.h"
#include "kernel/cuda/linear.h"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/launch.cuh"

#include <cstddef>
#include <utility>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::reject;

std::optional<DeviceMlpWeights> upload_mlp_weights(const Config& config,
                                                   const SwiGluWeights& weights,
                                                   std::string* error) {
    const int hidden = static_cast<int>(config.embedding_length);
    const int ffn = static_cast<int>(config.feed_forward_length);
    if (hidden <= 0 || ffn <= 0) {
        return reject(error, "invalid MLP dimensions");
    }
    if (!kc::linear_supports(weights.gate.type) ||
        !kc::linear_supports(weights.up.type) ||
        !kc::linear_supports(weights.down.type)) {
        return reject(error, "unsupported MLP weight type");
    }

    DeviceMlpWeights result;
    const std::size_t norm_bytes = static_cast<std::size_t>(hidden) * sizeof(float);
    if (!result.norm.allocate(norm_bytes) ||
        !result.norm.upload(weights.post_attention_norm, norm_bytes)) {
        return reject(error, "cannot upload post_attention_norm");
    }
    if (!result.gate.upload(weights.gate.data, weights.gate.type, ffn, hidden)) {
        return reject(error, "cannot upload gate");
    }
    if (!result.up.upload(weights.up.data, weights.up.type, ffn, hidden)) {
        return reject(error, "cannot upload up");
    }
    if (!result.down.upload(weights.down.data, weights.down.type, hidden, ffn)) {
        return reject(error, "cannot upload down");
    }
    return result;
}

bool DeviceMlpWorkspace::reserve(int seq, int hidden, int ffn) {
    if (seq <= 0 || hidden <= 0 || ffn <= 0) return false;
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(seq) * hidden * sizeof(float);
    const std::size_t ffn_bytes =
        static_cast<std::size_t>(seq) * ffn * sizeof(float);
    return normed.reserve(hidden_bytes) && gate.reserve(ffn_bytes) &&
           up.reserve(ffn_bytes) && projected.reserve(hidden_bytes);
}

kc::Status swiglu_mlp_block(const Config& config, const DeviceMlpWeights& weights,
                            const float* x, int seq, DeviceMlpWorkspace* workspace,
                            float* out) {
    if (x == nullptr || out == nullptr || workspace == nullptr || seq <= 0) {
        return kc::Status::Error;
    }
    const int hidden = static_cast<int>(config.embedding_length);
    const int ffn = static_cast<int>(config.feed_forward_length);
    if (!workspace->reserve(seq, hidden, ffn)) return kc::Status::Error;
    const int hidden_elements = seq * hidden;
    const int ffn_elements = seq * ffn;
    float* normed = static_cast<float*>(workspace->normed.data());
    float* gate = static_cast<float*>(workspace->gate.data());
    float* up = static_cast<float*>(workspace->up.data());
    float* projected = static_cast<float*>(workspace->projected.data());

    kc::DeferSync defer;
    kc::Status status = kc::rms_norm(
        x, static_cast<const float*>(weights.norm.data()), seq, hidden,
        config.rms_epsilon, normed);
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.gate.data(), weights.gate.type(), normed, seq, ffn,
                            hidden, gate);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.up.data(), weights.up.type(), normed, seq, ffn,
                            hidden, up);
    }
    if (status == kc::Status::Ok) status = kc::silu(gate, ffn_elements, gate);
    if (status == kc::Status::Ok) status = kc::mul(gate, up, ffn_elements, up);
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.down.data(), weights.down.type(), up, seq, hidden,
                            ffn, projected);
    }
    if (status == kc::Status::Ok) {
        status = kc::residual_add(x, projected, hidden_elements, out);
    }
    return defer.finish(status);
}
}  // namespace instinct::models::qwen38::cuda
