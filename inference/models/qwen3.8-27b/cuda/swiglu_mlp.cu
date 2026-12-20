#include "qwen3.8-27b/cuda/swiglu_mlp.h"

#include "qwen3.8-27b/error.h"

#include "kernel/cuda/linear.h"
#include "kernel/quant.h"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/launch.cuh"

#include <cstddef>
#include <cstdint>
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
    const std::size_t tile_bytes =
        static_cast<std::size_t>(seq) * hidden * sizeof(std::uint16_t);
    return normed.reserve(hidden_bytes) && up.reserve(ffn_bytes) &&
           tile.reserve(tile_bytes);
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
    float* normed = static_cast<float*>(workspace->normed.data());
    float* up = static_cast<float*>(workspace->up.data());

    kc::DeferSync defer;
    // gate and up share `normed`; one fused norm+quantization feeds both.
    const bool q4_shared = weights.gate.type() == instinct::kernel::kTypeQ4_0 ||
                           weights.up.type() == instinct::kernel::kTypeQ4_0;
    // At the plan's prefill tile and at the seq 32 partial chunk the routed
    // gate/up pair reads its activation as an f16 tile, so the pre-norm fills
    // that tile and skips the q8 workspace (the pair was the fill's only
    // consumer); the pair then skips its own staging pass. Every other width
    // keeps the q8 fill and staging.
    constexpr int kPrefillTile = 128;
    const bool producer_tile = q4_shared && (seq == kPrefillTile || seq == 32);
    const bool q8_fill = q4_shared && !producer_tile;
    kc::Q4Activation q4;
    // The fused pair's swiglu reaches the down row as an f16 activation; gate
    // is not materialized (the fused route computes silu in-register). At the
    // multi-token decode widths the fused tile also writes the down input's q8
    // fill into the secondary workspace, so the down row skips quantizing up.
    kc::F16Activation swiglu;
    kc::Q4Activation up_q8;
    // The pre-norm writes its tile into the caller-owned buffer; the producer
    // stamps the handle's shape.
    kc::F16Activation pre_norm_tile;
    pre_norm_tile.data = producer_tile ? workspace->tile.data() : nullptr;
    const float* norm = static_cast<const float*>(weights.norm.data());
    kc::Status status = kc::rms_norm_q4(
        x, norm, seq, hidden, config.rms_epsilon, normed, q8_fill ? &q4 : nullptr,
        producer_tile ? &pre_norm_tile : nullptr);
    if (status == kc::Status::Ok) {
        // One fused gate/up entry: up = up_sum * silu(gate) is bitwise with the
        // two calls, the plan's route fuses the staging and combine, and a
        // non-fused call falls back inside the entry.
        // The down type lets the pair drop its f32 up store when the down row
        // will consume the f16 tile; a non-arm down keeps the f32 output. The
        // pre-norm's tile, when filled, replaces the pair's staging.
        status = kc::linear_gate_up(
            weights.gate.data(), weights.up.data(), weights.gate.type(),
            weights.up.type(), normed, seq, ffn, hidden, /*gate_y=*/nullptr, up,
            q8_fill ? &q4 : nullptr, &swiglu, weights.down.type(),
            producer_tile ? &pre_norm_tile : nullptr, &up_q8);
    }
    if (status == kc::Status::Ok) {
        const kc::Q4Activation* prepared_up =
            up_q8.generation != 0 ? &up_q8 : nullptr;
        status = kc::linear_residual(weights.down.data(), weights.down.type(), up,
                                     seq, hidden, ffn, x, out, &swiglu,
                                     prepared_up);
    }
    return defer.finish(status);
}
}  // namespace instinct::models::qwen38::cuda
