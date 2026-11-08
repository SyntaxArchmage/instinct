#include "qwen3.8-27b/cuda/gdn.h"

#include "qwen3.8-27b/error.h"
#include "qwen3.8-27b/gdn.h"

#include "kernel/cuda/conv1d.h"
#include "kernel/cuda/gdn_step.h"
#include "kernel/cuda/l2_normalize.h"
#include "kernel/cuda/linear.h"
#include "kernel/quant.h"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/launch.cuh"

#include <cstddef>
#include <utility>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;
using detail::reject;

std::optional<DeviceGdnWeights> upload_gdn_weights(const Config& config,
                                                   const GdnWeights& weights,
                                                   std::string* error) {
    const auto shape = gdn_state_shape(config, error);
    if (!shape) return std::nullopt;
    const GdnStateShape& dims = *shape;
    if (!kc::linear_supports(weights.wqkv.type) ||
        !kc::linear_supports(weights.z.type) ||
        !kc::linear_supports(weights.beta.type) ||
        !kc::linear_supports(weights.alpha.type) ||
        !kc::linear_supports(weights.ssm_out.type)) {
        return reject(error, "unsupported GDN weight type");
    }

    DeviceGdnWeights result;
    const auto upload_vector = [](runtime::cuda::DeviceBuffer* buffer, const float* data,
                                  int count, const char* name,
                                  std::string* error) -> bool {
        const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(float);
        if (!buffer->allocate(bytes) || !buffer->upload(data, bytes)) {
            fail(error, std::string("cannot upload ") + name);
            return false;
        }
        return true;
    };
    if (!upload_vector(&result.attn_norm, weights.attn_norm, dims.hidden, "attn_norm",
                       error) ||
        !upload_vector(&result.conv1d, weights.conv1d,
                       static_cast<int>(dims.window_values), "conv1d", error) ||
        !upload_vector(&result.dt_bias, weights.dt_bias, dims.n_v_heads, "dt_bias",
                       error) ||
        !upload_vector(&result.a, weights.a, dims.n_v_heads, "a", error) ||
        !upload_vector(&result.ssm_norm, weights.ssm_norm, dims.head_v_dim, "ssm_norm",
                       error)) {
        return std::nullopt;
    }
    if (!result.wqkv.upload(weights.wqkv.data, weights.wqkv.type, dims.conv_channels,
                            dims.hidden)) {
        return reject(error, "cannot upload wqkv");
    }
    if (!result.z.upload(weights.z.data, weights.z.type, dims.d_inner, dims.hidden)) {
        return reject(error, "cannot upload z");
    }
    if (!result.beta.upload(weights.beta.data, weights.beta.type, dims.n_v_heads,
                            dims.hidden)) {
        return reject(error, "cannot upload beta");
    }
    if (!result.alpha.upload(weights.alpha.data, weights.alpha.type, dims.n_v_heads,
                             dims.hidden)) {
        return reject(error, "cannot upload alpha");
    }
    if (!result.ssm_out.upload(weights.ssm_out.data, weights.ssm_out.type, dims.hidden,
                               dims.d_inner)) {
        return reject(error, "cannot upload ssm_out");
    }
    return result;
}

bool DeviceGdnState::reserve(std::size_t window_values, std::size_t state_values) {
    if (window_values == 0 || state_values == 0) return false;
    const std::size_t window_bytes = window_values * sizeof(float);
    const std::size_t state_bytes = state_values * sizeof(float);
    if (window.size() >= window_bytes && recurrent.size() >= state_bytes) return true;
    if (window.size() != 0 || recurrent.size() != 0) return false;
    runtime::cuda::DeviceBuffer next_window;
    runtime::cuda::DeviceBuffer next_recurrent;
    if (!next_window.allocate(window_bytes) || !next_window.zero() ||
        !next_recurrent.allocate(state_bytes) || !next_recurrent.zero()) {
        return false;
    }
    window = std::move(next_window);
    recurrent = std::move(next_recurrent);
    return true;
}

bool DeviceGdnWorkspace::reserve(int seq, int hidden, int conv_channels, int d_inner,
                                 int n_v_heads) {
    if (seq <= 0 || hidden <= 0 || conv_channels <= 0 || d_inner <= 0 ||
        n_v_heads <= 0) {
        return false;
    }
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(seq) * hidden * sizeof(float);
    const std::size_t conv_bytes =
        static_cast<std::size_t>(seq) * conv_channels * sizeof(float);
    const std::size_t inner_bytes =
        static_cast<std::size_t>(seq) * d_inner * sizeof(float);
    const std::size_t head_bytes =
        static_cast<std::size_t>(seq) * n_v_heads * sizeof(float);
    return normed.reserve(hidden_bytes) && qkv.reserve(conv_bytes) &&
           convolved.reserve(conv_bytes) && gated.reserve(inner_bytes) &&
           beta.reserve(head_bytes) && alpha.reserve(head_bytes) &&
           o.reserve(inner_bytes);
}

kc::Status gdn_project(const Config& config, const DeviceGdnWeights& weights,
                       const float* x, int seq, DeviceGdnWorkspace* workspace) {
    if (x == nullptr || workspace == nullptr || seq <= 0) {
        return kc::Status::Error;
    }
    const auto shape = gdn_state_shape(config);
    if (!shape) return kc::Status::Error;
    const GdnStateShape& dims = *shape;
    if (!workspace->reserve(seq, dims.hidden, dims.conv_channels, dims.d_inner,
                            dims.n_v_heads)) {
        return kc::Status::Error;
    }
    float* normed = static_cast<float*>(workspace->normed.data());
    float* qkv = static_cast<float*>(workspace->qkv.data());
    float* gated = static_cast<float*>(workspace->gated.data());
    float* beta = static_cast<float*>(workspace->beta.data());
    float* alpha = static_cast<float*>(workspace->alpha.data());

    kc::DeferSync defer;
    // wqkv/z/beta/alpha share `normed`; one fused norm+quantization feeds all.
    const bool q4_shared =
        weights.wqkv.type() == instinct::kernel::kTypeQ4_0 ||
        weights.z.type() == instinct::kernel::kTypeQ4_0 ||
        weights.beta.type() == instinct::kernel::kTypeQ4_0 ||
        weights.alpha.type() == instinct::kernel::kTypeQ4_0;
    kc::Q4Activation q4;
    const float* attn_norm = static_cast<const float*>(weights.attn_norm.data());
    kc::Status status = kc::rms_norm_q4(x, attn_norm, seq, dims.hidden,
                                       config.rms_epsilon, normed,
                                       q4_shared ? &q4 : nullptr);
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.wqkv.data(), weights.wqkv.type(), normed, seq,
                            dims.conv_channels, dims.hidden, qkv,
                            q4_shared ? &q4 : nullptr);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.z.data(), weights.z.type(), normed, seq,
                            dims.d_inner, dims.hidden, gated,
                            q4_shared ? &q4 : nullptr);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear_sigmoid(weights.beta.data(), weights.beta.type(), normed,
                                    seq, dims.n_v_heads, dims.hidden, beta,
                                    q4_shared ? &q4 : nullptr);
    }
    if (status == kc::Status::Ok) {
        const float* dt_bias = static_cast<const float*>(weights.dt_bias.data());
        const float* a = static_cast<const float*>(weights.a.data());
        status = kc::linear_softplus_affine(weights.alpha.data(),
                                            weights.alpha.type(), normed, seq,
                                            dims.n_v_heads, dims.hidden, dt_bias, a,
                                            alpha, q4_shared ? &q4 : nullptr);
    }
    return defer.finish(status);
}

kc::Status gdn_core(const Config& config, const DeviceGdnWeights& weights,
                    const float* qkv, const float* gated, const float* beta,
                    const float* alpha, int seq, int past, DeviceGdnState* state,
                    DeviceGdnWorkspace* workspace, float* o) {
    if (qkv == nullptr || gated == nullptr || beta == nullptr ||
        alpha == nullptr || o == nullptr || state == nullptr ||
        workspace == nullptr || seq <= 0 || past < 0) {
        return kc::Status::Error;
    }
    const auto shape = gdn_state_shape(config);
    if (!shape) return kc::Status::Error;
    const GdnStateShape& dims = *shape;
    if (!workspace->reserve(seq, dims.hidden, dims.conv_channels, dims.d_inner,
                            dims.n_v_heads) ||
        !state->reserve(dims.window_values, dims.recurrent_values)) {
        return kc::Status::Error;
    }
    float* convolved = static_cast<float*>(workspace->convolved.data());
    float* window = static_cast<float*>(state->window.data());
    float* recurrent = static_cast<float*>(state->recurrent.data());

    kc::DeferSync defer;
    kc::Status status = kc::conv1d_silu(
        qkv, window, static_cast<const float*>(weights.conv1d.data()), seq,
        dims.conv_channels, dims.conv_kernel, past, convolved);
    if (status == kc::Status::Ok) {
        // Rows are [Q | K | V]; Q and K are contiguous head groups.
        status = kc::l2_normalize_heads(convolved, seq, 2 * dims.n_k_heads,
                                        dims.head_k_dim, dims.conv_channels,
                                        config.rms_epsilon);
    }
    if (status == kc::Status::Ok) {
        status = kc::gdn_scan(
            recurrent, convolved, convolved + dims.q_dim,
            convolved + 2 * dims.q_dim, alpha, beta, seq, dims.n_v_heads,
            dims.n_k_heads, dims.head_k_dim, dims.head_v_dim, dims.conv_channels,
            dims.conv_channels, dims.d_inner, o);
    }
    if (status == kc::Status::Ok) {
        status = kc::rms_norm_silu_mul(
            o, static_cast<const float*>(weights.ssm_norm.data()), gated,
            seq * dims.n_v_heads, dims.head_v_dim, config.rms_epsilon, o);
    }
    return defer.finish(status);
}

kc::Status gdn_core_batch(const Config& config, const DeviceGdnWeights& weights,
                          DeviceGdnWorkspace* workspace,
                          DeviceGdnState* const* states, const int* pasts,
                          int batch) {
    if (workspace == nullptr || states == nullptr || pasts == nullptr ||
        batch <= 0) {
        return kc::Status::Error;
    }
    const auto shape = gdn_state_shape(config);
    if (!shape) return kc::Status::Error;
    const GdnStateShape& dims = *shape;
    if (!workspace->reserve(batch, dims.hidden, dims.conv_channels,
                            dims.d_inner, dims.n_v_heads)) {
        return kc::Status::Error;
    }
    float* qkv = static_cast<float*>(workspace->qkv.data());
    float* convolved = static_cast<float*>(workspace->convolved.data());
    float* gated = static_cast<float*>(workspace->gated.data());
    float* beta = static_cast<float*>(workspace->beta.data());
    float* alpha = static_cast<float*>(workspace->alpha.data());
    float* o = static_cast<float*>(workspace->o.data());

    kc::DeferSync defer;
    // The conv ring and recurrent state are per sequence; the remaining
    // row-wise norms have no cross-sequence term and run once over the group.
    kc::Status status = kc::Status::Ok;
    for (int index = 0; index < batch; ++index) {
        const std::size_t qkv_offset =
            static_cast<std::size_t>(index) * dims.conv_channels;
        const std::size_t o_offset =
            static_cast<std::size_t>(index) * dims.d_inner;
        if (states[index] == nullptr) return kc::Status::Error;
        status = kc::conv1d_silu(
            qkv + qkv_offset,
            static_cast<float*>(states[index]->window.data()),
            static_cast<const float*>(weights.conv1d.data()), 1,
            dims.conv_channels, dims.conv_kernel, pasts[index],
            convolved + qkv_offset);
        if (status != kc::Status::Ok) break;
    }
    if (status == kc::Status::Ok) {
        status = kc::l2_normalize_heads(convolved, batch, 2 * dims.n_k_heads,
                                        dims.head_k_dim, dims.conv_channels,
                                        config.rms_epsilon);
    }
    for (int index = 0; status == kc::Status::Ok && index < batch; ++index) {
        const std::size_t qkv_offset =
            static_cast<std::size_t>(index) * dims.conv_channels;
        const std::size_t o_offset =
            static_cast<std::size_t>(index) * dims.d_inner;
        const std::size_t head_offset =
            static_cast<std::size_t>(index) * dims.n_v_heads;
        status = kc::gdn_scan(
            static_cast<float*>(states[index]->recurrent.data()),
            convolved + qkv_offset, convolved + qkv_offset + dims.q_dim,
            convolved + qkv_offset + 2 * dims.q_dim, alpha + head_offset,
            beta + head_offset, 1, dims.n_v_heads, dims.n_k_heads,
            dims.head_k_dim, dims.head_v_dim, dims.conv_channels,
            dims.conv_channels, dims.d_inner, o + o_offset);
    }
    if (status == kc::Status::Ok) {
        status = kc::rms_norm_silu_mul(
            o, static_cast<const float*>(weights.ssm_norm.data()), gated,
            batch * dims.n_v_heads, dims.head_v_dim, config.rms_epsilon, o);
    }
    return defer.finish(status);
}

kc::Status gdn_out(const Config& config, const DeviceGdnWeights& weights,
                   const float* o, int seq, const float* x, float* out) {
    if (o == nullptr || x == nullptr || out == nullptr || seq <= 0) {
        return kc::Status::Error;
    }
    const auto shape = gdn_state_shape(config);
    if (!shape) return kc::Status::Error;
    const GdnStateShape& dims = *shape;
    kc::DeferSync defer;
    const kc::Status status =
        kc::linear_residual(weights.ssm_out.data(), weights.ssm_out.type(), o, seq,
                            dims.hidden, dims.d_inner, x, out);
    return defer.finish(status);
}

kc::Status gdn_block(const Config& config, const DeviceGdnWeights& weights,
                     const float* x, int seq, int past, DeviceGdnState* state,
                     DeviceGdnWorkspace* workspace, float* out) {
    if (x == nullptr || out == nullptr || state == nullptr || workspace == nullptr ||
        seq <= 0 || past < 0) {
        return kc::Status::Error;
    }
    kc::Status status = gdn_project(config, weights, x, seq, workspace);
    if (status != kc::Status::Ok) return status;
    const float* qkv = static_cast<const float*>(workspace->qkv.data());
    const float* gated = static_cast<const float*>(workspace->gated.data());
    const float* beta = static_cast<const float*>(workspace->beta.data());
    const float* alpha = static_cast<const float*>(workspace->alpha.data());
    float* o = static_cast<float*>(workspace->o.data());
    status = gdn_core(config, weights, qkv, gated, beta, alpha, seq, past, state,
                      workspace, o);
    if (status != kc::Status::Ok) return status;
    return gdn_out(config, weights, o, seq, x, out);
}
}  // namespace instinct::models::qwen38::cuda
