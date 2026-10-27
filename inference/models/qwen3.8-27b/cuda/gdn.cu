#include "qwen3.8-27b/cuda/gdn.h"

#include "qwen3.8-27b/error.h"

#include "kernel/cuda/conv1d.h"
#include "kernel/cuda/elementwise.h"
#include "kernel/cuda/gdn_step.h"
#include "kernel/cuda/l2_normalize.h"
#include "kernel/cuda/linear.h"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/launch.cuh"

#include <cstddef>
#include <utility>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;
using detail::reject;

namespace {
struct GdnDims {
    int hidden = 0;
    int d_inner = 0;
    int head_k_dim = 0;
    int n_k_heads = 0;
    int n_v_heads = 0;
    int conv_kernel = 0;
    int head_v_dim = 0;
    int conv_channels = 0;
    int q_dim = 0;
};

GdnDims gdn_dims(const Config& config) {
    GdnDims dims;
    dims.hidden = static_cast<int>(config.embedding_length);
    dims.d_inner = static_cast<int>(config.ssm_inner_size);
    dims.head_k_dim = static_cast<int>(config.ssm_state_size);
    dims.n_k_heads = static_cast<int>(config.ssm_group_count);
    dims.n_v_heads = static_cast<int>(config.ssm_time_step_rank);
    dims.conv_kernel = static_cast<int>(config.ssm_conv_kernel);
    if (dims.d_inner > 0 && dims.n_v_heads > 0) {
        dims.head_v_dim = dims.d_inner / dims.n_v_heads;
    }
    dims.q_dim = dims.head_k_dim * dims.n_k_heads;
    dims.conv_channels = dims.d_inner + 2 * dims.q_dim;
    return dims;
}

bool valid_dims(const GdnDims& dims) {
    return dims.hidden > 0 && dims.d_inner > 0 && dims.head_k_dim > 0 &&
           dims.n_k_heads > 0 && dims.n_v_heads > 0 && dims.conv_kernel > 0 &&
           dims.d_inner % dims.n_v_heads == 0 && dims.n_v_heads % dims.n_k_heads == 0;
}
}  // namespace

std::optional<DeviceGdnWeights> upload_gdn_weights(const Config& config,
                                                   const GdnWeights& weights,
                                                   std::string* error) {
    const GdnDims dims = gdn_dims(config);
    if (!valid_dims(dims)) return reject(error, "invalid GDN dimensions");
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
                       dims.conv_channels * dims.conv_kernel, "conv1d", error) ||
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

bool DeviceGdnState::reserve(int window_values, int state_values) {
    if (window_values <= 0 || state_values <= 0) return false;
    const std::size_t window_bytes =
        static_cast<std::size_t>(window_values) * sizeof(float);
    const std::size_t state_bytes =
        static_cast<std::size_t>(state_values) * sizeof(float);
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
           o.reserve(inner_bytes) && projected.reserve(hidden_bytes);
}

kc::Status gdn_block(const Config& config, const DeviceGdnWeights& weights,
                     const float* x, int seq, int past, DeviceGdnState* state,
                     DeviceGdnWorkspace* workspace, float* out) {
    if (x == nullptr || out == nullptr || state == nullptr || workspace == nullptr ||
        seq <= 0 || past < 0) {
        return kc::Status::Error;
    }
    const GdnDims dims = gdn_dims(config);
    if (!valid_dims(dims)) return kc::Status::Error;
    if (!workspace->reserve(seq, dims.hidden, dims.conv_channels, dims.d_inner,
                            dims.n_v_heads) ||
        !state->reserve(dims.conv_kernel * dims.conv_channels,
                        dims.n_v_heads * dims.head_k_dim * dims.head_v_dim)) {
        return kc::Status::Error;
    }

    float* normed = static_cast<float*>(workspace->normed.data());
    float* qkv = static_cast<float*>(workspace->qkv.data());
    float* convolved = static_cast<float*>(workspace->convolved.data());
    float* gated = static_cast<float*>(workspace->gated.data());
    float* beta = static_cast<float*>(workspace->beta.data());
    float* alpha = static_cast<float*>(workspace->alpha.data());
    float* o = static_cast<float*>(workspace->o.data());
    float* projected = static_cast<float*>(workspace->projected.data());
    float* window = static_cast<float*>(state->window.data());
    float* recurrent = static_cast<float*>(state->recurrent.data());

    kc::DeferSync defer;
    kc::Status status = kc::rms_norm(
        x, static_cast<const float*>(weights.attn_norm.data()), seq, dims.hidden,
        config.rms_epsilon, normed);
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.wqkv.data(), weights.wqkv.type(), normed, seq,
                            dims.conv_channels, dims.hidden, qkv);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.z.data(), weights.z.type(), normed, seq,
                            dims.d_inner, dims.hidden, gated);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.beta.data(), weights.beta.type(), normed, seq,
                            dims.n_v_heads, dims.hidden, beta);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.alpha.data(), weights.alpha.type(), normed, seq,
                            dims.n_v_heads, dims.hidden, alpha);
    }
    if (status == kc::Status::Ok) {
        status = kc::conv1d(qkv, window,
                            static_cast<const float*>(weights.conv1d.data()), seq,
                            dims.conv_channels, dims.conv_kernel, past, convolved);
    }
    if (status == kc::Status::Ok) {
        status = kc::silu(convolved, seq * dims.conv_channels, convolved);
    }
    if (status == kc::Status::Ok) {
        status = kc::l2_normalize_heads(convolved, seq, dims.n_k_heads, dims.head_k_dim,
                                        dims.conv_channels, config.rms_epsilon);
    }
    if (status == kc::Status::Ok) {
        status = kc::l2_normalize_heads(convolved + dims.q_dim, seq, dims.n_k_heads,
                                        dims.head_k_dim, dims.conv_channels,
                                        config.rms_epsilon);
    }
    if (status == kc::Status::Ok) {
        status = kc::sigmoid(beta, seq * dims.n_v_heads, beta);
    }
    if (status == kc::Status::Ok) {
        status = kc::softplus_affine(alpha,
                                     static_cast<const float*>(weights.dt_bias.data()),
                                     static_cast<const float*>(weights.a.data()), seq,
                                     dims.n_v_heads, alpha);
    }
    if (status == kc::Status::Ok) {
        status = kc::gdn_scan(
            recurrent, convolved, convolved + dims.q_dim,
            convolved + 2 * dims.q_dim, alpha, beta, seq, dims.n_v_heads,
            dims.n_k_heads, dims.head_k_dim, dims.head_v_dim, dims.conv_channels,
            dims.conv_channels, dims.d_inner, o);
    }
    if (status == kc::Status::Ok) {
        status = kc::rms_norm(o, static_cast<const float*>(weights.ssm_norm.data()),
                              seq * dims.n_v_heads, dims.head_v_dim,
                              config.rms_epsilon, o);
    }
    if (status == kc::Status::Ok) {
        status = kc::silu(gated, seq * dims.d_inner, gated);
    }
    if (status == kc::Status::Ok) {
        status = kc::mul(o, gated, seq * dims.d_inner, gated);
    }
    if (status == kc::Status::Ok) {
        status = kc::linear(weights.ssm_out.data(), weights.ssm_out.type(), gated, seq,
                            dims.hidden, dims.d_inner, projected);
    }
    if (status == kc::Status::Ok) {
        status = kc::residual_add(x, projected, seq * dims.hidden, out);
    }
    return defer.finish(status);
}
}  // namespace instinct::models::qwen38::cuda
