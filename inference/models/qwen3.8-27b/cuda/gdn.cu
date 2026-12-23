#include "qwen3.8-27b/cuda/gdn.h"

#include "qwen3.8-27b/error.h"
#include "qwen3.8-27b/gdn.h"

#include "kernel/cuda/batch_limits.h"
#include "kernel/cuda/conv1d.h"
#include "kernel/cuda/gdn_step.h"
#include "kernel/cuda/l2_normalize.h"
#include "kernel/cuda/linear.h"
#include "kernel/quant.h"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/launch.cuh"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;
using detail::reject;

namespace {
// The deployed prefill chunk width: the plan rows' exact seq, where the
// pre-norm and the gated RMS epilogue fill their f16 activation tiles.
constexpr int kPrefillTile = 128;
}  // namespace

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
    // The pre-norm fills [seq, hidden] and the prefill gated RMS epilogue
    // refills [seq, d_inner]; the wider of the two serves both.
    const std::size_t tile_dim = hidden > d_inner ? hidden : d_inner;
    const std::size_t tile_bytes =
        static_cast<std::size_t>(seq) * tile_dim * sizeof(std::uint16_t);
    return normed.reserve(hidden_bytes) && qkv.reserve(conv_bytes) &&
           convolved.reserve(conv_bytes) && gated.reserve(inner_bytes) &&
           beta.reserve(head_bytes) && alpha.reserve(head_bytes) &&
           o.reserve(inner_bytes) && tile.reserve(tile_bytes);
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
    // At the plan's prefill tile and at the seq 32 partial chunk the routed
    // wqkv/z pair reads its activation as an f16 tile, so the pre-norm fills
    // that tile and skips the q8 workspace when the pair was the fill's only
    // consumer; the pair then skips its own staging pass. A narrow Q4_0
    // beta/alpha row keeps the q8 fill. Any other width or type keeps today's
    // q8 fill and staging byte for byte.
    const bool wide_tile =
        (seq == kPrefillTile || seq == 32) &&
        weights.wqkv.type() == instinct::kernel::kTypeQ4_0 &&
        weights.z.type() == instinct::kernel::kTypeQ4_0;
    const bool narrow_q4 =
        weights.beta.type() == instinct::kernel::kTypeQ4_0 ||
        weights.alpha.type() == instinct::kernel::kTypeQ4_0;
    const bool q8_fill = q4_shared && (!wide_tile || narrow_q4);
    kc::Q4Activation q4;
    // The pre-norm writes its tile into the caller-owned buffer; the producer
    // stamps the handle's shape.
    kc::F16Activation pre_norm_tile;
    pre_norm_tile.data = wide_tile ? workspace->tile.data() : nullptr;
    const float* attn_norm = static_cast<const float*>(weights.attn_norm.data());
    kc::Status status = kc::rms_norm_q4(
        x, attn_norm, seq, dims.hidden, config.rms_epsilon, normed,
        q8_fill ? &q4 : nullptr, wide_tile ? &pre_norm_tile : nullptr);
    if (status == kc::Status::Ok) {
        // wqkv, z and the beta/alpha pair share `normed`; the entry fuses the
        // three into one decode-width launch and stays their exact drop-in for
        // every other width and type.
        const float* dt_bias = static_cast<const float*>(weights.dt_bias.data());
        const float* a = static_cast<const float*>(weights.a.data());
        status = kc::linear_q4_pair_narrow_pair(
            weights.wqkv.data(), weights.z.data(), weights.beta.data(),
            weights.alpha.data(), weights.wqkv.type(), weights.z.type(),
            weights.beta.type(), normed, seq, dims.conv_channels, dims.d_inner,
            dims.n_v_heads, dims.hidden, dt_bias, a, qkv, gated, beta, alpha,
            q8_fill ? &q4 : nullptr,
            wide_tile ? &pre_norm_tile : nullptr);
    }
    return defer.finish(status);
}

kc::Status gdn_core(const Config& config, const DeviceGdnWeights& weights,
                    const float* qkv, const float* gated, const float* beta,
                    const float* alpha, int seq, int past, DeviceGdnState* state,
                    DeviceGdnWorkspace* workspace, float* o,
                    kc::Q4Activation* ssm_activation, kc::F16Activation* ssm_tile) {
    if (ssm_activation != nullptr) *ssm_activation = {};
    if (ssm_tile != nullptr) *ssm_tile = {};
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
    // Rows are [Q | K | V]; Q and K are contiguous head groups. The decode
    // width and the deployed prefill shape run the conv and that head
    // normalization in one launch (the pair's bitwise drop-in); every other
    // width keeps the two launches.
    const float* conv1d = static_cast<const float*>(weights.conv1d.data());
    const int qk_heads = 2 * dims.n_k_heads;
    const int normalized = qk_heads * dims.head_k_dim;
    kc::Status status;
    if (seq == 1 &&
        kc::conv1d_silu_l2_supported(dims.conv_channels, dims.conv_kernel,
                                     qk_heads, dims.head_k_dim)) {
        status = kc::conv1d_silu_l2(qkv, window, conv1d, dims.conv_channels,
                                    dims.conv_kernel, past, convolved, qk_heads,
                                    dims.head_k_dim, config.rms_epsilon);
    } else if (seq > 1 && dims.conv_channels == 10240 &&
               dims.conv_kernel == 4 && dims.head_k_dim == kc::kConv1dL2HeadDim &&
               normalized == 4096 &&
               kc::conv1d_silu_l2_prefill_supported(
                   dims.conv_channels, dims.conv_kernel, qk_heads,
                   dims.head_k_dim)) {
        status = kc::conv1d_silu_l2_prefill(
            qkv, window, conv1d, seq, dims.conv_channels, dims.conv_kernel, past,
            convolved, qk_heads, dims.head_k_dim, config.rms_epsilon);
    } else {
        status = kc::conv1d_silu(qkv, window, conv1d, seq, dims.conv_channels,
                                 dims.conv_kernel, past, convolved);
        if (status == kc::Status::Ok) {
            status = kc::l2_normalize_heads(convolved, seq, qk_heads,
                                            dims.head_k_dim, dims.conv_channels,
                                            config.rms_epsilon);
        }
    }
    if (status == kc::Status::Ok) {
        status = kc::gdn_scan(
            recurrent, convolved, convolved + dims.q_dim,
            convolved + 2 * dims.q_dim, alpha, beta, seq, dims.n_v_heads,
            dims.n_k_heads, dims.head_k_dim, dims.head_v_dim, dims.conv_channels,
            dims.conv_channels, dims.d_inner, o, state->scan_input());
        state->scan_source.reset();
    }
    if (status == kc::Status::Ok) {
        // Decode width: the gate-norm epilogue also fills the q8 workspace for
        // the ssm_out row it writes, so the Q5_K projection below consumes it
        // as a prepared activation instead of quantizing the row again.
        // Prefill tile and seq 32 partial width: the epilogue fills the
        // caller-owned f16 tile instead, so ssm_out skips its staging pass.
        // Every other width (and a caller that does not ask for either handle)
        // keeps the plain epilogue.
        const float* ssm_norm = static_cast<const float*>(weights.ssm_norm.data());
        const int rows = seq * dims.n_v_heads;
        const bool prefill_tile = seq == kPrefillTile || seq == 32;
        if (ssm_activation != nullptr && !prefill_tile &&
            kc::rms_norm_silu_mul_q8_supported(rows, dims.head_v_dim)) {
            std::uint64_t generation = 0;
            status = kc::rms_norm_silu_mul_q8(o, ssm_norm, gated, rows,
                                              dims.head_v_dim, config.rms_epsilon,
                                              o, &generation);
            if (status == kc::Status::Ok) {
                ssm_activation->seq = seq;
                ssm_activation->in_dim = dims.d_inner;
                ssm_activation->generation = generation;
                ssm_activation->with_terms = true;
            }
        } else if (ssm_tile != nullptr && prefill_tile &&
                   kc::rms_norm_silu_mul_q8_supported(rows, dims.head_v_dim)) {
            // The tile covers [seq, d_inner] exactly like the ssm_out staging
            // pass over the rows the epilogue writes. When the routed Q5_K
            // residual arm owns the tile, skip the dead f32 row store; any
            // other route still needs the f32 rows for gdn_out.
            const bool tile_owned = kc::linear_residual_consumes_f16_tile(
                weights.ssm_out.type(), seq, dims.hidden, dims.d_inner);
            void* tile_data = workspace->tile.data();
            status = kc::rms_norm_silu_mul_f16(
                o, ssm_norm, gated, rows, dims.head_v_dim, config.rms_epsilon,
                tile_owned ? nullptr : o, tile_data);
            if (status == kc::Status::Ok) {
                ssm_tile->seq = seq;
                ssm_tile->in_dim = dims.d_inner;
                ssm_tile->data = tile_data;
            }
        } else {
            status = kc::rms_norm_silu_mul(o, ssm_norm, gated, rows,
                                           dims.head_v_dim, config.rms_epsilon, o);
        }
    }
    return defer.finish(status);
}

kc::Status gdn_core_batch(const Config& config, const DeviceGdnWeights& weights,
                          DeviceGdnWorkspace* workspace,
                          DeviceGdnState* const* states, const int* pasts,
                          int batch, kc::Q4Activation* ssm_activation) {
    if (ssm_activation != nullptr) *ssm_activation = {};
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
    if (batch > kc::kBatchKernelMax) return kc::Status::Error;
    float* windows[kc::kBatchKernelMax];
    float* state_ptrs[kc::kBatchKernelMax];
    const float* inputs[kc::kBatchKernelMax];
    int past_values[kc::kBatchKernelMax];
    for (int index = 0; index < batch; ++index) {
        if (states[index] == nullptr) return kc::Status::Error;
        windows[index] = static_cast<float*>(states[index]->window.data());
        state_ptrs[index] = static_cast<float*>(states[index]->recurrent.data());
        inputs[index] = states[index]->scan_input();
        past_values[index] = pasts[index];
    }
    // One conv grid and one scan grid cover every sequence; the conv ring and
    // recurrent state pointers are per sequence. On the deployed batched decode
    // shape the conv and Q/K head l2 normalization fuse into one launch; every
    // other shape keeps the two kernels.
    const int qk_heads = 2 * dims.n_k_heads;
    kc::Status status;
    if (kc::conv1d_silu_l2_batch_supported(1, dims.conv_channels,
                                           dims.conv_kernel, qk_heads,
                                           dims.head_k_dim)) {
        status = kc::conv1d_silu_l2_batch(
            qkv, windows, static_cast<const float*>(weights.conv1d.data()), 1,
            dims.conv_channels, dims.conv_kernel, past_values, batch, convolved,
            qk_heads, dims.head_k_dim, config.rms_epsilon);
    } else {
        status = kc::conv1d_silu_batch(
            qkv, windows, static_cast<const float*>(weights.conv1d.data()), 1,
            dims.conv_channels, dims.conv_kernel, past_values, batch, convolved);
        if (status == kc::Status::Ok) {
            status = kc::l2_normalize_heads(convolved, batch, qk_heads,
                                            dims.head_k_dim, dims.conv_channels,
                                            config.rms_epsilon);
        }
    }
    if (status == kc::Status::Ok) {
        status = kc::gdn_scan_batch(
            state_ptrs, convolved, convolved + dims.q_dim,
            convolved + 2 * dims.q_dim, alpha, beta, batch, 1, dims.n_v_heads,
            dims.n_k_heads, dims.head_k_dim, dims.head_v_dim,
            dims.conv_channels, dims.conv_channels, dims.d_inner, o, inputs);
        for (int index = 0; index < batch; ++index) {
            states[index]->scan_source.reset();
        }
    }
    if (status == kc::Status::Ok) {
        const float* ssm_norm = static_cast<const float*>(weights.ssm_norm.data());
        const int rows = batch * dims.n_v_heads;
        if (ssm_activation != nullptr &&
            kc::rms_norm_silu_mul_q8_supported(rows, dims.head_v_dim)) {
            std::uint64_t generation = 0;
            status = kc::rms_norm_silu_mul_q8(o, ssm_norm, gated, rows,
                                              dims.head_v_dim, config.rms_epsilon,
                                              o, &generation);
            if (status == kc::Status::Ok) {
                ssm_activation->seq = batch;
                ssm_activation->in_dim = dims.d_inner;
                ssm_activation->generation = generation;
                ssm_activation->with_terms = true;
            }
        } else {
            status = kc::rms_norm_silu_mul(o, ssm_norm, gated, rows,
                                           dims.head_v_dim, config.rms_epsilon, o);
        }
    }
    return defer.finish(status);
}

kc::Status gdn_out(const Config& config, const DeviceGdnWeights& weights,
                   const float* o, int seq, const float* x, float* out,
                   const kc::Q4Activation* ssm_activation,
                   const kc::F16Activation* ssm_tile) {
    if (o == nullptr || x == nullptr || out == nullptr || seq <= 0) {
        return kc::Status::Error;
    }
    const auto shape = gdn_state_shape(config);
    if (!shape) return kc::Status::Error;
    const GdnStateShape& dims = *shape;
    kc::DeferSync defer;
    // A zero handle means the epilogue did not fill the workspace; hand null so
    // the projection quantizes the row itself. The f16 tile follows the same
    // rule: the routed arm ignores a dead or mismatched handle and stages.
    const kc::Q4Activation* prepared =
        ssm_activation != nullptr && ssm_activation->generation != 0
            ? ssm_activation
            : nullptr;
    const kc::Status status = kc::linear_residual(
        weights.ssm_out.data(), weights.ssm_out.type(), o, seq, dims.hidden,
        dims.d_inner, x, out, ssm_tile, prepared);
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
    kc::Q4Activation ssm_activation;
    kc::F16Activation ssm_tile;
    status = gdn_core(config, weights, qkv, gated, beta, alpha, seq, past, state,
                      workspace, o, &ssm_activation, &ssm_tile);
    if (status != kc::Status::Ok) return status;
    return gdn_out(config, weights, o, seq, x, out, &ssm_activation, &ssm_tile);
}
}  // namespace instinct::models::qwen38::cuda
