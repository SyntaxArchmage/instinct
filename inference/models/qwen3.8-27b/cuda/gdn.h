#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/gdn.h"

#include "kernel/cuda/q4_activation.h"
#include "kernel/cuda/status.h"
#include "runtime/cuda/device_buffer.h"
#include "runtime/cuda/device_matrix.h"

#include <cstddef>
#include <optional>
#include <string>

namespace instinct::models::qwen38::cuda {
// Device-resident GDN weights. The five matrices keep their GGUF types; conv1d,
// dt_bias, a, ssm_norm, and attn_norm are f32.
struct DeviceGdnWeights {
    runtime::cuda::DeviceMatrix wqkv;
    runtime::cuda::DeviceMatrix z;
    runtime::cuda::DeviceMatrix beta;
    runtime::cuda::DeviceMatrix alpha;
    runtime::cuda::DeviceMatrix ssm_out;
    runtime::cuda::DeviceBuffer attn_norm;
    runtime::cuda::DeviceBuffer conv1d;
    runtime::cuda::DeviceBuffer dt_bias;
    runtime::cuda::DeviceBuffer a;
    runtime::cuda::DeviceBuffer ssm_norm;
};

std::optional<DeviceGdnWeights> upload_gdn_weights(const Config& config,
                                                   const GdnWeights& weights,
                                                   std::string* error = nullptr);

// Recurrent state for one GDN layer. Both buffers are zero-initialized on first
// allocation. Their sizes are fixed by the config; a larger request after the
// first use fails rather than silently resetting live state.
struct DeviceGdnState {
    runtime::cuda::DeviceBuffer window;     // [conv_kernel, conv_channels]
    runtime::cuda::DeviceBuffer recurrent;  // [n_v_heads, key_dim, value_dim]

    bool reserve(std::size_t window_values, std::size_t state_values);
};

struct DeviceGdnWorkspace {
    // qkv/convolved rows are [Q | K | V]: Q at offset 0, K at q_dim, V at
    // 2*q_dim, with heads packed at head_k_dim.
    runtime::cuda::DeviceBuffer normed;
    runtime::cuda::DeviceBuffer qkv;
    runtime::cuda::DeviceBuffer convolved;
    runtime::cuda::DeviceBuffer gated;
    runtime::cuda::DeviceBuffer beta;
    runtime::cuda::DeviceBuffer alpha;
    runtime::cuda::DeviceBuffer o;
    // At the prefill width the pre-norm fills this f16 activation tile, which
    // the routed wqkv/z pair consumes instead of staging its own.
    runtime::cuda::DeviceBuffer tile;

    bool reserve(int seq, int hidden, int conv_channels, int d_inner, int n_v_heads);
};

// Projections: the shared norm + wqkv/z/beta/alpha over `seq` rows. The
// workspace's normed/qkv/gated/beta/alpha buffers are written; a batched
// caller may pass seq = group width. The recurrent core stays per sequence.
instinct::kernel::cuda::Status gdn_project(
    const Config& config, const DeviceGdnWeights& weights, const float* x,
    int seq, DeviceGdnWorkspace* workspace);

// Per-sequence recurrent core: conv1d + scan + ssm norm. Reads the projection
// rows (which may live in a batch workspace) and writes `o` [seq * d_inner].
// `ssm_activation` optionally receives the q8 handle of `o` when the
// decode-width epilogue filled it; a zero handle means gdn_out must quantize.
instinct::kernel::cuda::Status gdn_core(
    const Config& config, const DeviceGdnWeights& weights, const float* qkv,
    const float* gated, const float* beta, const float* alpha, int seq,
    int past, DeviceGdnState* state, DeviceGdnWorkspace* workspace, float* o,
    instinct::kernel::cuda::Q4Activation* ssm_activation = nullptr);

// Group core: the conv/scan still run per sequence (their window/recurrent
// state is per sequence), but L2-norm and gated RMS run once over the batch
// rows. `workspace` holds the group projections and receives convolved/o;
// `states[i]`/`pasts[i]` belong to sequence i.
instinct::kernel::cuda::Status gdn_core_batch(
    const Config& config, const DeviceGdnWeights& weights,
    DeviceGdnWorkspace* workspace, DeviceGdnState* const* states,
    const int* pasts, int batch);

// Output projection + residual: [seq, d_inner] -> [seq, hidden], adding x.
// `ssm_activation` optionally names the q8 fill gdn_core made for `o`; it is
// consumed only when live and its min-term plane is part of that fill.
instinct::kernel::cuda::Status gdn_out(
    const Config& config, const DeviceGdnWeights& weights, const float* o,
    int seq, const float* x, float* out,
    const instinct::kernel::cuda::Q4Activation* ssm_activation = nullptr);

// x/out are device [seq, hidden]; out may alias x. `past` continues the conv
// ring and must match the number of tokens already in state. Synchronous.
instinct::kernel::cuda::Status gdn_block(const Config& config,
                                         const DeviceGdnWeights& weights, const float* x,
                                         int seq, int past, DeviceGdnState* state,
                                         DeviceGdnWorkspace* workspace, float* out);
}  // namespace instinct::models::qwen38::cuda
