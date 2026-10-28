#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/full_attention.h"

#include "kernel/cuda/status.h"
#include "runtime/cuda/device_buffer.h"
#include "runtime/cuda/device_matrix.h"

#include <optional>
#include <string>

namespace instinct::models::qwen38::cuda {
// Device-resident full-attention weights. wq/wk/wv/wo keep their GGUF types;
// the three norm vectors are f32.
struct DeviceAttentionWeights {
    runtime::cuda::DeviceMatrix wq;
    runtime::cuda::DeviceMatrix wk;
    runtime::cuda::DeviceMatrix wv;
    runtime::cuda::DeviceMatrix wo;
    runtime::cuda::DeviceBuffer attn_norm;
    runtime::cuda::DeviceBuffer q_norm;
    runtime::cuda::DeviceBuffer k_norm;
};

std::optional<DeviceAttentionWeights> upload_attention_weights(
    const Config& config, const FullAttentionWeights& weights,
    std::string* error = nullptr);

// Dense device KV cache for one full-attention layer. Rows are
// [tokens, kv_heads, head_dim]; the caller's `past` is the single cursor.
struct DeviceAttentionState {
    runtime::cuda::DeviceBuffer k;
    runtime::cuda::DeviceBuffer v;
    int capacity = 0;
    int kv_dim = 0;

    bool reserve(int total, int kv_dim, int past);
};

// Reusable per-call buffers. The rope table cache is cross-call state owned by
// this workspace; it assumes a single default stream and a single session
// driving forward at a time.
struct DeviceAttentionWorkspace {
    runtime::cuda::DeviceBuffer normed;
    runtime::cuda::DeviceBuffer qg;
    runtime::cuda::DeviceBuffer q;
    runtime::cuda::DeviceBuffer attn;
    runtime::cuda::DeviceBuffer cos_table;
    runtime::cuda::DeviceBuffer sin_table;
    // Decode split-KV online-softmax partials; grow-only scratch.
    runtime::cuda::DeviceBuffer split_partials;
    // Cache key for the per-forward rope tables shared across layers.
    int rope_position = -1;
    int rope_tokens = 0;
    int rope_rot = 0;
    float rope_freq_base = 0.0f;

    bool reserve(int seq, int hidden, int q_dim, int half_rot);
};

// x/out are device [seq, hidden]; out may alias x. `past` is the KV cursor of
// the first new token; RoPE uses `position` (absolute, defaults to past) so an
// MTP draft cache can hold only draft tokens while keeping main-sequence
// positions. Synchronous.
instinct::kernel::cuda::Status full_attention_block(
    const Config& config, const DeviceAttentionWeights& weights, const float* x,
    int seq, int past, DeviceAttentionState* state,
    DeviceAttentionWorkspace* workspace, float* out, int position = -1);
}  // namespace instinct::models::qwen38::cuda
