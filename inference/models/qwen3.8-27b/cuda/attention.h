#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/full_attention.h"

#include "kernel/cuda/status.h"
#include "runtime/cuda/device_buffer.h"
#include "runtime/cuda/device_matrix.h"

#include <optional>
#include <string>
#include <vector>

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
    // Staging for the enqueued table uploads over the reserved rows; it is
    // overwritten only by a later rebuild, after the previous chain's sync.
    std::vector<float> cos_host;
    std::vector<float> sin_host;
    // Decode split-KV online-softmax partials; grow-only scratch.
    runtime::cuda::DeviceBuffer split_partials;
    // Cache key for the rope tables shared across layers: the positions the
    // tables were built for.
    std::vector<int> rope_positions;
    int rope_rot = 0;
    float rope_freq_base = 0.0f;

    bool reserve(int seq, int hidden, int q_dim, int half_rot);
};

// Row-wise projections: pre-norm + wq/wk/wv over `seq` rows. The projected qg
// lands in workspace->qg; k/v are [seq, kv_dim] (a serial block points them at
// the state's new KV rows, a batch caller at scratch). A group caller may use
// seq = group width and follow with attention_core_batch.
instinct::kernel::cuda::Status attention_project(
    const Config& config, const DeviceAttentionWeights& weights, const float* x,
    int seq, DeviceAttentionWorkspace* workspace, float* k, float* v);

// Per-sequence core: q/k norm, RoPE, attention, sigmoid gate. k/v must already
// contain the new rows at `past`; qg is one sequence's [2*q_dim]. Writes attn
// [seq, q_dim].
instinct::kernel::cuda::Status attention_core(
    const Config& config, const DeviceAttentionWeights& weights,
    const float* qg, int seq, int past, int position, DeviceAttentionState* state,
    DeviceAttentionWorkspace* workspace, float* attn);

// Group core for a decode step: q/k norm and RoPE over the group rows, one
// batched attention launch for the sequences still below split-KV depth, one
// group split/combine launch for deeper sequences, and one group sigmoid gate.
// qg is [batch, 2*q_dim] and k/v are the group's newly projected [batch, kv_dim]
// rows, copied into each sequence's cache at its position cursor. Writes
// workspace->attn [batch, q_dim]. Each sequence uses the same attention path
// its serial core would, so batch and serial stay bitwise.
instinct::kernel::cuda::Status attention_core_batch(
    const Config& config, const DeviceAttentionWeights& weights, const float* qg,
    float* k, const float* v, DeviceAttentionState* const* states,
    const int* positions, int batch, DeviceAttentionWorkspace* workspace);

// Output projection + residual: [seq, q_dim] -> [seq, hidden], adding x.
instinct::kernel::cuda::Status attention_out(
    const Config& config, const DeviceAttentionWeights& weights,
    const float* attn, int seq, const float* x, float* out);

// x/out are device [seq, hidden]; out may alias x. `past` is the KV cursor of
// the first new token; RoPE uses `position` (absolute, defaults to past) so an
// MTP draft cache can hold only draft tokens while keeping main-sequence
// positions. Synchronous.
instinct::kernel::cuda::Status full_attention_block(
    const Config& config, const DeviceAttentionWeights& weights, const float* x,
    int seq, int past, DeviceAttentionState* state,
    DeviceAttentionWorkspace* workspace, float* out, int position = -1);
}  // namespace instinct::models::qwen38::cuda
