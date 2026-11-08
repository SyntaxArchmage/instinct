#pragma once

#include "qwen3.8-27b/cuda/attention.h"
#include "qwen3.8-27b/cuda/gdn.h"
#include "qwen3.8-27b/cuda/swiglu_mlp.h"

#include "runtime/cuda/device_buffer.h"

#include <cstdint>
#include <vector>

namespace instinct::models::qwen38::cuda {

struct DeviceModelState;

// Per-batch scratch for one decode step over independent sequences.
//
// Attention/GDN still run per sequence (their KV/GDN state lives in each
// DeviceModelState); the row-wise MLP and lm_head see one [batch, hidden]
// activation, so their weights are read once per step instead of once per
// sequence. This is the first serving-batching path: it removes the repeated
// weight pass that dominates multi-session decode without requiring a fused
// whole-model kernel.
struct DeviceBatchState {
    runtime::cuda::DeviceBuffer tokens;     // [batch] int32
    runtime::cuda::DeviceBuffer hidden;     // [batch, hidden]
    runtime::cuda::DeviceBuffer post_attn;  // [batch, hidden]
    runtime::cuda::DeviceBuffer normed;     // [batch, hidden]
    runtime::cuda::DeviceBuffer logits;     // [batch, vocab]
    DeviceMlpWorkspace mlp_workspace;
    // GDN row-wise projections for the whole group; the recurrent core and
    // ssm_out stay per sequence so greedy parity is preserved.
    DeviceGdnWorkspace gdn_workspace;
    // Per-layer state pointers and the run-wide past cursors for gdn_core_batch.
    std::vector<DeviceGdnState*> gdn_states;
    std::vector<int> gdn_pasts;
    // Full-attention q/k/v projections for the group; the RoPE/attention core
    // and output projection stay per sequence.
    DeviceAttentionWorkspace attention_workspace;
    runtime::cuda::DeviceBuffer attention_k;
    runtime::cuda::DeviceBuffer attention_v;
};

}  // namespace instinct::models::qwen38::cuda
