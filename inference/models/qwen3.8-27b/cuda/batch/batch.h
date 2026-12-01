#pragma once

#include "qwen3.8-27b/cuda/attention.h"
#include "qwen3.8-27b/cuda/gdn.h"
#include "qwen3.8-27b/cuda/swiglu_mlp.h"

#include "runtime/cuda/device_buffer.h"
#include "kernel/cuda/megakernel.h"

#include <cstdint>
#include <vector>

namespace instinct::models::qwen38::cuda {

struct DeviceModelState;

// Per-batch scratch for one decode step over independent sequences.
//
// Attention/GDN state (KV cache, recurrent state) lives in each
// DeviceModelState; the row-wise projections and the group cores consume the
// whole batch so each weight is read once per step instead of once per
// sequence. This is the first serving-batching path: it removes the repeated
// weight pass that dominates multi-session decode without requiring a fused
// whole-model kernel.
struct DeviceBatchState {
    runtime::cuda::DeviceBuffer tokens;     // [batch] int32
    runtime::cuda::DeviceBuffer hidden;     // [batch, hidden]
    runtime::cuda::DeviceBuffer post_attn;  // [batch, hidden]
    runtime::cuda::DeviceBuffer normed;     // [batch, hidden]
    runtime::cuda::DeviceBuffer logits;     // [batch, vocab]
    // Greedy-tail output: [batch] token ids (-1 for a non-finite row).
    runtime::cuda::DeviceBuffer argmax;
    DeviceMlpWorkspace mlp_workspace;
    // GDN row-wise projections for the whole group; the recurrent core and
    // ssm_out run as group kernels, bitwise with per-sequence calls.
    DeviceGdnWorkspace gdn_workspace;
    // Per-layer state pointers and the run-wide position cursors for the group
    // GDN/attention cores.
    std::vector<DeviceGdnState*> gdn_states;
    std::vector<DeviceAttentionState*> attention_states;
    std::vector<int> pasts;
    // Group-core observability, reset at the start of every decode step: one
    // GDN and one attention group call per layer of that kind. A regression
    // that looped over sequences with the per-sequence block would show up as
    // batch times the layer count here instead of the layer count.
    int gdn_group_calls = 0;
    int attention_group_calls = 0;
    // Full-attention q/k/v projections and group core for the batch; q, rope
    // tables and attn land in attention_workspace.
    DeviceAttentionWorkspace attention_workspace;
    runtime::cuda::DeviceBuffer attention_k;
    runtime::cuda::DeviceBuffer attention_v;
    // Opt-in persistent decode: task descriptors, per-layer sequence pointers,
    // the gate intermediate and a canonical f32 view of q8-rounded activations.
    runtime::cuda::DeviceBuffer mega_program;
    runtime::cuda::DeviceBuffer mega_sequences;
    runtime::cuda::DeviceBuffer mega_gate;
    runtime::cuda::DeviceBuffer mega_quantized;
    instinct::kernel::cuda::MegaLaunchInfo mega_launch;
    // Profiling hooks of both megakernel paths. A positive limit launches only the first `limit`
    // instructions of the decode program (outputs are then incomplete; timing prefixes only).
    // `mega_op_codes` holds the MegaOp value of every planned instruction of the last decode.
    int mega_instruction_limit = 0;
    bool mega_record_ops = false;
    std::vector<int> mega_op_codes;
};

}  // namespace instinct::models::qwen38::cuda
