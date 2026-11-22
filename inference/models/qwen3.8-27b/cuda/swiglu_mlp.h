#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/swiglu_mlp.h"

#include "kernel/cuda/status.h"
#include "runtime/cuda/device_buffer.h"
#include "runtime/cuda/device_matrix.h"

#include <optional>
#include <string>

namespace instinct::models::qwen38::cuda {
// Device-resident SwiGLU FFN weights: gate/up are [ffn, hidden], down is
// [hidden, ffn], and norm is [hidden].
struct DeviceMlpWeights {
    runtime::cuda::DeviceMatrix gate;
    runtime::cuda::DeviceMatrix up;
    runtime::cuda::DeviceMatrix down;
    runtime::cuda::DeviceBuffer norm;
};

std::optional<DeviceMlpWeights> upload_mlp_weights(const Config& config,
                                                   const SwiGluWeights& weights,
                                                   std::string* error = nullptr);

// Reusable device buffers for one MLP block. `reserve` grows for a larger seq
// and keeps smaller calls valid. The gate output is not materialized: the fused
// gate/up entry hands its swiglu result to the down row as an f16 activation.
// `tile` is the pre-norm's f16 activation tile at the prefill width, which the
// routed gate/up pair consumes instead of staging its own.
struct DeviceMlpWorkspace {
    runtime::cuda::DeviceBuffer normed;
    runtime::cuda::DeviceBuffer up;
    runtime::cuda::DeviceBuffer tile;

    bool reserve(int seq, int hidden, int ffn);
};

// Post-attention norm, SwiGLU FFN, residual add. x/out are device
// [seq, hidden]; out may alias x. Synchronous.
instinct::kernel::cuda::Status swiglu_mlp_block(const Config& config,
                                                const DeviceMlpWeights& weights,
                                                const float* x, int seq,
                                                DeviceMlpWorkspace* workspace, float* out);
}  // namespace instinct::models::qwen38::cuda
