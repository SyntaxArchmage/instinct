#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/cuda/attention.h"
#include "qwen3.8-27b/cuda/gdn.h"
#include "qwen3.8-27b/cuda/swiglu_mlp.h"

#include "runtime/cuda/device_buffer.h"
#include "runtime/cuda/device_matrix.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace instinct::loader {
class MappedFile;
struct GgufModel;
}  // namespace instinct::loader

namespace instinct::models::qwen38::cuda {
struct DeviceLayerWeights {
    DeviceMlpWeights mlp;
    std::optional<DeviceAttentionWeights> attention;
    std::optional<DeviceGdnWeights> gdn;
};

struct DeviceLayerState {
    DeviceAttentionState attention;
    DeviceGdnState gdn;
};

// Per-session state and scratch. A forward failure after execution starts marks
// the state invalid; callers must create a fresh state instead of retrying.
struct DeviceModelState {
    std::vector<DeviceLayerState> layers;
    int length = 0;
    bool failed = false;

    DeviceMlpWorkspace mlp_workspace;
    DeviceAttentionWorkspace attention_workspace;
    DeviceGdnWorkspace gdn_workspace;
    runtime::cuda::DeviceBuffer hidden_a;
    runtime::cuda::DeviceBuffer hidden_b;
    runtime::cuda::DeviceBuffer tokens;
    runtime::cuda::DeviceBuffer logits;
};

// Fully device-resident main-layer model: embedding, per-layer weights, output
// norm, and lm_head. Q8_0/MTP tensors are not loaded. forward() takes host
// tokens/logits so it matches the frontend Model boundary; tokens and logits
// are staged through per-state device buffers.
class DeviceModel {
public:
    static std::optional<DeviceModel> load(const loader::GgufModel& model,
                                           const loader::MappedFile& file,
                                           std::string* error = nullptr);

    DeviceModelState new_state() const;

    // tokens is host [seq] and must be in [0, vocab). logits is host [vocab] and
    // may be null for an intermediate chunk. Appends seq tokens to `state`.
    bool forward(const std::int32_t* tokens, int seq, DeviceModelState* state,
                 float* logits, std::string* error = nullptr) const;
    bool decode(std::int32_t token, DeviceModelState* state, float* logits,
                std::string* error = nullptr) const;

    const Config& config() const { return config_; }

    DeviceModel(DeviceModel&&) noexcept = default;
    DeviceModel& operator=(DeviceModel&&) noexcept = default;
    DeviceModel(const DeviceModel&) = delete;
    DeviceModel& operator=(const DeviceModel&) = delete;

private:
    DeviceModel() = default;

    Config config_;
    runtime::cuda::DeviceMatrix embedding_;
    runtime::cuda::DeviceMatrix output_;
    runtime::cuda::DeviceBuffer output_norm_;
    std::vector<DeviceLayerWeights> layers_;
};
}  // namespace instinct::models::qwen38::cuda
