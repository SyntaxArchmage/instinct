#pragma once

#include "qwen3.8-27b/weights.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace instinct::loader {
class MappedFile;
struct GgufModel;
}  // namespace instinct::loader

namespace instinct::models::qwen38 {
// One full block: attention or GDN, then the SwiGLU MLP. `scratch` is
// [seq, hidden]; out is [seq, hidden] and may alias x, because the
// attention/GDN stage finishes before the MLP writes out.
void run_layer(const Config& config, const BlockWeights& weights, const float* x,
               const int* positions, int seq, float* scratch, float* out);

// Prefill-only model assembly: token embedding -> main blocks streamed in and
// out -> final RMSNorm -> lm_head for the last token.
//
// Each forward binds one block at a time, so the f32 weight peak stays near one
// block plus the output head. There is no KV cache and no sampling yet; every
// call starts from position 0 and writes vocab_size logits for the last token.
// The GgufModel and MappedFile passed to load() must outlive the Model.
class Model {
public:
    static std::optional<Model> load(const loader::GgufModel& model,
                                     const loader::MappedFile& file,
                                     std::string* error = nullptr);

    bool forward(const std::int32_t* tokens, int seq, float* logits,
                 std::string* error = nullptr) const;

    const Config& config() const { return config_; }

    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

private:
    Model() = default;

    const loader::GgufModel* model_ = nullptr;
    const loader::MappedFile* file_ = nullptr;
    Config config_;
    ModelTensors model_tensors_;
    const std::uint8_t* embedding_data_ = nullptr;
    std::vector<BlockTensors> blocks_;
    std::vector<float> output_norm_;
    std::vector<float> output_head_;
};
}  // namespace instinct::models::qwen38
