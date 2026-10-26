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
// Per-layer recurrent/KV state. Full-attention layers use `attention`; GDN
// layers use `gdn`. A fresh ModelState starts empty and is filled by the first
// forward call.
struct LayerState {
    FullAttentionState attention;
    GdnState gdn;
};

struct ModelState {
    std::vector<LayerState> layers;
    int length = 0;  // tokens already processed
};

// One full block: attention or GDN, then the SwiGLU MLP. `past` is the number of
// tokens already in `state`; RoPE position for token t is past + t. `scratch` is
// [seq, hidden]; out is [seq, hidden] and may alias x, because the
// attention/GDN stage finishes before the MLP writes out.
void run_layer(const Config& config, const BlockWeights& weights, const float* x, int seq,
               int past, LayerState& state, float* scratch, float* out);

// Prefill/decode model assembly: token embedding -> main blocks -> final RMSNorm
// -> lm_head for the last token.
//
// The stateless forward() runs a full prompt from position 0. The stateful
// forward()/decode() append to a ModelState and support chunked prefill plus
// token-by-token decode. There is no paged KV or batching yet. The GgufModel and
// MappedFile passed to load() must outlive the Model.
class Model {
public:
    static std::optional<Model> load(const loader::GgufModel& model,
                                     const loader::MappedFile& file,
                                     std::string* error = nullptr);

    // Fresh state for this model, with no tokens processed.
    ModelState new_state() const;

    // logits has vocab_size entries; only the last token's logits are written.
    // logits may be null for an intermediate chunk, which skips the final norm
    // and lm_head. The stateless overload starts from position 0 and discards
    // its state.
    bool forward(const std::int32_t* tokens, int seq, float* logits,
                 std::string* error = nullptr) const;
    // Appends seq tokens to `state`; positions continue from state->length.
    bool forward(const std::int32_t* tokens, int seq, ModelState* state, float* logits,
                 std::string* error = nullptr) const;
    // Appends one token to `state`.
    bool decode(std::int32_t token, ModelState* state, float* logits,
                std::string* error = nullptr) const;

    const Config& config() const { return config_; }

    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

private:
    bool run(const std::int32_t* tokens, int seq, ModelState* state, bool retain_state,
             float* logits, std::string* error) const;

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
