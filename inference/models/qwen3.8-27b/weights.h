#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/full_attention.h"
#include "qwen3.8-27b/gdn.h"
#include "qwen3.8-27b/swiglu_mlp.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace instinct::loader {
class MappedFile;
struct GgufModel;
struct GgufTensor;
}  // namespace instinct::loader

namespace instinct::models::qwen38 {
// Resolved tensor metadata for one block: names, ranks and shapes are checked
// against Config, but no payload is read and no f32 storage is allocated. The
// pointers stay valid while the GgufModel lives. This is the reusable plan for
// both the f32 materialization below and a future quantized path.
struct BlockTensors {
    bool full_attention = false;

    const loader::GgufTensor* attn_norm = nullptr;
    const loader::GgufTensor* post_attention_norm = nullptr;
    const loader::GgufTensor* ffn_gate = nullptr;
    const loader::GgufTensor* ffn_up = nullptr;
    const loader::GgufTensor* ffn_down = nullptr;

    // Full attention.
    const loader::GgufTensor* wq = nullptr;
    const loader::GgufTensor* wk = nullptr;
    const loader::GgufTensor* wv = nullptr;
    const loader::GgufTensor* wo = nullptr;
    const loader::GgufTensor* q_norm = nullptr;
    const loader::GgufTensor* k_norm = nullptr;

    // GDN.
    const loader::GgufTensor* wqkv = nullptr;
    const loader::GgufTensor* z = nullptr;
    const loader::GgufTensor* conv1d = nullptr;
    const loader::GgufTensor* beta = nullptr;
    const loader::GgufTensor* alpha = nullptr;
    const loader::GgufTensor* dt_bias = nullptr;
    const loader::GgufTensor* a = nullptr;
    const loader::GgufTensor* ssm_norm = nullptr;
    const loader::GgufTensor* ssm_out = nullptr;
};

// Owns f32 copies of one block's weights. GGUF matrices are quantized; the CPU
// reference blocks consume f32 row-major [out, in]. One block at a time keeps
// the peak near 1.7 GB for Qwen3.8-27B instead of ~108 GB for the whole model.
struct BlockWeights {
    bool full_attention = false;

    // Shared by both block kinds.
    std::vector<float> attn_norm;            // [hidden]
    std::vector<float> post_attention_norm;  // [hidden]
    std::vector<float> gate;                 // [ffn, hidden]  (FFN gate)
    std::vector<float> up;                   // [ffn, hidden]
    std::vector<float> down;                 // [hidden, ffn]

    // Full attention; empty on GDN blocks.
    std::vector<float> wq;      // [2*heads*head_dim, hidden], per head [q | gate]
    std::vector<float> wk;      // [kv_heads*head_dim, hidden]
    std::vector<float> wv;      // [kv_heads*head_dim, hidden]
    std::vector<float> wo;      // [hidden, heads*head_dim]
    std::vector<float> q_norm;  // [head_dim]
    std::vector<float> k_norm;  // [head_dim]

    // GDN; empty on full-attention blocks.
    std::vector<float> wqkv;      // [conv_channels, hidden]
    std::vector<float> z;         // [d_inner, hidden]
    std::vector<float> conv1d;    // [conv_channels, conv_kernel]
    std::vector<float> beta;      // [n_v_heads, hidden]
    std::vector<float> alpha;     // [n_v_heads, hidden]
    std::vector<float> dt_bias;   // [n_v_heads]
    std::vector<float> a;         // [n_v_heads]
    std::vector<float> ssm_norm;  // [head_v_dim]
    std::vector<float> ssm_out;   // [hidden, d_inner]

    // Views for the block functions. attention_view() is only valid when
    // full_attention; gdn_view() only when !full_attention.
    FullAttentionWeights attention_view() const;
    SwiGluWeights mlp_view() const;
    GdnWeights gdn_view() const;
};

// Model-level tensors outside any block. The embedding table and the output
// head stay quantized in the mapping; the embedding is read row by row and the
// head is consumed by the quantized linear operator.
struct ModelTensors {
    const loader::GgufTensor* token_embd = nullptr;
    const loader::GgufTensor* output_norm = nullptr;
    const loader::GgufTensor* output = nullptr;
};

// A tensor still backed by the mapping. Row lookup needs only its data pointer
// and GGML type; no f32 copy is owned.
struct TensorView {
    const std::uint8_t* data = nullptr;
    std::int32_t type = -1;
};

// Resolve token_embd.weight, output_norm.weight and output.weight. Tied
// embeddings (a missing output.weight) are not supported yet.
std::optional<ModelTensors> resolve_model(const loader::GgufModel& model,
                                          const Config& config, std::string* error = nullptr);

// Dequantize the output norm. The [vocab, hidden] lm_head stays quantized in
// the mapping and is consumed through TensorView + the typed linear operator.
std::optional<std::vector<float>> materialize_output_norm(
    const loader::GgufModel& model, const loader::MappedFile& file,
    const ModelTensors& tensors, std::string* error = nullptr);

// Full-attention layer pattern: (layer + 1) % full_attention_interval == 0.
bool is_full_attention_layer(const Config& config, std::uint32_t layer);

// block_count - nextn_predict_layers; 0 when the config is inconsistent.
std::uint32_t main_layer_count(const Config& config);

// Resolve one main layer's tensor names, ranks and shapes. Returns nullopt with
// `error` on a missing/mis-shaped tensor, an unsupported quant type, an
// out-of-range layer, or an MTP layer (the last nextn_predict_layers blocks).
std::optional<BlockTensors> resolve_block(const loader::GgufModel& model,
                                          const Config& config, std::uint32_t layer,
                                          std::string* error = nullptr);

// Read and dequantize the tensors in `tensors` into f32 storage.
std::optional<BlockWeights> materialize_block(const loader::GgufModel& model,
                                              const loader::MappedFile& file,
                                              const BlockTensors& tensors,
                                              std::string* error = nullptr);

// Same as materialize_block, but reuses the vectors already owned by `out`.
// Same-shaped tensors skip the vector zero-fill on subsequent blocks. Fields
// belonging to the other block kind are left in place and never read.
bool materialize_block_into(const loader::GgufModel& model,
                            const loader::MappedFile& file,
                            const BlockTensors& tensors, BlockWeights* out,
                            std::string* error = nullptr);

// resolve_block + materialize_block.
std::optional<BlockWeights> bind_block(const loader::GgufModel& model,
                                       const loader::MappedFile& file,
                                       const Config& config, std::uint32_t layer,
                                       std::string* error = nullptr);
}  // namespace instinct::models::qwen38
