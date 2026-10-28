#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/full_attention.h"
#include "qwen3.8-27b/gdn.h"
#include "qwen3.8-27b/matrix.h"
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

// Owns f32 copies of one block's small weights and keeps the block matrices as
// views into the mapping. All three block kinds consume typed MatrixViews; only
// norms and small vectors are copied. The reused object holds both block kinds,
// well under 1 MB of f32 storage instead of ~108 GB for the whole model.
struct BlockWeights {
    bool full_attention = false;

    // Shared by both block kinds.
    std::vector<float> attn_norm;            // [hidden]
    std::vector<float> post_attention_norm;  // [hidden]
    MatrixView gate;                         // [ffn, hidden]  (FFN gate)
    MatrixView up;                           // [ffn, hidden]
    MatrixView down;                         // [hidden, ffn]

    // Full attention; unused on GDN blocks.
    MatrixView wq;              // [2*heads*head_dim, hidden], per head [q | gate]
    MatrixView wk;              // [kv_heads*head_dim, hidden]
    MatrixView wv;              // [kv_heads*head_dim, hidden]
    MatrixView wo;              // [hidden, heads*head_dim]
    std::vector<float> q_norm;  // [head_dim]
    std::vector<float> k_norm;  // [head_dim]

    // GDN; unused on full-attention blocks.
    MatrixView wqkv;              // [conv_channels, hidden]
    MatrixView z;                 // [d_inner, hidden]
    std::vector<float> conv1d;    // [conv_channels, conv_kernel]
    MatrixView beta;              // [n_v_heads, hidden]
    MatrixView alpha;             // [n_v_heads, hidden]
    std::vector<float> dt_bias;   // [n_v_heads]
    std::vector<float> a;         // [n_v_heads]
    std::vector<float> ssm_norm;  // [head_v_dim]
    MatrixView ssm_out;           // [hidden, d_inner]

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

// Resolve token_embd.weight, output_norm.weight and output.weight. Tied
// embeddings (a missing output.weight) are not supported yet.
std::optional<ModelTensors> resolve_model(const loader::GgufModel& model,
                                          const Config& config, std::string* error = nullptr);

// Dequantize the output norm. The [vocab, hidden] lm_head stays quantized in
// the mapping and is consumed through MatrixView + the typed linear operator.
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

// Fill `out` from a resolved block plan: bind the FFN matrix views and
// dequantize the remaining small tensors into f32 storage. Vectors already
// owned by `out` are reused; same-shaped tensors skip the zero-fill. FFN views
// are repointed; fields belonging to the other block kind are left in place and
// never read. The returned views borrow from `file`.
bool bind_block_into(const loader::GgufModel& model, const loader::MappedFile& file,
                     const BlockTensors& tensors, BlockWeights* out,
                     std::string* error = nullptr);

// resolve_block + bind_block_into.
std::optional<BlockWeights> bind_block(const loader::GgufModel& model,
                                       const loader::MappedFile& file,
                                       const Config& config, std::uint32_t layer,
                                       std::string* error = nullptr);

// MTP (nextn) layer: the layer after the main blocks. It is always a
// full-attention block — the (layer + 1) % interval rule does not apply — and
// adds the nextn norms and the concat projection around it. The token embedding
// and lm_head come from the main model; the nextn embed/head overrides in the
// reference are not resolved because this checkpoint has none.
struct MtpTensors {
    BlockTensors block;
    const loader::GgufTensor* eh_proj = nullptr;           // [2*hidden, hidden]
    const loader::GgufTensor* enorm = nullptr;             // [hidden]
    const loader::GgufTensor* hnorm = nullptr;             // [hidden]
    const loader::GgufTensor* shared_head_norm = nullptr;  // [hidden]
};

struct MtpWeights {
    BlockWeights block;
    MatrixView eh_proj;                  // [hidden, 2*hidden]
    std::vector<float> enorm;            // [hidden]
    std::vector<float> hnorm;            // [hidden]
    std::vector<float> shared_head_norm; // [hidden]
};

// Resolve the single MTP layer. Requires nextn_predict_layers == 1, matching
// the reference implementation's current MTP support.
std::optional<MtpTensors> resolve_mtp(const loader::GgufModel& model,
                                      const Config& config,
                                      std::string* error = nullptr);

// Bind the MTP block weights plus the nextn views/norms. The block part uses
// the same BlockWeights layout as a main full-attention layer.
bool bind_mtp_into(const loader::GgufModel& model, const loader::MappedFile& file,
                   const MtpTensors& tensors, MtpWeights* out,
                   std::string* error = nullptr);

// resolve_mtp + bind_mtp_into.
std::optional<MtpWeights> bind_mtp(const loader::GgufModel& model,
                                   const loader::MappedFile& file,
                                   const Config& config,
                                   std::string* error = nullptr);
}  // namespace instinct::models::qwen38
