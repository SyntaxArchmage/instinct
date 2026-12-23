#pragma once

#include "qwen3.8-27b/weights.h"

#include <cstdint>
#include <iosfwd>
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

    // MTP draft head. Its KV cache holds only tokens processed by the draft
    // head, so mtp_length can differ from length; last_hidden is the last
    // processed token's hidden state after the output norm (h_nextn). It is
    // refreshed only by forward/decode calls that produce logits.
    LayerState mtp;
    int mtp_length = 0;
    std::vector<float> last_hidden;
    int last_hidden_position = -1;  // position of last_hidden, -1 before any
};

// One full block: attention or GDN, then the SwiGLU MLP. `past` is the number of
// tokens already in `state`; RoPE position for token t is position + t, where
// `position` defaults to past (MTP drafts keep main-sequence positions).
// `scratch` is [seq, hidden]; out is [seq, hidden] and may alias x, because the
// attention/GDN stage finishes before the MLP writes out.
void run_layer(const Config& config, const BlockWeights& weights, const float* x, int seq,
               int past, LayerState& state, float* scratch, float* out,
               int position = -1);

// Checkpoint of one sequence's mutable state. Attention and MTP KV caches are
// written at absolute positions, so restoring only rewinds their counters (the
// next forward overwrites the rows past the snapshot); the GDN recurrent state
// and conv ring are updated in place and are copied by save_state. A snapshot
// must be restored to the same ModelState it was saved from. Extend this struct
// whenever ModelState gains mutable state.
struct ModelSnapshot {
    int length = 0;
    int mtp_length = 0;
    std::vector<float> last_hidden;  // empty when no valid h at length - 1
    std::vector<GdnState> gdn;       // per layer; empty for attention layers
};

// Prefill/decode model assembly: token embedding -> main blocks -> final RMSNorm
// -> lm_head for the last token.
//
// The stateless forward() runs a full prompt from position 0. The stateful
// forward()/decode() append to a ModelState and support chunked prefill plus
// token-by-token decode. There is no paged KV or batching yet. The GgufModel and
// MappedFile passed to load() must outlive the Model.
class Model {
public:
    using Snapshot = ModelSnapshot;

    // The CPU fallback has no batch scratch; decode_batch loops decode().
    struct BatchState {};

    static std::optional<Model> load(const loader::GgufModel& model,
                                     const loader::MappedFile& file,
                                     std::string* error = nullptr);

    // Fresh state for this model, with no tokens processed.
    ModelState new_state() const;

    // logits has vocab_size entries; only the last token's logits are written.
    // logits may be null for an intermediate chunk, which skips the final norm
    // and lm_head. The stateless overload starts from position 0 and discards
    // its state. One state belongs to one sequence; concurrent forward calls on
    // the same Model/state are not supported (the server serializes them).
    bool forward(const std::int32_t* tokens, int seq, float* logits,
                 std::string* error = nullptr) const;
    // Appends seq tokens to `state`; positions continue from state->length.
    bool forward(const std::int32_t* tokens, int seq, ModelState* state, float* logits,
                 std::string* error = nullptr) const;
    // Appends one token to `state`.
    bool decode(std::int32_t token, ModelState* state, float* logits,
                std::string* error = nullptr) const;

    // Batched decode fallback: loops decode() per sequence. The CUDA model
    // shares one MLP/lm_head pass across the batch; the frontend driver is the
    // same for both. `logits` is host [batch, vocab].
    bool decode_batch(const std::int32_t* tokens, int batch,
                      ModelState* const* states, BatchState* scratch,
                      float* logits, std::string* error = nullptr) const;

    // One MTP draft step: given the main model's h_nextn at the last processed
    // token and `token` (the next token, not yet fed to the main model), write
    // the draft distribution for the token after it. Requires last_hidden from
    // the immediately preceding forward/decode. The draft head keeps its own KV
    // cache and uses position state->length for RoPE. Draft tokens are not added
    // to the main state; speculative accept/rollback is the caller's job.
    bool mtp_decode(std::int32_t token, ModelState* state, float* logits,
                    std::string* error = nullptr) const;

    // Whether this checkpoint carries a draft head. The loaded weights, not the
    // config field, are what speculative decode actually needs.
    bool has_draft_head() const { return mtp_.has_value(); }

    // Speculative-decode rollback primitive: snapshot the mutable state into a
    // caller-owned buffer (reuse it across steps; a 27B snapshot is ~159 MB of
    // GDN state), then restore it after a verification forward. restore only
    // rewinds (the snapshot cannot be ahead of the state), requires the same
    // layer count, and leaves the snapshot usable for further restores.
    bool save_state(const ModelState& state, ModelSnapshot* snapshot) const;
    bool restore_state(ModelState* state, const ModelSnapshot& snapshot) const;

    // Copies the complete mutable sequence state (KV caches, GDN window and
    // recurrent state, MTP state, last hidden) into a fresh destination from
    // new_state(). Unlike restore_state(), the destination may start empty.
    // Returns false for a null/mis-sized destination or a failed source.
    bool clone_state(const ModelState& source, ModelState* destination) const;

    // Host-offload surface shared with DeviceModel. The CPU model's state is
    // already in host memory, so there is nothing to park.
    struct HostImage {};
    static bool write_host_image(std::ostream&, const HostImage&) { return false; }
    static bool read_host_image(std::istream&, HostImage*) { return false; }
    static void set_host_image_pool_limit(std::size_t) {}
    bool offload_state(const ModelState&, HostImage*) const { return false; }
    bool offload_state_async(const ModelState& source, HostImage* image) const {
        return offload_state(source, image);
    }
    static bool sync_host_images() { return true; }
    bool reload_state(const HostImage&, ModelState*) const { return false; }

    // Writes [seq, vocab_size] logits, one row per appended token. Used by
    // speculative verification; logits and all-position logits are exclusive.
    bool forward_all_logits(const std::int32_t* tokens, int seq, ModelState* state,
                            float* logits, std::string* error = nullptr) const;

    // One greedy speculative step: draft one token with MTP from `logits`, feed
    // [next, draft] to the main model, and emit both tokens. An accepted draft
    // leaves the main state exactly as two decodes would; a rejected one
    // restores the snapshot and replays [next, main token]. `next_logits`
    // receives the distribution after the emitted pair (it may alias `logits`),
    // `accepted` reports the draft result. `scratch` is caller-owned and reused
    // across steps (a 27B snapshot is ~159 MB). This is a raw-argmax reference
    // step: no sampler, no penalties, no EOS handling; the driver owns policy.
    bool speculative_step(const float* logits, ModelState* state,
                          ModelSnapshot* scratch, float* next_logits,
                          std::int32_t tokens[2], bool* accepted,
                          std::string* error = nullptr) const;

    const Config& config() const { return config_; }

    Model(Model&&) noexcept = default;
    Model& operator=(Model&&) noexcept = default;
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

private:
    // logit_rows: 0 = none, 1 = the last token, seq = every position.
    bool run(const std::int32_t* tokens, int seq, ModelState* state, bool retain_state,
             int logit_rows, float* logits, std::string* error) const;

    Model() = default;

    const loader::GgufModel* model_ = nullptr;
    const loader::MappedFile* file_ = nullptr;
    bool lm_head(const float* normed, float* logits, std::string* error) const;

    Config config_;
    MatrixView embedding_;
    MatrixView output_;
    std::vector<BlockTensors> blocks_;
    std::vector<float> output_norm_;
    std::optional<MtpWeights> mtp_;
};
}  // namespace instinct::models::qwen38
