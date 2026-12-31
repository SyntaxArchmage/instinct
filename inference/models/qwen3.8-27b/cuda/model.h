#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/cuda/attention.h"
#include "qwen3.8-27b/cuda/batch/batch.h"
#include "qwen3.8-27b/cuda/gdn.h"
#include "qwen3.8-27b/cuda/swiglu_mlp.h"

#include "runtime/cuda/device_buffer.h"
#include "runtime/cuda/device_matrix.h"
#include "runtime/cuda/pinned_buffer.h"

#include <cstdint>
#include <iosfwd>
#include <memory>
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

    const DeviceGdnState* gdn() const { return gdn_.get(); }
    DeviceGdnState* writable_gdn();

private:
    friend class DeviceModel;
    DeviceGdnState& overwrite_gdn();
    std::shared_ptr<DeviceGdnState> gdn_;
};

// Device checkpoint for speculative rollback. Attention/MTP KV caches are
// written at absolute positions, so restoring only rewinds the counters; the
// GDN window/recurrent buffers and the last hidden are copied device-to-device.
// The snapshot is caller-owned and reused across steps. It records whether the
// state was paged (and its pool) so a snapshot cannot be restored into a state
// of the other KV kind or a paged state bound to another pool.
struct DeviceSnapshot {
    int length = 0;
    int mtp_length = 0;
    bool has_last_hidden = false;
    const void* paged_pool = nullptr;  // non-null iff the state was paged
    runtime::cuda::DeviceBuffer last_hidden;
    std::vector<DeviceGdnState> gdn;  // per layer; empty for attention layers
};

// A session's state parked in page-locked host memory: the used KV positions of
// every attention layer, the GDN buffers, the last hidden, and the counters.
// Enough to rebuild the device state without prefilling again.
struct DeviceHostLayer {
    runtime::cuda::PinnedBuffer k;
    runtime::cuda::PinnedBuffer v;
    runtime::cuda::PinnedBuffer window;
    runtime::cuda::PinnedBuffer recurrent;
    int kv_dim = 0;  // 0 when the layer carries no KV cache
};

// One block of a paged KV pool parked in host memory: the K then V rows of
// every full-attention layer. A full block is never rewritten, so one copy
// serves every image that holds it.
struct HostKvBlock {
    runtime::cuda::PinnedBuffer rows;
    std::shared_ptr<runtime::cuda::PinnedBuffer> extent;
    int extent_blocks = 0;
    int extent_index = 0;
    std::size_t slab_bytes = 0;

    const char* slab_data(int slab) const {
        return static_cast<const char*>(extent->data()) +
               (static_cast<std::size_t>(slab) * extent_blocks + extent_index) * slab_bytes;
    }
};

#ifdef INSTINCT_PROACTIVE_BACKUP
struct HostKvAppendExtent {
    std::shared_ptr<runtime::cuda::PinnedBuffer> buffer;
    int used = 0;
};
#endif

struct DeviceHostImage {
    std::vector<DeviceHostLayer> layers;
    // Paged KV by logical block; the layers' k and v are then empty.
    std::vector<std::shared_ptr<const HostKvBlock>> blocks;
#ifdef INSTINCT_PROACTIVE_BACKUP
    std::shared_ptr<HostKvAppendExtent> append_extent;
#endif
    DeviceHostLayer mtp;
    runtime::cuda::PinnedBuffer hidden;
    int length = 0;
    int mtp_length = 0;
    int last_hidden_position = -1;
};

// Device MTP draft head: one block (always full attention) plus the nextn
// projection and norms. The token embedding and lm_head stay in DeviceModel.
struct DeviceMtpWeights {
    DeviceLayerWeights block;
    runtime::cuda::DeviceMatrix eh_proj;
    runtime::cuda::DeviceBuffer enorm;
    runtime::cuda::DeviceBuffer hnorm;
    runtime::cuda::DeviceBuffer shared_head_norm;
};


struct DevicePagedReload {
    virtual ~DevicePagedReload() = default;
    virtual bool wait_layer(std::size_t layer) = 0;
    virtual bool finish() = 0;
};

// Optional paged-attention binding for the main full-attention layers. The
// shared pool is non-owning (the caller keeps it alive); block_table is this
// sequence's logical->physical block ids on device. The MTP draft cache stays
// per-sequence contiguous and is not covered by this pool/table.
struct DevicePagedState {
    DevicePagedKvPool* pool = nullptr;
    runtime::cuda::DeviceBuffer block_table;
    // Host mirror of block_table in logical order, used for direct
    // per-block host<->device transfers during offload/reload.
    std::vector<int> blocks;
    DevicePagedAttentionWorkspace attention_workspace;
#ifdef INSTINCT_PROACTIVE_BACKUP
    std::shared_ptr<HostKvAppendExtent> append_extent;
#endif
#ifdef INSTINCT_LAYER_RELOAD
    std::shared_ptr<DevicePagedReload> reload;
#endif

    const int* table() const {
        return static_cast<const int*>(block_table.data());
    }
    int table_blocks() const { return static_cast<int>(blocks.size()); }
    std::optional<std::size_t> decode_offset(int position) const {
        if (position < 0 || !covers(position, 1)) return std::nullopt;
        const int physical = blocks[position / pool->block_tokens];
        if (physical < 0 || physical >= pool->blocks) return std::nullopt;
        return (static_cast<std::size_t>(physical) * pool->block_tokens +
                position % pool->block_tokens) * pool->kv_dim;
    }
    // True when the bound pool/table can address `[0, length + seq)`.
    bool covers(int length, int seq) const {
        return pool != nullptr && table() != nullptr && table_blocks() > 0 &&
               pool->blocks > 0 && pool->block_tokens > 0 &&
               static_cast<long long>(length) + seq <=
                   static_cast<long long>(table_blocks()) * pool->block_tokens;
    }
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

    // MTP draft head. hidden_b holds the output-normed hidden of the last token
    // after a logits-producing forward; last_hidden_position stamps it. A failed
    // draft leaves mtp_length unchanged and rewrites the slot at mtp_length on
    // retry, so the main state stays valid.
    DeviceLayerState mtp;
    int mtp_length = 0;
    int last_hidden_position = -1;
    runtime::cuda::DeviceBuffer mtp_embedding;
    runtime::cuda::DeviceBuffer mtp_concat;
    // Speculative verify: [seq, hidden] normalized rows and [seq, vocab] logits.
    runtime::cuda::DeviceBuffer normed_all;

    // Paged-attention binding for serial forward/decode, forward_all_logits,
    // MTP/speculative decode and batch decode; empty for the
    // contiguous default path. GDN state stays in layers[i]. Bound through
    // DeviceModel::bind_paged_kv so the pool is checked against this model.
    std::optional<DevicePagedState> paged;
};

// Fully device-resident main-layer model: embedding, per-layer weights, output
// norm, and lm_head. The MTP draft head is loaded when the checkpoint declares
// nextn layers. forward() takes host tokens/logits so it matches the frontend
// Model boundary; tokens and logits are staged through per-state device buffers.
// A prompt chunk carried through a decode step, so that the chunk and the
// decode rows share one pass over the row-wise weights. Paged states only.
struct DeviceBatchLead {
    const std::int32_t* tokens = nullptr;
    int seq = 0;
    DeviceModelState* state = nullptr;
    float* logits = nullptr;  // [vocab]; null when the prompt does not end here
};

class DeviceModel {
public:
    using Snapshot = DeviceSnapshot;
    using HostImage = DeviceHostImage;
    using BatchState = DeviceBatchState;

    static std::optional<DeviceModel> load(const loader::GgufModel& model,
                                           const loader::MappedFile& file,
                                           std::string* error = nullptr);

    DeviceModelState new_state() const;

    // Binds a shared paged KV pool and uploads this sequence's logical->physical
    // block table for the main full-attention layers (MTP draft KV remains
    // per-sequence contiguous). The state must be fresh, the pool must match
    // this model's full-attention layers/kv_dim, and block ids must be distinct
    // and in [0, pool->blocks). The pool must outlive the state; the table must
    // cover every position the sequence will reach (including speculative
    // length + 2). Paged rows in decode_batch must share one pool and have
    // table coverage for length + 1. MTP/speculative/snapshot/restore,
    // forward_all_logits, clone and offload support paged states. Snapshot
    // restore requires the same state/pool.
    // The device block table is allocated for the sequence's maximum usable
    // capacity (min(context blocks, pool blocks)), so update_paged_kv_table()
    // appends do not reallocate/copy the old table at block boundaries.
    bool bind_paged_kv(DeviceModelState* state, DevicePagedKvPool* pool,
                       const std::vector<int>& blocks) const;

    // Replaces the paged state's logical->physical block table (host mirror +
    // device table) while keeping the pool, GDN state and sequence length.
    // Used after appending/reclaiming tail blocks; the already-mapped logical
    // block ids must stay identical (KV rows are not moved), and the new table
    // must cover the current length. Validates unique ids in range; on failure
    // the state is unchanged.
    bool update_paged_kv_table(DeviceModelState* state,
                               const std::vector<int>& blocks) const;

    // tokens is host [seq] and must be in [0, vocab). logits is host [vocab] and
    // may be null for an intermediate chunk. Appends seq tokens to `state`.
    // One state belongs to one sequence; concurrent forward calls are not
    // supported because the backend shares the legacy default stream.
    bool forward(const std::int32_t* tokens, int seq, DeviceModelState* state,
                 float* logits, std::string* error = nullptr) const;
    bool decode(std::int32_t token, DeviceModelState* state, float* logits,
                std::string* error = nullptr) const;

    // One decode step for `batch` independent sequences. Mixed batches split
    // the attention core by KV layout but share projections, GDN, MLP and
    // lm_head. `logits` is host [batch, vocab] in the input order.
    // Every state must be live, match this model, and have room for one more
    // token. MTP/snapshot replay is not part of this path yet. Batches with
    // paged rows require one shared pool and batch <= kBatchKernelMax.
    bool decode_batch(const std::int32_t* tokens, int batch,
                      DeviceModelState* const* states,
                      DeviceBatchState* scratch, float* logits,
                      std::string* error = nullptr) const;

    // Same batch decode, but the greedy argmax runs on the device and only the
    // ids come back (host [batch]); the full logits never leave the GPU. The
    // first maximum wins ties, matching the host sampler, and non-finite logits
    // fail the call like the sampler's check.
    bool decode_batch_argmax(const std::int32_t* tokens, int batch,
                             DeviceModelState* const* states,
                             DeviceBatchState* scratch, std::int32_t* ids,
                             std::string* error = nullptr) const;

    // decode_batch with `lead`'s chunk in the same forward: the attention and
    // recurrent cores run per part, the MLPs and lm_head once over all rows.
    bool forward_mixed(const DeviceBatchLead& lead, const std::int32_t* tokens, int batch,
                       DeviceModelState* const* states, DeviceBatchState* scratch,
                       float* logits, std::string* error = nullptr) const {
        return decode_batch_impl(tokens, batch, states, scratch, logits, nullptr, error,
                                 &lead);
    }

    // One MTP draft step; mirrors the host Model::mtp_decode. Requires the
    // hidden state of the immediately preceding forward/decode. Draft tokens do
    // not advance the main sequence.
    bool mtp_decode(std::int32_t token, DeviceModelState* state, float* logits,
                    std::string* error = nullptr) const;

    // Mirrors Model::has_draft_head; the uploaded weights are the fact.
    bool has_draft_head() const { return mtp_.has_value(); }

    // Per-position logits for speculative verification (host [seq, vocab]).
    bool forward_all_logits(const std::int32_t* tokens, int seq, DeviceModelState* state,
                            float* logits, std::string* error = nullptr) const;

    // Greedy K=1 speculative step; shares the accept/replay policy with the
    // host Model::speculative_step via greedy_speculative_step(). `next_logits`
    // may alias `logits`; `scratch` is caller-owned and reused across steps
    // (~159 MB of GDN state). Raw argmax, no sampler/penalties/EOS.
    bool speculative_step(const float* logits, DeviceModelState* state,
                          DeviceSnapshot* scratch, float* next_logits,
                          std::int32_t tokens[2], bool* accepted,
                          std::string* error = nullptr) const;

    // Checkpoint/restore mirrors the host Model primitive: copy the mutable
    // state into a caller-owned buffer, then rewind after a verification
    // forward. restore only rewinds and requires matching layer counts.
    bool save_state(const DeviceModelState& state, DeviceSnapshot* snapshot) const;
    bool restore_state(DeviceModelState* state, const DeviceSnapshot& snapshot) const;

    // Clones into a fresh new_state() destination. GDN windows and recurrent
    // matrices are shared until either branch writes; other mutable state is
    // copied. Either side may be paged with a compatible pool and
    // a table covering the source length. Mixed clones gather or scatter KV
    // directly on device. Returns false on a failed/mis-sized source or
    // a device copy failure.
    bool clone_state(const DeviceModelState& source,
                     DeviceModelState* destination, bool copy_paged_kv = true) const;

    // Parks `source` in pinned host memory (the same state clone_state copies;
    // paged source rows are gathered through the block table) and rebuilds a
    // device state from the image into a fresh new_state() destination
    // (contiguous or bound-paged; paged destinations scatter the image rows
    // through their block table). Both offload and reload return false on a
    // failed state, a size mismatch, or a copy failure. The caller drops the
    // device state after offload_state returns, to reclaim its memory.
    // `paged_kv` false leaves a paged state's KV to the caller.
    bool offload_state(const DeviceModelState& source, DeviceHostImage* image,
                       bool paged_kv = true) const;
    // Same copies, enqueued on the legacy default stream without draining it.
    // The caller must call cudaStreamSynchronize(nullptr) before reading `image`,
    // and `image` must stay alive until then. `source` may be dropped at once:
    // its device buffers free stream-ordered after the copies when memory pools
    // exist (without pools cudaFree synchronizes). Copy failures surface only at
    // that sync.
    bool offload_state_async(const DeviceModelState& source, DeviceHostImage* image) const;
    // Waits for every enqueued host-image copy on the legacy default stream.
    // Call before host code reads an image written by offload_state_async.
    static bool sync_host_images();
    // Bounds the pinned blocks kept for reuse between offloads (see
    // PinnedBuffer). Call once before the first offload.
    // Binary form of a host image, for the persisted prompt cache. Both return
    // false on an I/O error or a malformed stream.
    static bool write_host_image(std::ostream& out, const DeviceHostImage& image);
    static bool read_host_image(std::istream& in, DeviceHostImage* image);
    static void set_host_image_pool_limit(std::size_t bytes) {
        runtime::cuda::PinnedBuffer::set_pool_limit(bytes);
    }
    bool reload_state(const DeviceHostImage& image, DeviceModelState* destination) const;

    const Config& config() const { return config_; }

    DeviceModel(DeviceModel&&) noexcept = default;
    DeviceModel& operator=(DeviceModel&&) noexcept = default;
    DeviceModel(const DeviceModel&) = delete;
    DeviceModel& operator=(const DeviceModel&) = delete;

private:
    // The copies behind offload_state (`async` false) and offload_state_async.
    bool offload_copies(const DeviceModelState& source, DeviceHostImage* image,
                        bool paged_kv,
                        bool async) const;
    // The batch forward up to lm_head; the tail either downloads the logits or
    // runs the device argmax and downloads ids (exactly one is set).
    bool decode_batch_impl(const std::int32_t* tokens, int batch,
                           DeviceModelState* const* states,
                           DeviceBatchState* scratch, float* logits,
                           std::int32_t* ids, std::string* error,
                           const DeviceBatchLead* lead = nullptr) const;
    // logit_rows: 0 = none, 1 = the last token, seq = every position.
    bool run(const std::int32_t* tokens, int seq, DeviceModelState* state,
             int logit_rows, float* logits, std::string* error) const;
    instinct::kernel::cuda::Status lm_head(const float* normed, int rows,
                                           float* logits) const;

    DeviceModel() = default;

    Config config_;
    // Constant absolute-position rope tables shared by every layer/session.
    DeviceRopeTables rope_;
    runtime::cuda::DeviceMatrix embedding_;
    runtime::cuda::DeviceMatrix output_;
    runtime::cuda::DeviceBuffer output_norm_;
    std::vector<DeviceLayerWeights> layers_;
    std::optional<DeviceMtpWeights> mtp_;
};
}  // namespace instinct::models::qwen38::cuda
