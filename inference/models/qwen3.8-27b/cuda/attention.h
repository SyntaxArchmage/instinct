#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/cuda/paged_kv.h"
#include "qwen3.8-27b/full_attention.h"

#include "kernel/cuda/linear.h"
#include "kernel/cuda/q4_activation.h"
#include "kernel/cuda/status.h"
#include "runtime/cuda/device_buffer.h"
#include "runtime/cuda/device_matrix.h"

#include <optional>
#include <string>
#include <vector>

namespace instinct::models::qwen38::cuda {
// Prompts at least this long get the decode KV headroom at their final chunk;
// shorter prompts keep the existing growth path so their prefill is unchanged.
constexpr int kHeadroomMinPrompt = 4096;
// Tokens of KV capacity reserved past such a prompt for the first decode steps.
constexpr int kDecodeKvMargin = 64;

// Device-resident full-attention weights. wq/wk/wv/wo keep their GGUF types;
// the three norm vectors are f32.
struct DeviceAttentionWeights {
    runtime::cuda::DeviceMatrix wq;
    runtime::cuda::DeviceMatrix wk;
    runtime::cuda::DeviceMatrix wv;
    runtime::cuda::DeviceMatrix wo;
    runtime::cuda::DeviceBuffer attn_norm;
    runtime::cuda::DeviceBuffer q_norm;
    runtime::cuda::DeviceBuffer k_norm;
};

std::optional<DeviceAttentionWeights> upload_attention_weights(
    const Config& config, const FullAttentionWeights& weights,
    std::string* error = nullptr);

// Dense device KV cache for one full-attention layer. Rows are
// [tokens, kv_heads, head_dim]; the caller's `past` is the single cursor.
struct DeviceAttentionState {
    runtime::cuda::DeviceBuffer k;
    runtime::cuda::DeviceBuffer v;
    int capacity = 0;
    int kv_dim = 0;

    bool reserve(int total, int kv_dim, int past);
    // Grows an initialized cache to exactly `tokens` positions, keeping the
    // contents; grow-only, with no doubling. A layer without a cache is a no-op.
    // Growth that reaches kHeadroomMinPrompt already carries kDecodeKvMargin
    // from reserve(), so this is a no-op for those prompts' final chunks.
    bool grow_exact(int tokens);
};

// Constant absolute-position rope tables, [context_length, rot/2], built once
// at model load. Shared by every layer and session of the model.
struct DeviceRopeTables {
    runtime::cuda::DeviceBuffer cos;
    runtime::cuda::DeviceBuffer sin;
    int rot = 0;

    // True when the tables cover `rope_dim` (rot 0 is a no-op).
    bool covers(int rope_dim) const {
        return rope_dim == 0 ||
               (rot == rope_dim && cos.data() != nullptr &&
                sin.data() != nullptr);
    }
};

bool upload_rope_tables(const Config& config, DeviceRopeTables* tables,
                        std::string* error = nullptr);

// Reusable per-call buffers. Assumes a single default stream and a single
// session driving forward at a time.
struct DeviceAttentionWorkspace {
    runtime::cuda::DeviceBuffer normed;
    runtime::cuda::DeviceBuffer qg;
    runtime::cuda::DeviceBuffer q;
    runtime::cuda::DeviceBuffer attn;
    // f16 activation tile, sized [seq, max(hidden, q_dim)]: at the prefill
    // width the pre-norm fills [seq, hidden] for the wq row and wk/wv pair, and
    // the sigmoid gate later refills it as [seq, q_dim] for wo. The two stages
    // are live at different times, so one buffer serves both.
    runtime::cuda::DeviceBuffer tile;
    // Decode split-KV online-softmax partials; grow-only scratch.
    runtime::cuda::DeviceBuffer split_partials;
    // Prefill key-split online-softmax partials
    // (kernel::cuda::attention_prefill_split_scratch); grow-only scratch,
    // reserved once when a prefill chunk lands inside the split rung's key
    // bucket.
    runtime::cuda::DeviceBuffer prefill_partials;

    bool reserve(int seq, int hidden, int q_dim);
    bool can_reuse_prefill_for_decode(const AttentionGeometry& dims) const;
};

// Paged full-attention workspace: the shared attention scratch plus the
// staging rows [seq, kv_dim] copied into the paged pool by the writer. Kept
// separate so the contiguous DeviceAttentionWorkspace layout is unchanged.
struct DevicePagedAttentionWorkspace {
    DeviceAttentionWorkspace attention;
    runtime::cuda::DeviceBuffer k_new;
    runtime::cuda::DeviceBuffer v_new;
};

struct AttentionKvTarget {
    float* keys;
    float* values;
    bool in_pool;
};

std::optional<AttentionKvTarget> attention_kv_target(
    DevicePagedKvPool* pool, std::uint32_t layer,
    std::optional<std::size_t> write_offset, int rows, int kv_dim,
    runtime::cuda::DeviceBuffer& staged_keys,
    runtime::cuda::DeviceBuffer& staged_values);

// Reserves the decode split scratch at its widest rung for one sequence, once,
// so the first decode step does not allocate it.
bool reserve_decode_split_scratch(const Config& config,
                                  DeviceAttentionWorkspace* workspace);

// Row-wise projections: pre-norm + wq/wk/wv over `seq` rows. The projected qg
// lands in workspace->qg; k/v are [seq, kv_dim] (a serial block points them at
// the state's new KV rows, a batch caller at scratch). A group caller may use
// seq = group width and follow with attention_core_batch.
instinct::kernel::cuda::Status attention_project(
    const Config& config, const DeviceAttentionWeights& weights, const float* x,
    int seq, DeviceAttentionWorkspace* workspace, float* k, float* v);

// Per-sequence core: q/k norm, RoPE, attention, sigmoid gate. k/v must already
// contain the new rows at `past`; qg is one sequence's [2*q_dim]. Writes attn
// [seq, q_dim]. `attn_activation` optionally receives the q8 handle of `attn`
// when the decode-width gate filled it; a zero handle means attention_out must
// quantize the row itself. `attn_tile` optionally receives the caller-owned f16
// tile of `attn` when the prefill-width gate filled it (bitwise with the
// staging pass attention_out would run); a zero handle means attention_out
// stages from the f32 rows as usual.
instinct::kernel::cuda::Status attention_core(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* qg, int seq, int past,
    int position, DeviceAttentionState* state,
    DeviceAttentionWorkspace* workspace, float* attn,
    instinct::kernel::cuda::Q4Activation* attn_activation = nullptr,
    instinct::kernel::cuda::F16Activation* attn_tile = nullptr);

// The decode split ladder: how many chunks a deep sequence's key range is cut
// into. A pure function of the depth (`total` = past + 1 keys), so the serial
// and group cores pick the same partition and stay bitwise. Measured on the
// current cp.async kernel: the 1024-4095 band runs 64 splits; at ctx-1024
// (1025-1040 keys) the 32-split rung launched 24 single-head warps x 32 = 768
// warps (256 blocks x 3 warps, G=1, 0.22 waves and 10.11% achieved occupancy)
// and each warp streamed its own K/V, while 64 splits makes single_head_warps
// 24 * 64 = 1536 trip the existing G=2 pair gate for 12 * 64 = 768 pair warps
// on the same grid with each K/V load shared by two q-heads (the combine folds
// 64 partials instead of 32). Earlier tuning at 8192 keys found 64 splits
// strongly ahead of 32 (b1 211.9 us vs 334.8, +58%; b2 249.7 vs 410.8, +64%)
// while 32 only won at batch 8 by 3% (310.7 vs 301.9). From 4096 keys on the
// rung is 128: the deployed 4K decode (4097-4112 keys) at 64 splits launches
// 768 pair warps (256 blocks x 3 warps, 0.28 of the ~21-warp/SM capacity) and
// ncu reports the grid too small at 10.09% achieved occupancy, while the 128
// rung's 3072 single-head warps trip the existing G=3 triple gate for 1024 warps
// (grid 342 blocks x 3 warps) that share each K/V load across three q-heads.
// The deep 32K decode had the same 768-warp underfill at 64 splits (streaming
// the cache at ~1.1 TB/s where the b8 row reaches ~1.85 TB/s), and the previous
// 32 -> 64 step at b1 depth bought +54% (326.7 -> 211.6 us at 32K). Shallow
// decode depths below 64 keys use eight splits so each warp's key chain is
// halved, while depths 64..255 keep the four-split rung.
constexpr int kMaxDecodeSplits = 128;
constexpr int decode_splits(int total) {
    if (total >= 4096) return kMaxDecodeSplits;
    if (total >= 1024) return 64;
    if (total >= 256) return 8;
    if (total < 64) return 8;
    return 4;
}

// Group core for a decode step: q/k norm and RoPE over the group rows (one
// fused per-head launch when the head width is supported, indexing each row's
// absolute position from the group's positions; the norm + row-RoPE sequence
// otherwise), one batched attention launch for the sequences still below
// split-KV depth, one group split/combine launch for deeper sequences, and one
// group sigmoid gate.
// qg is [batch, 2*q_dim] and k/v are the group's newly projected [batch, kv_dim]
// rows, copied into each sequence's cache at its position cursor. Writes
// workspace->attn [batch, q_dim]. Each sequence uses the same attention path
// its serial core would, so batch and serial stay bitwise. `attn_activation`
// optionally receives the q8 handle of `attn` when every sequence took the
// shallow gated split path and filled the workspace; a zero handle means
// attention_out must quantize the rows itself.
instinct::kernel::cuda::Status attention_core_batch(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* qg, float* k, const float* v,
    DeviceAttentionState* const* states, const int* positions, int batch,
    DeviceAttentionWorkspace* workspace,
    instinct::kernel::cuda::Q4Activation* attn_activation = nullptr);

// Group decode core for paged attention states: q/k/v are the batch rows from
// attention_project; each sequence has its own device block_table and past
// position, sharing one full-attention layer of `pool`. Normalizes and rotates
// k/q, appends the new K/V rows at positions[i] through the tables, runs
// attention_paged_batch over the pool, and applies the sigmoid gate with the
// decode q8 activation handoff. `first_row` offsets the projected qg/K/V and
// workspace rows; block_tables and positions already start at the paged group.
// first_row + batch must fit in kBatchKernelMax. Each block_table must cover
// positions[i] + 1 entries and pool->kv_dim/layer must match the model.
instinct::kernel::cuda::Status attention_core_batch_paged(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* qg, AttentionKvTarget kv,
    DevicePagedKvPool* pool, std::uint32_t layer,
    const int* const* block_tables, const int* positions, int first_row,
    int batch, DeviceAttentionWorkspace* workspace,
    instinct::kernel::cuda::Q4Activation* attn_activation = nullptr);

// Output projection + residual: [seq, q_dim] -> [seq, hidden], adding x.
// `attn_activation` optionally names the q8 fill attention_core made for
// `attn`; it is consumed only when live. `attn_tile` optionally names the f16
// tile attention_core's prefill gate filled; a live, shape-matching handle
// replaces the projection's staging pass, and any other handle is ignored.
instinct::kernel::cuda::Status attention_out(
    const Config& config, const DeviceAttentionWeights& weights,
    const float* attn, int seq, const float* x, float* out,
    const instinct::kernel::cuda::Q4Activation* attn_activation = nullptr,
    const instinct::kernel::cuda::F16Activation* attn_tile = nullptr);

// x/out are device [seq, hidden]; out may alias x. `past` is the KV cursor of
// the first new token; RoPE uses `position` (absolute, defaults to past) so an
// MTP draft cache can hold only draft tokens while keeping main-sequence
// positions. Synchronous.
instinct::kernel::cuda::Status full_attention_block(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* x, int seq, int past,
    DeviceAttentionState* state, DeviceAttentionWorkspace* workspace, float* out,
    int position = -1);

// Paged-cache variant of full_attention_block for the full-attention layer
// `layer` of `pool`: projects and normalizes q/k/v, writes the new K/V rows at
// absolute positions [past, past+seq) into the pool's per-layer slab through
// the device block_table, attends over the paged pool, gates and projects out.
// `pool->block_tokens` is the block size and `block_table` needs
// ceil((past + seq) / pool->block_tokens) physical ids. Not wired into
// DeviceModelState yet; output matches the contiguous block within the paged
// attention tolerance. This prototype uses the unsplit, ungrouped paged
// attention kernel (no split-KV/GQA grouping yet). Synchronous (honours an
// outer DeferSync).
instinct::kernel::cuda::Status full_attention_block_paged(
    const Config& config, const DeviceAttentionWeights& weights,
    const DeviceRopeTables& rope, const float* x, int seq, int past,
    DevicePagedKvPool* pool, std::uint32_t layer, const int* block_table,
    DevicePagedAttentionWorkspace* workspace, float* out, int position = -1,
    std::optional<std::size_t> write_offset = std::nullopt);
}  // namespace instinct::models::qwen38::cuda
