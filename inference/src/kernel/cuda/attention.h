#pragma once

#include "rope.h"
#include "status.h"

#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
// Causal GQA attention. q is [q_len, heads, head_dim] device; k and v are
// [kv_len, kv_heads, head_dim] device; out is [q_len, heads, head_dim].
// Query t sits at absolute position kv_len - q_len + t and attends to keys
// 0..position. heads must be a multiple of kv_heads, and head_dim must be a
// multiple of 32 and at most 256. The prefill span layout loads/stores 16-byte
// float4 spans, so q, k, v, and out must be 16-byte aligned (device allocations
// are); the decode/strided paths have no such requirement.
// `partials` is optional caller scratch of
// attention_prefill_split_scratch(q_len, heads,
// attention_prefill_splits(q_len, kv_len, heads), head_dim) floats: when the
// shape selects the prefill key-split rung and partials is non-null the split
// kernel runs, and a null pointer (or a shape outside the rung) keeps the
// unsplit tiled kernel. Synchronous; the unsplit routes need no caller scratch.
Status attention(const float* q, const float* k, const float* v, int q_len, int kv_len,
                 int heads, int kv_heads, int head_dim, float* out,
                 float* partials = nullptr, const float* gate = nullptr,
                 int gate_stride = 0, void* tile = nullptr);

// Prefill key-split rung: at the deep prefill rows the tiled kernel's grid
// (one warp per two query rows and head) is too small to fill the device, so
// each tile's key range is cut into `splits` contiguous chunks, one warp per
// (tile, head group, split). Splitting adds warps without adding K/V traffic: the
// tile's range is still read once per head, only across `splits` warps. Each
// split warp runs the tile's own per-row dot / online-softmax order over its
// chunk, every row whose causal bound ends before the chunk keeps the empty
// (max=-inf, sum=0) state it never updated, and one combine pass folds each
// row's partials in fixed split order. The bucket's floor is the shallow
// crossover measured against the unsplit tiled row: the measured split rung is
// 0.76-0.82x at 128-1536 keys (18-24% faster) and 0.80-0.83x at 2048-6144,
// so the rung starts at 256 keys, the shallowest depth past the single-chunk
// 128-token cell (its lone 128-key chunk stays unsplit). The
// bucket is bounded on both ends so the extra warps' sustained power stays off
// the decode that follows a long prefill: at the deployed 128-token chunk the
// shallow bucket's added split work ends ~5 s into a 32K prompt's ~43 s
// prefill, the whole split window ends ~39 s in, and the deepest 7 chunks run
// unsplit as the ~2 s cool tail before the 32K decode.
constexpr int kAttentionPrefillSplitMinKeys = 256;
// The bucket's inclusive upper bound: a 32K prompt's chunks up to 32768 keys
// are the last split work. The deep split measures about 0.6x the unsplit tiled
// row at 32000 keys (8.5 ms vs 14.8 ms), so the deepest chunks stay on the split
// rather than the unsplit kernel.
constexpr int kAttentionPrefillSplitMaxKeys = 32768;
constexpr int kAttentionPrefillSplits = 7;
// The split count is set by wave quantization at the deployed 128-row tile: a
// split is (128/2 tiles) x (24/2 head-pair groups) / 8 warps = 96 blocks, and
// the kernel's 128-register footprint puts 2 blocks on each of 114 SMs, so one
// resident wave is 228 blocks. Both the shallow and mid rungs use seven splits.
// Mid (2048-8191 keys): sixteen splits is 1536 blocks = 6.74 waves rounded to
// 7 block-duration waves (16/7 = 2.286 splits/wave); seven splits is 672
// blocks = 2.95 waves rounded to 3 waves (7/3 = 2.333, +2.0% kernel
// throughput) while partial rows and combine reads fall from 16 to 7 splits
// (-56.25%). A split sweep over 1..40 confirms 7 and 14 minimize
// ceil(96*s/228)/s at 0.4286 waves/split vs 16's 0.4375, and 7 carries the
// lower partial and combine traffic. The fresh plan63-pre4k ctx-4096 trace
// measured the grid-1536 mid launches at 272 calls / 204.41 ms (avg 751.5 us;
// ncu 691.58 us on the grid-1536 call).
// Shallow (256-2047 keys): four splits is 384 blocks = 1.68 waves rounded to
// 2 block-duration waves (4/2 = 2.0 splits/wave); seven splits is 672 blocks =
// 2.95 waves rounded to 3 waves (7/3 = 2.333, +16.7% split-kernel throughput;
// split-row duration 2/4 = 0.5 -> 3/7 = 0.4286 key units, -14.3%) while
// partial/combine traffic rises only 4->7 splits (1.75x, versus the old
// 16-split rung's 4x). The same trace measured the grid-384 shallow band at
// 224 calls over kv256..1920 totaling 67.77 ms, avg 302.6 us, with per-chunk
// duration rising linearly from 65.3 us at kv256 through 296.2 us at kv1024 to
// 533.8 us at kv1920, so fixed partial-store overhead is small relative to the
// key walk and the wave-fit gain dominates. Commit f914841's mid-band 16->7
// change raised ctx-4096 prefill from 2928.41 to 2939.13 t/s (+0.37%). Both
// the floor and the 2048 boundary are shape-only, so the DeepWalk dispatch,
// the partials layout and the combine are untouched.
constexpr int kAttentionPrefillMidKeys = 2048;
constexpr int kAttentionPrefillMidSplits = 7;
// The deep rows (keys from kAttentionPrefillDeepKeys up) take 19 splits: more
// key partitions shorten each split's serial walk and raise the warp count per
// (tile, head), measured 4-5% faster than the earlier 4-way split at 8K-30K
// keys. Above
// that, the split count is set by wave quantization, not by the serial walk: at
// the deployed 128-row tile a split is (128/2 tiles) x (24/2 head pairs) / 4
// warps = 192 blocks, and the kernel's 128-register footprint puts 4 blocks on
// each of 114 SMs, so one resident wave is 456 blocks. Nineteen splits is
// 3648 blocks, exactly 8 waves. Nine splits is 1728 blocks, 3.79 waves: the old
// rung's rule pre-dated head-pair warps and the 4-warp block, which changed what
// a split costs, so it had stopped satisfying its own wave rule.
// Measured at HEAD e68028b over the deployed 27B shape: 19 partitions are
// 0.956x of 9 at 32768 keys (7492.1 -> 7160.3 us/call) and 0.957x at 32000,
// and a fine sweep shows the minima sit on the exact fits (16 -> 0.986x,
// 18 -> 0.994x, 19 -> 0.956x, 20 -> 1.003x, 21 -> 0.968x, 38 -> 0.946x), so
// this is quantization rather than a monotone split-count trend.
constexpr int kAttentionPrefillDeepKeys = 8192;
constexpr int kAttentionPrefillDeepSplits = 19;
// The routed query width: the deployed prefill chunk (128 tokens). It bounds
// the row-indexed scratch, and a wider call is not the chunk the rung was
// measured on.
constexpr int kAttentionPrefillSplitMaxRows = 128;

// The prefill tile: kPrefillRows consecutive query rows per warp, selected only
// while the shrunken grid still fills the device (kPrefillTileMinWarps warps).
constexpr int kPrefillRows = 2;
constexpr int kPrefillTileMinWarps = 768;

// Which key-walk shape the prefill split kernel runs. Both walks visit the same
// keys in the same order with the same per-key bodies, so this is a performance
// choice only, never a result change (one-split stays bitwise either way). The
// phased walk hoists the per-key interior/guarded dispatch out of the key walk
// into one decision per warp, which is where the deep tier's gain comes from: on
// a full 128-row tile only the Rows warps straddling a tile's causal bound need
// the guarded body, and every other split warp walks a wholly-interior chunk. It
// pays for that with a second loop body, which does not amortize on the former
// shallow 4-way tier. Measured on the round's paired A/B (three trials each,
// medians): the deep rows 3.6-4.9% faster (ctx-32768 7811.0 -> 7429.8 us/call),
// the then-4-way rows 0.6-2.4% slower at 3K-32K keys. That 4-way exclusion was
// measured before the walk reached the then-16-split mid band, whose per-warp
// walk was kv_len/16 = 128-512 keys and which the phased walk then won by 10%;
// the gate was lowered to that rung's floor and this round lowers it to the
// ladder's own floor, so every routed split shape takes the phased walk. The
// former 4-way band's warps walked only 64-512 keys, which is the short end of
// the range the wider rungs already
// cover, so what is left to measure is whether one hoisted decision per warp
// still pays for the second loop body at those walk lengths; the band's kernel
// measurement decides, and a null closes the prefill walk question.
constexpr bool attention_prefill_split_dispatched(int kv_len) {
    return kv_len >= kAttentionPrefillSplitMinKeys;
}

// The split count `attention` routes this shape to, or 0 for the unsplit tiled
// kernel. A pure function of the shape: the same fill gate decides the tiled
// route, so a shape the tile does not take never reaches the split rung.
constexpr int attention_prefill_splits(int q_len, int kv_len, int heads) {
    if (q_len <= 1 || q_len > kAttentionPrefillSplitMaxRows ||
        kv_len < kAttentionPrefillSplitMinKeys ||
        kv_len > kAttentionPrefillSplitMaxKeys) {
        return 0;
    }
    const long long tiled_warps =
        static_cast<long long>((q_len + kPrefillRows - 1) / kPrefillRows) * heads;
    const int splits = kv_len >= kAttentionPrefillDeepKeys
                           ? kAttentionPrefillDeepSplits
                           : (kv_len >= kAttentionPrefillMidKeys
                                  ? kAttentionPrefillMidSplits
                                  : kAttentionPrefillSplits);
    return tiled_warps >= kPrefillTileMinWarps ? splits : 0;
}

// Scratch floats the prefill key-split rung writes: a row-indexed values block
// [q_len, heads, splits, head_dim] followed by the same-shaped two-float
// (max, sum) stats block.
constexpr std::size_t attention_prefill_split_scratch(int q_len, int heads,
                                                      int splits, int head_dim) {
    return static_cast<std::size_t>(q_len) * heads * splits * (head_dim + 2);
}

// Prefill key-split attention: the tiled kernel's query tile and head with the
// tile's key range cut into `splits` contiguous chunks, one warp per
// (tile, head pair, split) when the kv group has an even number of q-heads, else
// per (tile, head, split). A head pair shares each K/V load. Each warp writes the
// per-row online-softmax partials attention_prefill_split_scratch sizes, then one
// combine pass folds each row's splits in fixed 0..splits-1 order. `splits == 1` reproduces the tiled kernel
// bitwise (one chunk covers the whole range and the combine's single weight is
// exactly 1). `partials` is caller scratch; k and v must be 16-byte aligned for
// the float4 span layout. Synchronous.
// Optional gated epilogue: when `gate` and `tile` are supplied, the combine
// multiplies the folded row by sigmoid(gate[flat_row * gate_stride + i]) and
// fills the row-major [q_len * heads, head_dim] f16 `tile` bitwise with
// sigmoid_mul_strided_f16 (requiring gate_stride >= head_dim and, for the wide
// layout, 16-byte-aligned gate rows and a 4-byte-aligned tile). The ungated
// call leaves out and tile untouched.
Status attention_prefill_split(const float* q, const float* k, const float* v,
                               int q_len, int kv_len, int heads, int kv_heads,
                               int head_dim, int splits, float* partials,
                               float* out, const float* gate = nullptr,
                               int gate_stride = 0, void* tile = nullptr);

// Decode split-KV attention: q is [1, heads, head_dim], k/v are
// [kv_len, kv_heads, head_dim]. Each head's key range is split into `splits`
// contiguous chunks (splits may exceed kv_len; empty chunks contribute
// nothing); one warp per (head, split) writes an online-softmax partial into
// `partials`, sized heads * splits * (head_dim + 2) floats, and a combine pass
// writes out [1, heads, head_dim]. head_dim follows the same
// multiple-of-32/at-most-256 rule. Synchronous; `partials` is caller scratch.
constexpr std::size_t attention_split_scratch(int heads, int splits, int head_dim) {
    return static_cast<std::size_t>(heads) * splits * (head_dim + 2);
}

// The group split kernel runs one warp per (warp unit, split) and `splits`
// partial writes keep the single-head layout, so the choice below never
// changes results: a unit is one q-head or G adjacent q-heads of one kv_head,
// which share every K/V load (the K/V traffic scales as 1/G). More heads per
// warp means fewer warps, so G only grows while the shrunken group still fills
// the device. Pairing (G=2) is neutral to ~9% better from 768 pair warps (96
// blocks) and 3-19% worse at 576 and below. G=3 shrinks the pair warp count to
// 2/3 for a third less K/V traffic; its gates were re-measured on the cp.async
// kernel (2026-11-09): 128 triple warps per sequence and 1024 in the group. The
// old 512/4096 pair was measured on the pre-cp.async kernel when the shallow
// rungs were warp-starved and it excluded the deployed 16-split cell; on the
// current kernel every cell the new gates admit gains (the deployed 1024/16/b8
// row 41.7 -> 37.2 us, the 32-split batch-8 rows 40-49%, the 64-split batch-2
// rows 13-15%) and nothing regresses. The G=3-vs-G=1 bitwise parity is verified
// by test_cuda_attention. `single_head_warps` is heads * sum(splits) and
// `min_splits` the smallest split count over the deep group; the split counts
// are the model's ladder, not this header's.
// The split kernel stages every warp's K/V stream through a private shared tile
// with 16-byte cp.async copies, so k/v must be 16-byte aligned (device
// allocations are); a misaligned cache fails closed with Unsupported.
constexpr int kAttentionPairMinWarps = 768;
constexpr int kAttentionTripleMinWarps = 1024;
constexpr int kAttentionTripleMinSequenceWarps = 128;
constexpr int attention_split_heads_per_warp(int heads, int kv_heads,
                                             long long single_head_warps,
                                             int min_splits) {
    const long long ratio = heads / kv_heads;
    if (ratio % 3 == 0 &&
        static_cast<long long>(min_splits) * (heads / 3) >=
            kAttentionTripleMinSequenceWarps &&
        single_head_warps / 3 >= kAttentionTripleMinWarps) {
        return 3;
    }
    if (ratio % 2 == 0 && single_head_warps / 2 >= kAttentionPairMinWarps) {
        return 2;
    }
    return 1;
}

// Row-at-a-time prefill, used for the shallow rows whose warp count cannot
// afford the tiled kernel; for q_len > 1 the tiled path is bitwise with it.
Status attention_rows(const float* q, const float* k, const float* v, int q_len,
                      int kv_len, int heads, int kv_heads, int head_dim,
                      float* out);

Status attention_split(const float* q, const float* k, const float* v, int kv_len,
                       int heads, int kv_heads, int head_dim, int splits,
                       float* partials, float* out);

// Gated split decode with q8 fill: the single-sequence split/combine pair
// multiplies the folded attention by sigmoid(gate[head * gate_stride + i]) and
// fills the lane-major q8 workspace values/scales for [heads, head_dim]
// bitwise with attention_split followed by sigmoid_mul_strided_q8, then reports
// the fill generation. Synchronous; partials is caller scratch.
Status attention_split_q8(const float* q, const float* k, const float* v,
                          int kv_len, int heads, int kv_heads, int head_dim,
                          int splits, float* partials, float* out,
                          const float* gate, int gate_stride,
                          std::uint64_t* generation);

// Group gated split decode with q8 fill for shallow split counts (all
// splits <= 8): one fused block per (sequence, head) folds the attention and
// multiplies it by sigmoid(gate[head * gate_stride + i]) while filling the
// primary q8 workspace rows for the whole [batch, heads * head_dim] group,
// then reports the fill generation. `gate` holds one gate base per sequence
// (head 0's gate row); `partials` may be null and is unused by the fused path.
// Returns Status::Unsupported when any sequence has more than 8 splits or the
// cache alignment/shape does not fit the fused path, so the caller can keep
// the ungated split/combine + sigmoid path. Synchronous.
Status attention_split_q8_batch(
    const float* const* q, const float* const* k, const float* const* v,
    const int* kv_len, const int* splits, float* const* partials,
    float* const* out, const float* const* gate, int gate_stride, int batch,
    int heads, int kv_heads, int head_dim, std::uint64_t* generation);

// Group decode attention: one q/k/v/out pointer and KV length per sequence.
// Every sequence has q_len 1, so the entry `index` of each array is that
// sequence's [heads, head_dim] q/out and [kv_len, kv_heads, head_dim] KV cache.
// One launch covers every (sequence, head), so a decode step's attention is one
// kernel for the whole group. Synchronous; no caller scratch.
Status attention_batch(const float* const* q, const float* const* k,
                       const float* const* v, const int* kv_len, float* const* out,
                       int batch, int heads, int kv_heads, int head_dim);

// Group split-KV decode: index `index` of each array is one sequence's
// [heads, head_dim] q/out, [kv_len, kv_heads, head_dim] KV cache, split count,
// and scratch of at least attention_split_scratch(heads, splits[index],
// head_dim) floats. Each sequence keeps the partition its attention_split call
// would use (same chunk boundaries and combine order), so results are bitwise
// with the single-sequence path. One split launch and one combine launch cover
// the whole group. Synchronous.
Status attention_split_batch(const float* const* q, const float* const* k,
                             const float* const* v, const int* kv_len,
                             const int* splits, float* const* partials,
                             float* const* out, int batch, int heads,
                             int kv_heads, int head_dim);

// Append the group's new KV rows: row `index` of k/v [batch, kv_dim] is copied
// into k_caches[index]/v_caches[index] at token position positions[index]. One
// launch replaces the 2*batch row copies a decode step would otherwise issue.
// Synchronous; no caller scratch.
Status attention_kv_append(const float* k, const float* v, float* const* k_caches,
                           float* const* v_caches, const int* positions, int batch,
                           int kv_dim);

// Fused q/k RMS-norm + RoPE prologue for `rows` token rows (default 1, the
// decode width): one launch replaces the q/k RMS-norm pair and both RoPE
// launches. qg is [rows, heads, 2*head_dim] (the gate plane at +head_dim is not
// touched) and its first head_dim values are normalized by q_weight into q_out
// [rows, heads, head_dim]; k is [rows, kv_heads, head_dim] and is normalized by
// k_weight and rotated in place. Token row r's NeoX pair update uses absolute
// position position + r over the first `rot` values. One 256-thread-or-narrower
// block per (row, head) runs the same block_sum at the same width as rms_norm
// for a row of that width, so q_out and k are bitwise with
// rms_norm_strided(qg) + rms_norm(k) + rope_positioned(q) + rope_positioned(k)
// at the same rot and base position. head_dim must be a multiple of 32 and at
// most 256 (the single-block row width); other widths return Unsupported.
// Synchronous; no caller scratch.
constexpr int kAttentionQkNormRopeMaxHeadDim = 256;
constexpr bool attention_qk_norm_rope_supported(int head_dim) {
    return head_dim > 0 && head_dim <= kAttentionQkNormRopeMaxHeadDim &&
           head_dim % 32 == 0;
}
Status attention_qk_norm_rope(const float* qg, float* k, float* q_out,
                              const float* q_weight, const float* k_weight,
                              int heads, int kv_heads, int head_dim, int rot,
                              const float* cos_table, const float* sin_table,
                              int position, float eps, int rows = 1);

// Group variant: the same fused q/k RMS-norm + RoPE prologue for up to
// kBatchKernelMax rows, with each token row's absolute position taken from
// `positions` (rope_positioned_rows's record) instead of position + row. qg, k,
// q_out, weights and cos/sin have the same layouts as attention_qk_norm_rope;
// rows must be in 1..kBatchKernelMax and every position non-negative. Outputs
// are bitwise with rms_norm_strided(qg) + rms_norm(k) + rope_positioned_rows on
// q and k with the same rot, tables and positions. Synchronous; no caller
// scratch.
Status attention_qk_norm_rope_rows(const float* qg, float* k, float* q_out,
                                   const float* q_weight, const float* k_weight,
                                   int heads, int kv_heads, int head_dim, int rot,
                                   const float* cos_table, const float* sin_table,
                                   RopeBatchPositions positions, float eps,
                                   int rows);
}  // namespace instinct::kernel::cuda
