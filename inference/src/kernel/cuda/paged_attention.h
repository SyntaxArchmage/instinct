#pragma once

#include "paged_kv_type.h"
#include "status.h"

#include <cstdint>

namespace instinct::kernel::cuda {
// Causal GQA attention over one layer's paged KV pool. q is
// [q_len, heads, head_dim]; k_pool and v_pool are
// [num_blocks, block_tokens, kv_heads, head_dim], one contiguous physical block
// per `num_blocks` slot. `block_table` is a device array of
// ceil(kv_len / block_tokens) physical block ids in logical token order: key
// position p reads block_table[p / block_tokens] at slot p % block_tokens.
// Query row t sits at absolute position kv_len - q_len + t and attends to keys
// 0..position. Out is [q_len, heads, head_dim].
//
// The pool is per full-attention layer: every layer uses the same logical
// block_table (and therefore the same physical block ids) over its own
// [num_blocks, block_tokens, kv_heads, head_dim] K/V slab. This is the
// indirect-addressing operator the paged radix backend needs; the contiguous
// attention kernels are unchanged. Synchronous; head_dim must be a multiple of
// 32 and at most 256 (the same bound as the contiguous kernels), and the
// row-at-a-time shapes need 16-byte aligned k_pool / v_pool (device
// allocations are; misaligned pools return Unsupported). It supports prefill
// and single-sequence decode; attention_paged_split is the split-KV decode.
Status attention_paged(const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
                       const int* block_table, int block_tokens, int q_len,
                       int kv_len, int heads, int kv_heads, int head_dim,
                       float* out);

// Decode split-KV paged attention: q is [1, heads, head_dim]; each head's key
// range [0, kv_len) is cut into `splits` contiguous chunks (splits may exceed
// kv_len; empty chunks contribute nothing), one warp per (head, split) writes
// an online-softmax partial into `partials` (the attention_split_scratch
// layout: values [heads, splits, head_dim] then (max, sum) stats per
// (head, split)), and one combine pass per head folds the splits in the
// contiguous path's order, writing out [1, heads, head_dim]. The result is
// bitwise with the contiguous split-KV path. k_pool and v_pool must be 16-byte
// aligned (device allocations are; misaligned pools return Unsupported).
// head_dim follows the same multiple-of-32/at-most-256 bound as
// attention_paged. Synchronous.
// Optional gated q8 epilogue, as attention_paged_split_batch's: `gate` (head
// 0's gate row) and `generation` must be supplied together.
Status attention_paged_split(const float* q, const PagedKv* k_pool,
                             const PagedKv* v_pool, const int* block_table,
                             int block_tokens, int kv_len, int heads,
                             int kv_heads, int head_dim, int splits,
                             float* partials, float* out,
                             const float* gate = nullptr, int gate_stride = 0,
                             std::uint64_t* generation = nullptr);

// Grouped paged split-KV decode: q/block_tables/partials/out/kv_len/splits
// index one sequence each, all sharing one layer's k_pool/v_pool slab and
// block_tokens. Each sequence has its own split count; one split launch and one
// combine launch cover the whole group (shallow ungrouped batches run one fused
// split+combine launch per (sequence, head) instead), with each row bitwise
// with attention_paged_split; `partials` is still required scratch even when
// the fused path leaves it untouched. k_pool and v_pool must be 16-byte aligned
// (device allocations are; misaligned pools return Unsupported). batch must be
// in 1..kBatchKernelMax; head_dim
// follows the same multiple-of-32/at-most-256 bound as attention_paged.
// Synchronous.
// Optional gated q8 epilogue for the whole batch: `gates` and `generation`
// must be supplied together (else Error). When supplied, the combine
// multiplies by sigmoid gate, fills `out`, and writes the lane-major q8
// workspace bitwise with ungated split + sigmoid_mul_strided_q8, and
// *generation is advanced on success. `gate_stride >= head_dim`; there is no
// split-count limit (shallow ungrouped batches still take the fused kernel).
Status attention_paged_split_batch(
    const float* const* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* const* block_tables, const int* kv_len, const int* splits,
    int block_tokens, int batch, int heads, int kv_heads, int head_dim,
    float* const* partials, float* const* out,
    const float* const* gates = nullptr, int gate_stride = 0,
    std::uint64_t* generation = nullptr);

// Prefill key-split paged attention: q is [q_len, heads, head_dim] over a
// paged KV pool with kv_len >= q_len, `splits` matching
// attention_prefill_splits(q_len, kv_len, heads). Partials use the
// attention_prefill_split_scratch(q_len, heads, splits, head_dim) layout
// (values [q_len, heads, splits, head_dim] then (max, sum) stats per
// (row, head, split)). Split boundaries and the combine fold match the
// contiguous prefill split path, so the result is bitwise with it. Synchronous.
// Optional gated epilogue: when `gate` and `tile` are supplied, the combine
// folds gate*attention into `out` and fills the row-major f16 tile bitwise
// with the contiguous gated prefill combine (gate_stride >= head_dim; wide
// head_dim % 128 == 0 requires 16-byte aligned gate and 4-byte aligned tile).
Status attention_paged_prefill_split(
    const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int q_len, int kv_len,
    int heads, int kv_heads, int head_dim, int splits, float* partials,
    float* out, const float* gate = nullptr, int gate_stride = 0,
    void* tile = nullptr);

// Grouped paged decode: q/out/block_table/kv_len index one sequence each
// (host arrays of device pointers/values, all sharing one layer's k_pool /
// v_pool slab and block_tokens). Each sequence has q_len 1 and its own logical
// block_table; one launch covers every (sequence, head). batch must be in
// 1..kBatchKernelMax; each table needs at least ceil(kv_len[i] / block_tokens)
// entries; head_dim and pool alignment follow attention_paged (other widths
// or misaligned pools return Unsupported). Synchronous.
Status attention_paged_batch(const float* const* q, const PagedKv* k_pool,
                             const PagedKv* v_pool,
                             const int* const* block_tables, const int* kv_len,
                             int block_tokens, int batch, int heads,
                             int kv_heads, int head_dim, float* const* out);

// Append one sequence's new KV rows into a paged pool. k/v are [rows, kv_dim]
// (kv_dim = kv_heads * head_dim); row r is written at absolute token position
// start_position + r, mapping logical block through the device block_table
// into k_pool/v_pool [num_blocks, block_tokens, kv_dim]. Synchronous; the
// caller owns block_table lifetime and length (at least ceil((start_position +
// rows) / block_tokens)).
Status attention_kv_append_paged(const float* k, const float* v, PagedKv* k_pool,
                                 PagedKv* v_pool, const int* block_table,
                                 int block_tokens, int start_position, int rows,
                                 int kv_dim);

// Gather paged KV rows back to a contiguous buffer: positions
// [start_position, start_position + rows) are read through the device
// block_table from k_pool/v_pool [num_blocks, block_tokens, kv_dim] into
// k_out/v_out [rows, kv_dim]. Synchronous; the inverse of
// attention_kv_append_paged, used by paged state offload and cloning.
Status attention_kv_gather_paged(const PagedKv* k_pool, const PagedKv* v_pool,
                                 const int* block_table, int block_tokens,
                                 int start_position, int rows, int kv_dim,
                                 float* k_out, float* v_out);

// Copy `length` logical KV rows directly between two paged pools through their
// device block tables (source and destination may use different block_tokens
// and physical block ids). Callers must avoid overlapping source/destination
// rows within one launch when using the same pool. Synchronous.
Status attention_paged_kv_copy(const PagedKv* src_k_pool, const PagedKv* src_v_pool,
                               const int* src_block_table, int src_block_tokens,
                               PagedKv* dst_k_pool, PagedKv* dst_v_pool,
                               const int* dst_block_table, int dst_block_tokens,
                               int start_position, int rows, int kv_dim);

// Grouped decode paged append: row b of k/v [batch, kv_dim] is written at
// positions[b] through block_tables[b] into the shared k_pool/v_pool slab.
// block_tables and positions are host arrays of length batch; each table is a
// device pointer with at least ceil((positions[b] + 1) / block_tokens) entries.
// batch must be in 1..kBatchKernelMax. Synchronous.
Status attention_kv_append_paged_batch(const float* k, const float* v,
                                       PagedKv* k_pool, PagedKv* v_pool,
                                       const int* const* block_tables,
                                       int block_tokens, const int* positions,
                                       int batch, int kv_dim);
}  // namespace instinct::kernel::cuda
