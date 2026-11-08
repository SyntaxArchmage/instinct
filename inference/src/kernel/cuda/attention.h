#pragma once

#include "status.h"

#include <cstddef>

namespace instinct::kernel::cuda {
// Causal GQA attention. q is [q_len, heads, head_dim] device; k and v are
// [kv_len, kv_heads, head_dim] device; out is [q_len, heads, head_dim].
// Query t sits at absolute position kv_len - q_len + t and attends to keys
// 0..position. heads must be a multiple of kv_heads, and head_dim must be a
// multiple of 32 and at most 256. Synchronous; no caller scratch.
Status attention(const float* q, const float* k, const float* v, int q_len, int kv_len,
                 int heads, int kv_heads, int head_dim, float* out);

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

Status attention_split(const float* q, const float* k, const float* v, int kv_len,
                       int heads, int kv_heads, int head_dim, int splits,
                       float* partials, float* out);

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
}  // namespace instinct::kernel::cuda
