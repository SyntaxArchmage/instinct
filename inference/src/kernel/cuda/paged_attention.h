#pragma once

#include "status.h"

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
// 32 and at most 256 (the same bound as the contiguous kernels). It supports
// prefill and single-sequence decode; a grouped/split-KV paged ladder and the
// paged KV writer are later stage-2 slices.
Status attention_paged(const float* q, const float* k_pool, const float* v_pool,
                       const int* block_table, int block_tokens, int q_len,
                       int kv_len, int heads, int kv_heads, int head_dim,
                       float* out);
}  // namespace instinct::kernel::cuda
