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
}  // namespace instinct::kernel::cuda
