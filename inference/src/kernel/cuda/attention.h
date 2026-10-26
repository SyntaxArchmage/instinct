#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// Causal GQA attention. q is [q_len, heads, head_dim] device; k and v are
// [kv_len, kv_heads, head_dim] device; out is [q_len, heads, head_dim].
// Query t sits at absolute position kv_len - q_len + t and attends to keys
// 0..position. heads must be a multiple of kv_heads, and head_dim must be a
// multiple of 32 and at most 256. Synchronous; no caller scratch.
Status attention(const float* q, const float* k, const float* v, int q_len, int kv_len,
                 int heads, int kv_heads, int head_dim, float* out);
}  // namespace instinct::kernel::cuda
