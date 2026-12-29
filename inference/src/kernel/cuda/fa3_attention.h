#pragma once

#include "paged_kv_type.h"
#include "status.h"

namespace instinct::kernel::cuda {
#if INSTINCT_WITH_FA3
// Causal attention over one layer's paged KV pool with the FlashAttention-3
// Hopper kernels (third_party/flash-attention). Same operands as
// attention_paged: q and out are f32 [q_len, heads, head_dim], the pool is
// [num_blocks, block_tokens, kv_heads, head_dim] and block_table holds the
// physical block of every logical block up to kv_len. FA3 computes in f16, so
// q is rounded on the way in and the result on the way out. Single sequence.
// Synchronous unless under DeferSync.
Status attention_paged_fa3(const float* q, const PagedKv* k_pool,
                           const PagedKv* v_pool, const int* block_table,
                           int block_tokens, int q_len, int kv_len, int heads,
                           int kv_heads, int head_dim, float* out);

// True when the build carries FA3 for this shape and the current device runs
// it: an f16 pool, head_dim 256 and an SM90 GPU.
bool attention_paged_fa3_supported(int heads, int kv_heads, int head_dim);
#else
// Built without FA3: nothing supports it, and callers need no #if.
inline bool attention_paged_fa3_supported(int, int, int) { return false; }
inline Status attention_paged_fa3(const float*, const PagedKv*, const PagedKv*, const int*,
                                  int, int, int, int, int, int, float*) {
    return Status::Unsupported;
}
#endif
}  // namespace instinct::kernel::cuda
