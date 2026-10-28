#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// Batched delta-rule step. `heads` counts value heads and `key_heads` counts
// q/k heads; value head h uses key head h % key_heads. state is device
// [heads, key_dim, value_dim] and is updated in place; q/k are
// [key_heads, key_dim], v/out are [heads, value_dim], and gate/beta are
// [heads] scalars. The CPU reference runs one value head at a time; this shim
// batches them. Synchronous; no caller scratch.
Status gdn_step(float* state, const float* q, const float* k, const float* v,
                const float* gate, const float* beta, int heads, int key_heads,
                int key_dim, int value_dim, float* out);

// Sequential scan over `tokens` positions with the same head mapping. q/k rows
// have qk_stride floats and hold key_heads*key_dim values; v rows have
// v_stride floats and hold heads*value_dim values; out rows use out_stride.
// gate/beta are [tokens, heads]. state is [heads, key_dim, value_dim] and is
// updated in place. One block per (head, 32-column group) processes the whole
// sequence in one launch.
Status gdn_scan(float* state, const float* q, const float* k, const float* v,
                const float* gate, const float* beta, int tokens, int heads,
                int key_heads, int key_dim, int value_dim, int qk_stride,
                int v_stride, int out_stride, float* out);
}  // namespace instinct::kernel::cuda
