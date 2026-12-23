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
// updated in place unless initial supplies a separate read-only starting state.
// One block per head and pair of adjacent 32-column groups
// processes the whole sequence in one launch, so each of a head's chunk
// coefficients is computed once for the whole value dimension.
Status gdn_scan(float* state, const float* q, const float* k, const float* v,
                const float* gate, const float* beta, int tokens, int heads,
                int key_heads, int key_dim, int value_dim, int qk_stride,
                int v_stride, int out_stride, float* out,
                const float* initial = nullptr);

// Group scan over a decode batch: one state pointer per sequence; q/k/v are
// [batch, tokens, ...] with the same qk/v/out strides, gate/beta are
// [batch, tokens, heads], and out is [batch, tokens, ...]. One grid covers all
// sequences. Optional initial pointers may be shared across read-only rows;
// each output state must be private to its row.
Status gdn_scan_batch(float* const* states, const float* q, const float* k,
                      const float* v, const float* gate, const float* beta,
                      int batch, int tokens, int heads, int key_heads,
                      int key_dim, int value_dim, int qk_stride, int v_stride,
                      int out_stride, float* out,
                      const float* const* initial = nullptr);
}  // namespace instinct::kernel::cuda
