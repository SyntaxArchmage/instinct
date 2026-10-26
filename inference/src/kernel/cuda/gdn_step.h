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
}  // namespace instinct::kernel::cuda
