#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// In-place NeoX-style RoPE over [tokens, heads, head_dim] head vectors.
// Pairs i and i + rot/2 inside each head; the remaining tail is unchanged.
// cos_table/sin_table are device pointers to [tokens, rot/2] tables for the
// absolute positions of these tokens; rot == 0 is a no-op and both may be null.
// Tables are generated on the host with kernel::rope_tables and uploaded per
// chunk; device-side table caching is not part of this shim. Synchronous.
Status rope(float* v, int tokens, int heads, int head_dim, int rot,
            const float* cos_table, const float* sin_table);
}  // namespace instinct::kernel::cuda
