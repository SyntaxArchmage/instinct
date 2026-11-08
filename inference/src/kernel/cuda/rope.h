#pragma once

#include "batch_limits.h"
#include "status.h"

namespace instinct::kernel::cuda {
// In-place NeoX-style RoPE over [tokens, heads, head_dim] head vectors.
// Pairs i and i + rot/2 inside each head; the remaining tail is unchanged.
// cos_table/sin_table are device pointers to [tokens, rot/2] per-call tables;
// this is rope_positioned with first_position 0. rot == 0 is a no-op and both
// may be null. Synchronous.
Status rope(float* v, int tokens, int heads, int head_dim, int rot,
            const float* cos_table, const float* sin_table);

// Absolute-position variants: the tables cover the whole context and are
// indexed by position instead of token. `first_position + t` addresses the
// table for rope_positioned; rope_positioned_rows uses one position per token
// from a by-value record. Tables are [context, rot/2].
struct RopeBatchPositions {
    int value[kBatchKernelMax];
};

Status rope_positioned(float* v, int tokens, int heads, int head_dim, int rot,
                       const float* cos_table, const float* sin_table,
                       int first_position);
Status rope_positioned_rows(float* v, int tokens, int heads, int head_dim,
                            int rot, const float* cos_table,
                            const float* sin_table, RopeBatchPositions positions);
}  // namespace instinct::kernel::cuda
