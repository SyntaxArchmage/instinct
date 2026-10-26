#pragma once

#include "status.h"

#include <cstdint>

namespace instinct::kernel::cuda {
// Row gather from a device-resident [vocab, hidden] table of `type`.
// tokens is device [count]; out is [count, hidden]. Token values must be in
// [0, vocab), which the caller guarantees. F32, Q4_0, Q4_1, Q8_0, Q5_K, and
// Q6_K are implemented; other types return Unsupported. Synchronous.
Status embedding_lookup(const void* table, std::int32_t type,
                        const std::int32_t* tokens, int count, int hidden, float* out);
}  // namespace instinct::kernel::cuda
