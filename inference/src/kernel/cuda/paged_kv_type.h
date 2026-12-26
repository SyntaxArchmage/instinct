#pragma once

// Element type of the paged KV pool. INSTINCT_KV_F16 stores f16 and computes in
// f32: half the bytes per token, at the cost of rounding what attention reads.
#if INSTINCT_KV_F16
#include <cuda_fp16.h>
#endif

#include <type_traits>

namespace instinct::kernel::cuda {
#if INSTINCT_KV_F16
using PagedKv = __half;
#else
using PagedKv = float;
#endif
inline constexpr bool kPagedKvIsF32 = std::is_same_v<PagedKv, float>;
}  // namespace instinct::kernel::cuda
