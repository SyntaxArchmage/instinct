#pragma once

#include <cuda_runtime.h>

namespace instinct::kernel::cuda {
// Shared attention math and shape limits used by both the contiguous and
// paged paths. Values is head_dim / 32 (one 32-lane warp span per value).
constexpr int kMaxAttentionValues = 8;
constexpr int kMaxAttentionHeadDim = kMaxAttentionValues * 32;
constexpr float kLog2E = 1.4426950408889634f;

// GQA shape preconditions shared by the attention entry points; callers keep
// their own head_dim support checks so the returned Status stays specific.
inline bool valid_attention_gqa(int heads, int kv_heads, int head_dim) {
    return heads > 0 && kv_heads > 0 && heads % kv_heads == 0 && head_dim > 0;
}

// Base-2 exponential that flushes results below 2^-126 to zero. The deep
// prefill split uses it to skip the denormal fix-up that exp2f's compiled
// form carries; normal-range results are the same MUFU value.
__device__ __forceinline__ float exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// One online-softmax update for a new key score; shared by the single- and
// multi-head instantiations so their per-head arithmetic is identical. Ftz
// selects exp2_ftz for the weights; the default keeps exp2f.
template <int Values, bool Ftz = false>
__device__ __forceinline__ void softmax_update(float score,
                                               const float (&value)[Values],
                                               float (&acc)[Values],
                                               float& running_max,
                                               float& running_sum) {
    if (score > running_max) {
        const float old_weight =
            Ftz ? exp2_ftz(running_max - score) : exp2f(running_max - score);
        running_sum *= old_weight;
#pragma unroll
        for (int i = 0; i < Values; ++i) acc[i] *= old_weight;
        running_max = score;
        running_sum += 1.0f;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            acc[i] += value[i];
        }
    } else {
        const float weight =
            Ftz ? exp2_ftz(score - running_max) : exp2f(score - running_max);
        running_sum += weight;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            acc[i] += weight * value[i];
        }
    }
}
}  // namespace instinct::kernel::cuda
