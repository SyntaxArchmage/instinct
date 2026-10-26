#pragma once

#include <cstdint>

namespace instinct::kernel::cuda {
enum class Status {
    Ok,
    Unsupported,  // w_type has no CUDA implementation; caller may fall back to CPU
    Error,
};

// Device-resident quantized matrix [out_dim, in_dim] times x [seq, in_dim],
// writing y [seq, out_dim]. All pointers are device pointers; synchronous.
// Q4_0, Q4_1, Q5_K, and Q6_K are implemented for bring-up; other types return
// Unsupported.
// Large seq values are split across launches internally.
Status linear(const void* weight, std::int32_t w_type, const float* x, int seq,
              int out_dim, int in_dim, float* y);
}  // namespace instinct::kernel::cuda
