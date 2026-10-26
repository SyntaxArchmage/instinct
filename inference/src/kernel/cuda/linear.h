#pragma once

#include <cstdint>

namespace instinct::kernel::cuda {
// Device-resident quantized matrix [out_dim, in_dim] times x [seq, in_dim],
// writing y [seq, out_dim]. All pointers are device pointers; synchronous.
// `w_type` is a GGML type: Q4_0 and Q6_K are implemented for bring-up; other
// types return false. Large seq values are split across launches internally.
bool linear(const void* weight, std::int32_t w_type, const float* x, int seq,
            int out_dim, int in_dim, float* y);
}  // namespace instinct::kernel::cuda
