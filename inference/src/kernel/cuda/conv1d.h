#pragma once

#include "status.h"

namespace instinct::kernel::cuda {
// Causal depthwise convolution over `tokens` new rows, updating the ring window
// in place. input/out are device [tokens, channels], window is
// [kernel_size, channels], and kernel is [channels, kernel_size]. Input row t
// is written to window row (past + t) % kernel_size before convolving, and tap
// j reads row (row + 1 + j) % kernel_size. Synchronous.
Status conv1d(const float* input, float* window, const float* kernel, int tokens,
              int channels, int kernel_size, int past, float* out);

// Same as conv1d with the activation fused into the epilogue:
// out = silu(conv1d(...)).
Status conv1d_silu(const float* input, float* window, const float* kernel, int tokens,
                   int channels, int kernel_size, int past, float* out);

// Group variant: one window/past per sequence, input/out are
// [batch, tokens, channels]. Each sequence's ring is independent; the kernel
// launches all sequences in one grid.
Status conv1d_silu_batch(const float* input, float* const* windows,
                         const float* kernel, int tokens, int channels,
                         int kernel_size, const int* pasts, int batch,
                         float* out);
}  // namespace instinct::kernel::cuda
