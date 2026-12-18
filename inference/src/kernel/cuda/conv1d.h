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

// Decode-width fused prologue: one launch replaces conv1d_silu followed by the
// Q/K head l2 normalization of a single-token row. One 128-lane block owns 512
// channels, four whole head rows at the normalized head width, so each head is
// one block_sum and `rsqrtf(sum + eps)` at the same width as
// l2_normalize_heads, and the rows past the normalized groups stay raw. Out is
// then bitwise with the two-launch sequence
//   conv1d_silu(input, window, kernel, 1, channels, kernel_size, past, out)
//   l2_normalize_heads(out, 1, groups, dim, channels, eps)
// at a supported shape: a 2..4 tap stencil, a channel count that is a multiple
// of the block span, dim == kConv1dL2HeadDim, groups > 0 and groups * dim <=
// channels. The caller keeps the two-launch path for every other shape and
// width, including tokens > 1. Synchronous.
constexpr int kConv1dL2HeadDim = 128;
constexpr int kConv1dL2ChannelsPerBlock = 4 * kConv1dL2HeadDim;
constexpr bool conv1d_silu_l2_supported(int channels, int kernel_size, int groups,
                                        int dim) {
    return channels > 0 && channels % kConv1dL2ChannelsPerBlock == 0 &&
           kernel_size >= 2 && kernel_size <= 4 && dim == kConv1dL2HeadDim &&
           groups > 0 &&
           static_cast<long long>(groups) * dim <=
               static_cast<long long>(channels);
}
Status conv1d_silu_l2(const float* input, float* window, const float* kernel,
                      int channels, int kernel_size, int past, float* out,
                      int groups, int dim, float eps);

// Prefill-width fused prologue: one launch replaces conv1d_silu followed by
// l2_normalize_heads for a multi-token row at a supported shape: a 2..4 tap
// stencil, a channel count that is a multiple of dim == kConv1dL2HeadDim, groups
// > 0 and groups * dim <= channels. One 128-lane head row per block is computed
// over 64-token tiles; the q/k head blocks normalize in registers with the same
// per-head reduction order as the 128-thread l2_normalize_heads block and the
// rows past the normalized groups stay raw. Out and the ring window are bitwise
// with the two-launch sequence
//   conv1d_silu(input, window, kernel, tokens, channels, kernel_size, past, out)
//   l2_normalize_heads(out, tokens, groups, dim, channels, eps).
constexpr bool conv1d_silu_l2_prefill_supported(int channels, int kernel_size,
                                                int groups, int dim) {
    return channels > 0 && channels % kConv1dL2HeadDim == 0 &&
           kernel_size >= 2 && kernel_size <= 4 && dim == kConv1dL2HeadDim &&
           groups > 0 &&
           static_cast<long long>(groups) * dim <=
               static_cast<long long>(channels);
}
Status conv1d_silu_l2_prefill(const float* input, float* window,
                              const float* kernel, int tokens, int channels,
                              int kernel_size, int past, float* out, int groups,
                              int dim, float eps);

// Group variant: one window/past per sequence, input/out are
// [batch, tokens, channels]. Each sequence's ring is independent; the kernel
// launches all sequences in one grid.
Status conv1d_silu_batch(const float* input, float* const* windows,
                         const float* kernel, int tokens, int channels,
                         int kernel_size, const int* pasts, int batch,
                         float* out);

// Batched decode-width fused prologue: one launch replaces conv1d_silu_batch
// followed by l2_normalize_heads for one-token rows. One 64-thread block owns
// 256 channels, two whole 128-channel head rows, so each warp normalizes its
// own head with the same 128-value block_sum order as l2_normalize_heads, the
// rows past the normalized groups stay raw, and each sequence's ring row is
// rewritten after the conv reads. Out and all windows are bitwise with
//   conv1d_silu_batch(input, windows, kernel, 1, channels, kernel_size, pasts,
//                     batch, out)
//   l2_normalize_heads(out, batch, groups, dim, channels, eps)
// at a supported shape: tokens == 1, a 2..4 tap stencil, a channel count that
// is a multiple of 256, dim == kConv1dL2HeadDim, groups > 0 and
// groups * dim <= channels. Every other shape or token width keeps the
// two-launch path. Synchronous.
constexpr int kConv1dL2BatchChannelsPerBlock = 2 * kConv1dL2HeadDim;
constexpr bool conv1d_silu_l2_batch_supported(int tokens, int channels,
                                              int kernel_size, int groups,
                                              int dim) {
    return tokens == 1 && channels > 0 &&
           channels % kConv1dL2BatchChannelsPerBlock == 0 && kernel_size >= 2 &&
           kernel_size <= 4 && dim == kConv1dL2HeadDim && groups > 0 &&
           static_cast<long long>(groups) * dim <=
               static_cast<long long>(channels);
}
Status conv1d_silu_l2_batch(const float* input, float* const* windows,
                            const float* kernel, int tokens, int channels,
                            int kernel_size, const int* pasts, int batch,
                            float* out, int groups, int dim, float eps);
}  // namespace instinct::kernel::cuda
