#include "conv1d.h"

#include "activation.cuh"
#include "batch_limits.h"
#include "launch.cuh"
#include "reduction.cuh"

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
struct WindowPointers {
    float* window[kBatchKernelMax];
    int past[kBatchKernelMax];
};
// Each thread owns one channel and walks the token sequence in order, so the
// ring write and the tap reads of that channel are ordered without barriers.
template <bool Silu>
__global__ void conv1d_kernel(const float* __restrict__ input,
                              float* __restrict__ window,
                              const float* __restrict__ kernel, int tokens,
                              int channels, int kernel_size, int past,
                              float* __restrict__ out) {
    const int channel =
        static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels) return;
    for (int t = 0; t < tokens; ++t) {
        const int row = (past + t) % kernel_size;
        window[static_cast<std::size_t>(row) * channels + channel] =
            input[static_cast<std::size_t>(t) * channels + channel];
        int tap = row + 1;
        if (tap == kernel_size) tap = 0;
        float sum = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            sum += kernel[static_cast<std::size_t>(channel) * kernel_size + j] *
                   window[static_cast<std::size_t>(tap) * channels + channel];
            if (++tap == kernel_size) tap = 0;
        }
        if constexpr (Silu) sum = silu_value(sum);
        out[static_cast<std::size_t>(t) * channels + channel] = sum;
    }
}

template <bool Silu>
__global__ void conv1d_batch_kernel(const float* __restrict__ input,
                                    WindowPointers windows,
                                    const float* __restrict__ kernel, int tokens,
                                    int channels, int kernel_size,
                                    float* __restrict__ out) {
    const int sequence = static_cast<int>(blockIdx.y);
    const int channel =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
        static_cast<int>(threadIdx.x);
    if (channel >= channels) return;
    float* window = windows.window[sequence];
    const int past = windows.past[sequence];
    const std::size_t row_base =
        static_cast<std::size_t>(sequence) * tokens * channels;
    for (int t = 0; t < tokens; ++t) {
        const int row = (past + t) % kernel_size;
        window[static_cast<std::size_t>(row) * channels + channel] =
            input[row_base + static_cast<std::size_t>(t) * channels + channel];
        int tap = row + 1;
        if (tap == kernel_size) tap = 0;
        float sum = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            sum += kernel[static_cast<std::size_t>(channel) * kernel_size + j] *
                   window[static_cast<std::size_t>(tap) * channels + channel];
            if (++tap == kernel_size) tap = 0;
        }
        if constexpr (Silu) sum = silu_value(sum);
        out[row_base + static_cast<std::size_t>(t) * channels + channel] = sum;
    }
}

template <bool Silu>
Status launch_conv1d(const float* input, float* window, const float* kernel,
                     int tokens, int channels, int kernel_size, int past, float* out) {
    if (input == nullptr || window == nullptr || kernel == nullptr || out == nullptr ||
        tokens <= 0 || channels <= 0 || kernel_size <= 0 || past < 0) {
        return Status::Error;
    }
    conv1d_kernel<Silu><<<block_count(channels), warp_threads(channels)>>>(
        input, window, kernel, tokens, channels, kernel_size, past, out);
    return finish_launch();
}
}  // namespace

Status conv1d(const float* input, float* window, const float* kernel, int tokens,
              int channels, int kernel_size, int past, float* out) {
    return launch_conv1d<false>(input, window, kernel, tokens, channels, kernel_size,
                                past, out);
}

Status conv1d_silu(const float* input, float* window, const float* kernel, int tokens,
                   int channels, int kernel_size, int past, float* out) {
    return launch_conv1d<true>(input, window, kernel, tokens, channels, kernel_size,
                               past, out);
}

Status conv1d_silu_batch(const float* input, float* const* windows,
                         const float* kernel, int tokens, int channels,
                         int kernel_size, const int* pasts, int batch,
                         float* out) {
    if (input == nullptr || windows == nullptr || kernel == nullptr ||
        pasts == nullptr || out == nullptr || tokens <= 0 || channels <= 0 ||
        kernel_size <= 0 || batch <= 0 || batch > kBatchKernelMax) {
        return Status::Error;
    }
    WindowPointers pointers{};
    for (int index = 0; index < batch; ++index) {
        pointers.window[index] = windows[index];
        pointers.past[index] = pasts[index];
    }
    conv1d_batch_kernel<true>
        <<<dim3(block_count(channels), static_cast<unsigned>(batch)),
           warp_threads(channels)>>>(input, pointers, kernel, tokens, channels,
                                     kernel_size, out);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
