#include "conv1d.h"

#include "activation.cuh"
#include "batch_limits.h"
#include "launch.cuh"

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
struct WindowPointers {
    float* window[kBatchKernelMax];
    int past[kBatchKernelMax];
};

// A block owns one channel tile for the whole token range, so the pre-chunk
// ring reads of the first tokens and the trailing ring rewrites are ordered by
// one barrier instead of the serial walk. A full tile is 1024 threads wide
// because a 6144-channel prefill chunk is latency bound and measured ~25%
// faster than at the 256-thread cap; the token lanes only grow as far as the
// call is wide, so a decode step still runs the whole channel tile in one wave.
constexpr int kConvChannelLanes = 64;
constexpr int kConvMaxTokenLanes = 16;

// Output row t is the same K-tap dot product as the serial walk: tap j reads
// token t + 1 + j - kernel_size, from the pre-chunk ring rows while that index
// is still negative and from the input otherwise. Both branches keep the tap
// order and the f32 accumulator of the walk, so the result is bitwise with the
// serial kernel; the branch is uniform across a warp because it only depends on
// the token lane.
template <bool Silu>
__device__ __forceinline__ float conv1d_value(const float* __restrict__ input,
                                              const float* __restrict__ window,
                                              const float* __restrict__ kernel,
                                              int token, int channel,
                                              int channels, int kernel_size,
                                              int past) {
    const float* weights =
        kernel + static_cast<std::size_t>(channel) * kernel_size;
    float sum = 0.0f;
    if (token + 1 >= kernel_size) {
        // Every tap lands in the input, in rows token+1-kernel_size .. token.
        const float* source =
            input + static_cast<std::size_t>(token + 1 - kernel_size) * channels +
            channel;
        for (int j = 0; j < kernel_size; ++j) {
            sum += weights[j] * source[static_cast<std::size_t>(j) * channels];
        }
    } else {
        // The leading tokens still read the pre-chunk ring rows the walk saw;
        // only they need the ring row of this token, so it is derived here.
        int tap = (past + token) % kernel_size + 1;
        if (tap == kernel_size) tap = 0;
        for (int j = 0; j < kernel_size; ++j) {
            const int index = token + 1 + j - kernel_size;
            const float value =
                index >= 0
                    ? input[static_cast<std::size_t>(index) * channels + channel]
                    : window[static_cast<std::size_t>(tap) * channels + channel];
            sum += weights[j] * value;
            if (++tap == kernel_size) tap = 0;
        }
    }
    if constexpr (Silu) sum = silu_value(sum);
    return sum;
}

template <bool Silu>
__device__ __forceinline__ void conv1d_block(const float* __restrict__ input,
                                             float* __restrict__ window,
                                             const float* __restrict__ kernel,
                                             int tokens, int channels,
                                             int kernel_size, int past,
                                             float* __restrict__ out) {
    const int channel = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int token_lanes = static_cast<int>(blockDim.y);
    const bool active = channel < channels;
    if (active) {
        for (int t = static_cast<int>(threadIdx.y); t < tokens; t += token_lanes) {
            out[static_cast<std::size_t>(t) * channels + channel] =
                conv1d_value<Silu>(input, window, kernel, t, channel, channels,
                                   kernel_size, past);
        }
    }
    // Every thread must join the barrier: the token lanes of one channel all
    // read the ring rows the trailing rewrites overwrite, so the reads have to
    // finish before any lane writes.
    __syncthreads();
    // After the walk the ring row of token s holds the last token with that
    // residue, i.e. the tokens in the trailing kernel_size window.
    const int first = tokens > kernel_size ? tokens - kernel_size : 0;
    if (active) {
        for (int s = first + static_cast<int>(threadIdx.y); s < tokens;
             s += token_lanes) {
            const int row = (past + s) % kernel_size;
            window[static_cast<std::size_t>(row) * channels + channel] =
                input[static_cast<std::size_t>(s) * channels + channel];
        }
    }
}

template <bool Silu>
__global__ void conv1d_kernel(const float* __restrict__ input,
                              float* __restrict__ window,
                              const float* __restrict__ kernel, int tokens,
                              int channels, int kernel_size, int past,
                              float* __restrict__ out) {
    conv1d_block<Silu>(input, window, kernel, tokens, channels, kernel_size, past,
                       out);
}

template <bool Silu>
__global__ void conv1d_batch_kernel(const float* __restrict__ input,
                                    WindowPointers windows,
                                    const float* __restrict__ kernel, int tokens,
                                    int channels, int kernel_size,
                                    float* __restrict__ out) {
    const int sequence = static_cast<int>(blockIdx.y);
    const std::size_t row_base =
        static_cast<std::size_t>(sequence) * tokens * channels;
    conv1d_block<Silu>(input + row_base, windows.window[sequence], kernel, tokens,
                       channels, kernel_size, windows.past[sequence],
                       out + row_base);
}

dim3 conv_block(int tokens) {
    int token_lanes = 1;
    while (token_lanes < kConvMaxTokenLanes && token_lanes < tokens) {
        token_lanes *= 2;
    }
    return dim3(kConvChannelLanes, static_cast<unsigned>(token_lanes));
}

int conv_block_count(int channels) {
    return (channels + kConvChannelLanes - 1) / kConvChannelLanes;
}

template <bool Silu>
Status launch_conv1d(const float* input, float* window, const float* kernel,
                     int tokens, int channels, int kernel_size, int past, float* out) {
    if (input == nullptr || window == nullptr || kernel == nullptr || out == nullptr ||
        tokens <= 0 || channels <= 0 || kernel_size <= 0 || past < 0) {
        return Status::Error;
    }
    conv1d_kernel<Silu><<<conv_block_count(channels), conv_block(tokens)>>>(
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
        <<<dim3(static_cast<unsigned>(conv_block_count(channels)),
                static_cast<unsigned>(batch)),
           conv_block(tokens)>>>(input, pointers, kernel, tokens, channels,
                                 kernel_size, out);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
