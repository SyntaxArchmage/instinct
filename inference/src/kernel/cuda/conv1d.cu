#include "conv1d.h"

#include "activation.cuh"
#include "batch_limits.h"
#include "launch.cuh"
#include "reduction.cuh"

#include <cstddef>
#include <type_traits>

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
// The channel-quad stencil carries four channels per channel lane, so its lane
// count is chosen per call width (below) to keep the same channels per block
// and the same block count as the one-channel path.
constexpr int kConvChannelLanes = 64;
constexpr int kConvMaxTokenLanes = 16;
// Channel lanes of the quad stencil. A multi-token launch trades channel lanes
// for token lanes so a block still spans 64 channels and the launch keeps the
// 160-block grid its waves were tuned with; a single-token launch has only one
// token lane and keeps the 64 channel lanes, so its block spans 256 channels.
constexpr int kConvQuadChannelLanes = 16;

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

// Channel-quad stencil: four consecutive channels per thread, so the quad's
// taps are 16-byte words on both sides. The Taps*4 weights are one run of
// consecutive floats in the [channel][tap] layout and are hoisted into
// registers before the token walk (the generic path re-gathers them per token
// and per channel), and a tap of the four channels is one float4 load because a
// channel row is contiguous. The caller only takes this path when the channel
// count is a multiple of four, which is what keeps every input row, ring row and
// output row 16-byte aligned, and when the tap count is one of the compile-time
// stencils below. Per channel the tap order, the f32 accumulator and the silu
// are the generic path's, so the result is bitwise with it.
template <bool Silu, int Taps>
__device__ __forceinline__ void conv1d_quad_block(
    const float* __restrict__ input, float* __restrict__ window,
    const float* __restrict__ kernel, int tokens, int channels, int past,
    float* __restrict__ out) {
    const int channel = 4 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int token_lanes = static_cast<int>(blockDim.y);
    const bool active = channel < channels;
    if (active) {
        float weight[4][Taps];
        const float* taps = kernel + static_cast<std::size_t>(channel) * Taps;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int j = 0; j < Taps; ++j) {
                weight[c][j] = taps[c * Taps + j];
            }
        }
        for (int t = static_cast<int>(threadIdx.y); t < tokens; t += token_lanes) {
            float sums[4] = {};
            if (t + 1 >= Taps) {
                // Every tap lands in the input, in rows t+1-Taps .. t.
                const float* source =
                    input + static_cast<std::size_t>(t + 1 - Taps) * channels +
                    channel;
#pragma unroll
                for (int j = 0; j < Taps; ++j) {
                    const float4 values = *reinterpret_cast<const float4*>(
                        source + static_cast<std::size_t>(j) * channels);
                    const float quad[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sums[c] += weight[c][j] * quad[c];
                    }
                }
            } else {
                // The leading tokens still read the pre-chunk ring rows the walk
                // saw; only they need the ring row of this token, so it is
                // derived here exactly as the generic path derives it.
                int tap = (past + t) % Taps + 1;
                if (tap == Taps) tap = 0;
#pragma unroll
                for (int j = 0; j < Taps; ++j) {
                    const int index = t + 1 + j - Taps;
                    const float* row =
                        index >= 0
                            ? input + static_cast<std::size_t>(index) * channels
                            : window + static_cast<std::size_t>(tap) * channels;
                    const float4 values =
                        *reinterpret_cast<const float4*>(row + channel);
                    const float quad[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sums[c] += weight[c][j] * quad[c];
                    }
                    if (++tap == Taps) tap = 0;
                }
            }
            float4 result = {sums[0], sums[1], sums[2], sums[3]};
            if constexpr (Silu) {
                result = {silu_value(sums[0]), silu_value(sums[1]),
                          silu_value(sums[2]), silu_value(sums[3])};
            }
            *reinterpret_cast<float4*>(
                out + static_cast<std::size_t>(t) * channels + channel) = result;
        }
    }
    // Same barrier and trailing ring rewrite as the generic block; the quad's
    // four channels are one 16-byte copy.
    __syncthreads();
    const int first = tokens > Taps ? tokens - Taps : 0;
    if (active) {
        for (int s = first + static_cast<int>(threadIdx.y); s < tokens;
             s += token_lanes) {
            const int row = (past + s) % Taps;
            *reinterpret_cast<float4*>(
                window + static_cast<std::size_t>(row) * channels + channel) =
                *reinterpret_cast<const float4*>(
                    input + static_cast<std::size_t>(s) * channels + channel);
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

template <bool Silu, int Taps>
__global__ void conv1d_quad_kernel(const float* __restrict__ input,
                                   float* __restrict__ window,
                                   const float* __restrict__ kernel, int tokens,
                                   int channels, int past,
                                   float* __restrict__ out) {
    conv1d_quad_block<Silu, Taps>(input, window, kernel, tokens, channels, past,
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

template <int Taps>
__global__ void conv1d_quad_batch_kernel(const float* __restrict__ input,
                                         WindowPointers windows,
                                         const float* __restrict__ kernel,
                                         int tokens, int channels,
                                         float* __restrict__ out) {
    const int sequence = static_cast<int>(blockIdx.y);
    const std::size_t row_base =
        static_cast<std::size_t>(sequence) * tokens * channels;
    conv1d_quad_block<true, Taps>(input + row_base, windows.window[sequence],
                                  kernel, tokens, channels,
                                  windows.past[sequence], out + row_base);
}

// The fused single-token launch: four channels per thread, and a block wide
// enough that its 512 channels are four whole head rows of the normalization.
constexpr int kConvL2ChannelLanes = kConv1dL2ChannelsPerBlock / 4;
constexpr int kConvL2HeadsPerBlock = kConv1dL2ChannelsPerBlock / kConv1dL2HeadDim;
static_assert(kConvL2ChannelLanes == kConv1dL2HeadDim,
              "one reduction lane must own one head value");

// Fused decode prologue. The conv is the quad block's single-token body, with
// the same tap order and f32 accumulator, but its values go to a shared tile
// instead of straight to out: one barrier later the block's head rows are
// reduced by the same block_sum at the same width as l2_normalize_heads, and
// every channel past the normalized groups is stored raw. One barrier orders
// both the staged reads and the trailing ring rewrite against the conv reads,
// and the heads are separated by a barrier because block_sum reuses its staging
// array. The branch and the barrier are uniform over the block.
template <int Taps>
__global__ void conv1d_quad_l2_kernel(const float* __restrict__ input,
                                      float* __restrict__ window,
                                      const float* __restrict__ kernel,
                                      int channels, int past,
                                      float* __restrict__ out, int normalized,
                                      float eps) {
    chain_wait();
    const int lane = static_cast<int>(threadIdx.x);
    const int block_start = kConv1dL2ChannelsPerBlock * static_cast<int>(blockIdx.x);
    const int channel = block_start + 4 * lane;
    float weight[4][Taps];
    const float* taps = kernel + static_cast<std::size_t>(channel) * Taps;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < Taps; ++j) {
            weight[c][j] = taps[c * Taps + j];
        }
    }
    // Token 0 still reads the pre-chunk ring rows, so the walk starts at the
    // residue row the quad block derives for it.
    int tap = past % Taps + 1;
    if (tap == Taps) tap = 0;
    float sums[4] = {};
#pragma unroll
    for (int j = 0; j < Taps; ++j) {
        const int index = 1 + j - Taps;
        const float* row =
            index >= 0 ? input + static_cast<std::size_t>(index) * channels
                       : window + static_cast<std::size_t>(tap) * channels;
        const float4 values = *reinterpret_cast<const float4*>(row + channel);
        const float quad[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            sums[c] += weight[c][j] * quad[c];
        }
        if (++tap == Taps) tap = 0;
    }
    __shared__ __align__(16) float staged[kConv1dL2ChannelsPerBlock];
    *reinterpret_cast<float4*>(staged + 4 * lane) = {
        silu_value(sums[0]), silu_value(sums[1]), silu_value(sums[2]),
        silu_value(sums[3])};
    __syncthreads();
    // The ring row of the single new token, exactly as the quad block rewrites
    // it after its walk.
    *reinterpret_cast<float4*>(
        window + static_cast<std::size_t>(past % Taps) * channels + channel) =
        *reinterpret_cast<const float4*>(input + channel);
    // One head per iteration: l2_normalize_heads' value, scale and store. A head
    // start is a multiple of its width and `normalized` is a whole number of
    // heads, so a head is either fully normalized or fully raw.
#pragma unroll
    for (int h = 0; h < kConvL2HeadsPerBlock; ++h) {
        const int offset = h * kConv1dL2HeadDim;
        const int head_channel = block_start + offset;
        const float value = staged[offset + lane];
        if (head_channel < normalized) {
            const float inv = rsqrtf(block_sum(value * value) + eps);
            out[static_cast<std::size_t>(head_channel + lane)] = value * inv;
        } else {
            out[static_cast<std::size_t>(head_channel + lane)] = value;
        }
        if (h + 1 < kConvL2HeadsPerBlock) __syncthreads();
    }
    chain_trigger();
}

// Channels one channel lane of the quad stencil covers: four. The block's
// channel span is that times the lane count, which is chosen by the call width.
constexpr int kConvQuadChannelsPerLane = 4;

int conv_quad_lanes(int tokens) {
    return tokens > 1 ? kConvQuadChannelLanes : kConvChannelLanes;
}

int conv_quad_block_count(int channels, int tokens) {
    const int span = kConvQuadChannelsPerLane * conv_quad_lanes(tokens);
    return (channels + span - 1) / span;
}

dim3 conv_block(int tokens) {
    int token_lanes = 1;
    while (token_lanes < kConvMaxTokenLanes && token_lanes < tokens) {
        token_lanes *= 2;
    }
    return dim3(kConvChannelLanes, static_cast<unsigned>(token_lanes));
}

// The quad stencil's block: the same token-lane ladder, over the channel lanes
// its call width gets.
dim3 conv_quad_block(int tokens) {
    return dim3(static_cast<unsigned>(conv_quad_lanes(tokens)),
                conv_block(tokens).y);
}

int conv_block_count(int channels) {
    return (channels + kConvChannelLanes - 1) / kConvChannelLanes;
}

// Dispatches the channel-quad stencil when the shape admits it and reports
// whether it ran. It needs the tap count as a compile-time constant (that is
// what keeps the hoisted weights in registers) and 16-byte-aligned channel
// rows, so it serves the two, three and four-tap stencils on channel counts that
// are multiples of four; every other shape keeps the generic walk. `launch` is
// called with the tap count as an integral_constant.
template <typename Launch>
bool dispatch_conv1d_quad(Launch&& launch, int channels, int kernel_size) {
    if (channels % 4 != 0) return false;
    switch (kernel_size) {
        case 2:
            launch(std::integral_constant<int, 2>{});
            return true;
        case 3:
            launch(std::integral_constant<int, 3>{});
            return true;
        case 4:
            launch(std::integral_constant<int, 4>{});
            return true;
        default:
            return false;
    }
}

template <bool Silu>
Status launch_conv1d(const float* input, float* window, const float* kernel,
                     int tokens, int channels, int kernel_size, int past, float* out) {
    if (input == nullptr || window == nullptr || kernel == nullptr || out == nullptr ||
        tokens <= 0 || channels <= 0 || kernel_size <= 0 || past < 0) {
        return Status::Error;
    }
    const dim3 block = conv_quad_block(tokens);
    const bool quad = dispatch_conv1d_quad(
        [&](auto taps) {
            conv1d_quad_kernel<Silu, decltype(taps)::value>
                <<<conv_quad_block_count(channels, tokens), block>>>(
                    input, window, kernel, tokens, channels, past, out);
        },
        channels, kernel_size);
    if (!quad) {
        conv1d_kernel<Silu><<<conv_block_count(channels), conv_block(tokens)>>>(
            input, window, kernel, tokens, channels, kernel_size, past, out);
    }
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

Status conv1d_silu_l2(const float* input, float* window, const float* kernel,
                      int channels, int kernel_size, int past, float* out,
                      int groups, int dim, float eps) {
    if (input == nullptr || window == nullptr || kernel == nullptr || out == nullptr ||
        channels <= 0 || kernel_size <= 0 || past < 0) {
        return Status::Error;
    }
    if (!conv1d_silu_l2_supported(channels, kernel_size, groups, dim)) {
        return Status::Unsupported;
    }
    const int normalized = groups * dim;
    const unsigned blocks =
        static_cast<unsigned>(channels / kConv1dL2ChannelsPerBlock);
    const bool quad = dispatch_conv1d_quad(
        [&](auto taps) {
            launch_chain(true, dim3(kConvL2ChannelLanes),
                         conv1d_quad_l2_kernel<decltype(taps)::value>,
                         dim3(blocks), input, window, kernel, channels, past, out,
                         normalized, eps);
        },
        channels, kernel_size);
    if (!quad) return Status::Unsupported;
    return finish_launch();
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
    const dim3 block = conv_quad_block(tokens);
    const unsigned sequences = static_cast<unsigned>(batch);
    const bool quad = dispatch_conv1d_quad(
        [&](auto taps) {
            conv1d_quad_batch_kernel<decltype(taps)::value>
                <<<dim3(static_cast<unsigned>(
                            conv_quad_block_count(channels, tokens)),
                        sequences),
                   block>>>(input, pointers, kernel, tokens, channels, out);
        },
        channels, kernel_size);
    if (!quad) {
        conv1d_batch_kernel<true>
            <<<dim3(static_cast<unsigned>(conv_block_count(channels)), sequences),
               conv_block(tokens)>>>(input, pointers, kernel, tokens, channels,
                                     kernel_size, out);
    }
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
