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
// The quad stencil's staged route: one block owns kConvQuadTileTokens consecutive
// tokens of one channel group and stages that tile's input window into shared
// once, so an input row is read from global memory once per block instead of
// once per output token that taps it -- the four-tap stencil reads every row four
// times -- and the grid gains a token dimension instead of pinning the launch to
// one block per channel group (160 blocks, 1.4 per SM). The window's rows are the
// input rows themselves, apart from the first tile's leading taps, which are the
// pre-chunk ring rows the walk reads; the block's 4 * Taps weights are staged
// with them because the per-warp register gather every warp repeats is what
// dominates the sector traffic once the grid grows. Measured on the deployed
// 10240-channel, 128-token, four-tap shape (ncu, locked clocks): 16-token tiles
// 19.7 us and 656,640 load sectors, 32-token 17.4 us and 225,280, 64-token
// 14.7 us and 197,120, and 128 tokens as one tile 18.8 us (back to 160 blocks,
// 17% occupancy); the launch this replaces is 17.0 us and 988,160 sectors. The
// tile is 64 because it is the smallest window that keeps five blocks per SM
// filled while halving the halo and the per-block staging cost, so a 128-token
// prefill chunk runs two tiles per channel group.
constexpr int kConvQuadTileTokens = 64;
// Widest staged window over the three tap counts the quad path serves:
// kConvQuadTileTokens + Taps - 1 with Taps at most four.
constexpr int kConvQuadStageRows = kConvQuadTileTokens + 3;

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

// The staged tile: the block's channel group stages its kConvQuadStageRows-row
// window into shared -- one float4 per channel lane per row, so a row costs one
// coalesced 16-byte load per lane -- and its own weights, then every token lane
// reads its Taps taps from there. The tap order, the f32 accumulator and the
// silu are the per-token walk's, and the staged rows are the rows the walk reads
// (input rows, or the pre-chunk ring rows behind the first tile's leading taps),
// so the result is bitwise with it.
template <bool Silu, int Taps>
__device__ __forceinline__ void conv1d_quad_staged(
    const float* __restrict__ input, float* __restrict__ window,
    const float* __restrict__ kernel, int channels, int past, int tile_begin,
    bool active, float* __restrict__ out) {
    __shared__ __align__(16) float staged[kConvQuadStageRows]
                                         [4 * kConvQuadChannelLanes];
    // The tile's own weights: four channels of Taps taps are 4*Taps consecutive
    // floats, so the whole block's span is contiguous and one staging pass of
    // float4 copies replaces the per-warp register gather the per-token walk
    // does (which every warp of a block repeats).
    __shared__ __align__(16) float staged_taps[4 * kConvQuadChannelLanes * 4];
    constexpr int kStageRows = kConvQuadTileTokens + Taps - 1;
    const int lane = static_cast<int>(threadIdx.x);
    const int token_lane = static_cast<int>(threadIdx.y);
    const int channel = 4 * static_cast<int>(blockIdx.x * blockDim.x + lane);
    // The window's first row is the tile's first tap and its rows are the input
    // rows themselves, so a row is one float4 per channel lane; the token lanes
    // walk the rows in token-lane strides so a full window costs two passes. The
    // leading tokens of the first tile tap rows before the call, which the walk
    // reads from the pre-chunk ring: input index i < 0 is ring slot
    // (past + i) mod Taps, the same row the walk derives for it.
    const int token_lanes = static_cast<int>(blockDim.y);
    if (active) {
        for (int r = token_lane; r < kStageRows; r += token_lanes) {
            const int index = tile_begin + 1 - Taps + r;
            const std::size_t row =
                index >= 0 ? static_cast<std::size_t>(index)
                           : static_cast<std::size_t>((past + index + Taps) % Taps);
            const float* source =
                (index >= 0 ? input : window) + row * channels + channel;
            *reinterpret_cast<float4*>(&staged[r][4 * lane]) =
                *reinterpret_cast<const float4*>(source);
        }
    }
    if (token_lane == 0 && active) {
        const float4* source = reinterpret_cast<const float4*>(
            kernel + static_cast<std::size_t>(channel) * Taps);
        float4* target = reinterpret_cast<float4*>(&staged_taps[4 * lane * Taps]);
        for (int q = 0; q < Taps; ++q) {
            target[q] = source[q];
        }
    }
    __syncthreads();
    if (!active) return;
    float weight[4][Taps];
    const float* taps = &staged_taps[4 * lane * Taps];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < Taps; ++j) {
            weight[c][j] = taps[c * Taps + j];
        }
    }
    for (int tt = token_lane; tt < kConvQuadTileTokens; tt += token_lanes) {
        float sums[4] = {};
#pragma unroll
        for (int j = 0; j < Taps; ++j) {
            const float4 values =
                *reinterpret_cast<const float4*>(&staged[tt + j][4 * lane]);
            const float quad[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sums[c] += weight[c][j] * quad[c];
            }
        }
        float4 result = {sums[0], sums[1], sums[2], sums[3]};
        if constexpr (Silu) {
            result = {silu_value(sums[0]), silu_value(sums[1]),
                      silu_value(sums[2]), silu_value(sums[3])};
        }
        *reinterpret_cast<float4*>(
            out + static_cast<std::size_t>(tile_begin + tt) * channels +
            channel) = result;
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
// A block walks the token tile [tile_begin, tile_end); a full tile stages its
// window and reads the taps from shared (see conv1d_quad_staged), and a tile that
// ends before the tile width keeps the per-token walk. Only the launch's first
// tile covers the leading tokens, so it is the one that reads and rewrites the
// pre-chunk ring rows.
template <bool Silu, int Taps>
__device__ __forceinline__ void conv1d_quad_block(
    const float* __restrict__ input, float* __restrict__ window,
    const float* __restrict__ kernel, int tokens, int channels, int past,
    int tile_begin, int tile_end, float* __restrict__ out) {
    const int channel = 4 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int token_lanes = static_cast<int>(blockDim.y);
    const bool active = channel < channels;
    // Only a full tile is staged: a tile that ends before the tile width would
    // stage rows past the call, so it keeps the per-token walk.
    const bool staged = tile_end - tile_begin == kConvQuadTileTokens;
    if (staged) {
        conv1d_quad_staged<Silu, Taps>(input, window, kernel, channels, past,
                                       tile_begin, active, out);
    } else if (active) {
        float weight[4][Taps];
        const float* taps = kernel + static_cast<std::size_t>(channel) * Taps;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int j = 0; j < Taps; ++j) {
                weight[c][j] = taps[c * Taps + j];
            }
        }
        for (int t = tile_begin + static_cast<int>(threadIdx.y); t < tile_end;
             t += token_lanes) {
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
    // four channels are one 16-byte copy. Only the first tile of a launch reads
    // the ring rows, so it is the one that rewrites them.
    __syncthreads();
    if (blockIdx.z != 0) return;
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
    // The prefill conv1d is the consumer of the GDN prologue pair's combined
    // qkv, so its launch is chained: chain_wait() blocks until every
    // prerequisite grid has flushed (the correctness barrier) and
    // chain_trigger() lets the next chained kernel start into this grid's drain.
    // Both are no-ops on an unchained launch, so the plain call sites are
    // unchanged.
    chain_wait();
    const int tile_begin = static_cast<int>(blockIdx.z) * kConvQuadTileTokens;
    const int tile_end = min(tile_begin + kConvQuadTileTokens, tokens);
    conv1d_quad_block<Silu, Taps>(input, window, kernel, tokens, channels, past,
                                  tile_begin, tile_end, out);
    chain_trigger();
}

template <bool Silu>
__global__ void conv1d_batch_kernel(const float* __restrict__ input,
                                    WindowPointers windows,
                                    const float* __restrict__ kernel, int tokens,
                                    int channels, int kernel_size,
                                    float* __restrict__ out) {
    chain_wait();
    const int sequence = static_cast<int>(blockIdx.y);
    const std::size_t row_base =
        static_cast<std::size_t>(sequence) * tokens * channels;
    conv1d_block<Silu>(input + row_base, windows.window[sequence], kernel, tokens,
                       channels, kernel_size, windows.past[sequence],
                       out + row_base);
    chain_trigger();
}

template <int Taps>
__global__ void conv1d_quad_batch_kernel(const float* __restrict__ input,
                                         WindowPointers windows,
                                         const float* __restrict__ kernel,
                                         int tokens, int channels,
                                         float* __restrict__ out) {
    chain_wait();
    const int sequence = static_cast<int>(blockIdx.y);
    const std::size_t row_base =
        static_cast<std::size_t>(sequence) * tokens * channels;
    conv1d_quad_block<true, Taps>(input + row_base, windows.window[sequence],
                                  kernel, tokens, channels,
                                  windows.past[sequence], 0, tokens,
                                  out + row_base);
    chain_trigger();
}

// The fused single-token launch: one 128-thread block owns one head row of the
// normalization. Its first warp covers the head's 128 conv channels four per
// lane, and every thread owns one value of the head's reduction.
constexpr int kConvL2ChannelLanes = kConv1dL2ChannelsPerBlock / 4;
static_assert(kConvL2ChannelLanes == kConv1dL2HeadDim,
              "one reduction lane must own one head value");

// Fused decode prologue. One block owns one head row: its first warp computes
// the head's 128 conv channels as the quad block's single-token body (same tap
// order and f32 accumulator) and stages the silu values in a 128-float shared
// tile, and one barrier later all 128 threads reduce that head row by the same
// block_sum at the same width as l2_normalize_heads. Every head past the
// normalized groups is stored raw. The first warp rewrites the ring row after
// its conv reads, and the single barrier orders the staged reads after every
// warp's staging pass. The branch and the barrier are uniform over the block.
template <int Taps>
__global__ void conv1d_quad_l2_kernel(const float* __restrict__ input,
                                      float* __restrict__ window,
                                      const float* __restrict__ kernel,
                                      int channels, int past,
                                      float* __restrict__ out, int normalized,
                                      float eps) {
    chain_wait();
    const int lane = static_cast<int>(threadIdx.x);
    const int head_channel = kConv1dL2HeadDim * static_cast<int>(blockIdx.x);
    __shared__ __align__(16) float staged[kConv1dL2HeadDim];
    if (lane < kConv1dL2HeadDim / 4) {
        const int channel = head_channel + 4 * lane;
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
        *reinterpret_cast<float4*>(staged + 4 * lane) = {
            silu_value(sums[0]), silu_value(sums[1]), silu_value(sums[2]),
            silu_value(sums[3])};
        // The ring row of the single new token, exactly as the quad block
        // rewrites it after its walk.
        *reinterpret_cast<float4*>(
            window + static_cast<std::size_t>(past % Taps) * channels + channel) =
            *reinterpret_cast<const float4*>(input + channel);
    }
    __syncthreads();
    // l2_normalize_heads' value, scale and store. A head start is a multiple of
    // its width and `normalized` is a whole number of heads, so a head is either
    // fully normalized or fully raw.
    const float value = staged[lane];
    if (head_channel < normalized) {
        const float inv = rsqrtf(block_sum(value * value) + eps);
        out[static_cast<std::size_t>(head_channel + lane)] = value * inv;
    } else {
        out[static_cast<std::size_t>(head_channel + lane)] = value;
    }
    chain_trigger();
}

// Prefill-width fused GDN prologue: one block owns one 128-channel head row
// (32 channel lanes x 4 channels) over a 64-token tile. Each warp is one token
// lane (blockDim.x == 32), so the per-head l2 reduction replays the 128-thread
// l2_normalize_heads block_sum order through a per-warp 128-float shared row:
// four 32-value warp sums, then one warp_sum over lanes 0..3.
constexpr int kConvL2PrefillChannelLanes = kConv1dL2HeadDim / 4;
constexpr int kConvL2PrefillTokenLanes = kConvMaxTokenLanes;
static_assert(kConvL2PrefillChannelLanes * 4 == kConv1dL2HeadDim,
              "one channel lane covers four head values");
static_assert(kConvL2PrefillChannelLanes == 32,
              "one token lane must be one warp");

__device__ __forceinline__ void conv1d_l2_prefill_store(
    float4 result, float* scratch, int lane, bool normalize, float eps,
    float* destination) {
    if (!normalize) {
        *reinterpret_cast<float4*>(destination) = result;
        return;
    }
    *reinterpret_cast<float4*>(scratch + 4 * lane) = result;
    __syncwarp();
    const float v0 = scratch[lane];
    const float v1 = scratch[lane + 32];
    const float v2 = scratch[lane + 64];
    const float v3 = scratch[lane + 96];
    const float s0 = warp_sum(v0 * v0);
    const float s1 = warp_sum(v1 * v1);
    const float s2 = warp_sum(v2 * v2);
    const float s3 = warp_sum(v3 * v3);
    const float partial = lane == 0   ? s0
                          : lane == 1 ? s1
                          : lane == 2 ? s2
                          : lane == 3 ? s3
                                      : 0.0f;
    const float total = warp_sum(partial);
    const float inv = rsqrtf(total + eps);
    *reinterpret_cast<float4*>(destination) = {
        result.x * inv, result.y * inv, result.z * inv, result.w * inv};
}

// Batched decode-width fused prologue: the existing 64-thread two-head conv
// batch block computes its one-token quad with the same leading-window tap walk
// and silu, then each warp normalizes its own 128-channel head with the
// prefill helper's exact l2_normalize_heads block_sum tree before the single
// float4 store. Raw heads past `normalized` store unchanged. The block barrier
// orders every ring read before the trailing row rewrite, exactly as the
// separate conv batch kernel does.
template <int Taps>
__global__ void conv1d_quad_l2_batch_kernel(
    const float* __restrict__ input, WindowPointers windows,
    const float* __restrict__ kernel, int channels, float* __restrict__ out,
    int normalized, float eps) {
    chain_wait();
    __shared__ __align__(16) float scratch[2][kConv1dL2HeadDim];
    const int sequence = static_cast<int>(blockIdx.y);
    const std::size_t row_base = static_cast<std::size_t>(sequence) * channels;
    const float* row_input = input + row_base;
    float* row_window = windows.window[sequence];
    float* row_out = out + row_base;
    const int past = windows.past[sequence];
    const int thread = static_cast<int>(threadIdx.x);
    const int warp = thread >> 5;
    const int lane = thread & 31;
    const int channel =
        4 * static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int head_channel =
        static_cast<int>(blockIdx.x) * kConv1dL2BatchChannelsPerBlock +
        warp * kConv1dL2HeadDim;
    float weight[4][Taps];
    const float* taps = kernel + static_cast<std::size_t>(channel) * Taps;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int j = 0; j < Taps; ++j) {
            weight[c][j] = taps[c * Taps + j];
        }
    }
    float sums[4] = {};
    // Token 0's leading taps read the pre-chunk ring rows, exactly as the
    // non-staged single-token quad block does.
    int tap = past % Taps + 1;
    if (tap == Taps) tap = 0;
#pragma unroll
    for (int j = 0; j < Taps; ++j) {
        const int index = 1 + j - Taps;
        const float* row =
            index >= 0
                ? row_input + static_cast<std::size_t>(index) * channels
                : row_window + static_cast<std::size_t>(tap) * channels;
        const float4 values = *reinterpret_cast<const float4*>(row + channel);
        const float quad[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            sums[c] += weight[c][j] * quad[c];
        }
        if (++tap == Taps) tap = 0;
    }
    const float4 result = {silu_value(sums[0]), silu_value(sums[1]),
                           silu_value(sums[2]), silu_value(sums[3])};
    conv1d_l2_prefill_store(result, scratch[warp], lane,
                            head_channel < normalized, eps,
                            row_out + channel);
    __syncthreads();
    const int ring_row = past % Taps;
    *reinterpret_cast<float4*>(
        row_window + static_cast<std::size_t>(ring_row) * channels + channel) =
        *reinterpret_cast<const float4*>(row_input + channel);
    chain_trigger();
}

template <int Taps>
__global__ void conv1d_quad_l2_prefill_kernel(
    const float* __restrict__ input, float* __restrict__ window,
    const float* __restrict__ kernel, int tokens, int channels, int past,
    float* __restrict__ out, int normalized, float eps) {
    chain_wait();
    const int tile_begin = static_cast<int>(blockIdx.z) * kConvQuadTileTokens;
    const int tile_end = min(tile_begin + kConvQuadTileTokens, tokens);
    __shared__ __align__(16) float staged[kConvQuadStageRows]
                                         [4 * kConvL2PrefillChannelLanes];
    __shared__ __align__(16) float staged_taps[4 * kConvL2PrefillChannelLanes * 4];
    __shared__ __align__(16) float l2_scratch[kConvL2PrefillTokenLanes]
                                              [kConv1dL2HeadDim];
    const int lane = static_cast<int>(threadIdx.x);
    const int token_lane = static_cast<int>(threadIdx.y);
    const int token_lanes = static_cast<int>(blockDim.y);
    const int block_channel = 4 * static_cast<int>(blockIdx.x * blockDim.x);
    const int channel = block_channel + 4 * lane;
    const bool normalize = block_channel < normalized;
    const bool staged_tile = tile_end - tile_begin == kConvQuadTileTokens;
    if (staged_tile) {
        constexpr int kStageRows = kConvQuadTileTokens + Taps - 1;
        for (int r = token_lane; r < kStageRows; r += token_lanes) {
            const int index = tile_begin + 1 - Taps + r;
            const std::size_t row =
                index >= 0 ? static_cast<std::size_t>(index)
                           : static_cast<std::size_t>(
                                 (past + index + Taps) % Taps);
            const float* source =
                (index >= 0 ? input : window) + row * channels + channel;
            *reinterpret_cast<float4*>(&staged[r][4 * lane]) =
                *reinterpret_cast<const float4*>(source);
        }
        if (token_lane == 0) {
            const float4* source = reinterpret_cast<const float4*>(
                kernel + static_cast<std::size_t>(channel) * Taps);
            float4* target =
                reinterpret_cast<float4*>(&staged_taps[4 * lane * Taps]);
            for (int q = 0; q < Taps; ++q) {
                target[q] = source[q];
            }
        }
        __syncthreads();
        float weight[4][Taps];
        const float* taps = &staged_taps[4 * lane * Taps];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int j = 0; j < Taps; ++j) {
                weight[c][j] = taps[c * Taps + j];
            }
        }
        for (int tt = token_lane; tt < kConvQuadTileTokens; tt += token_lanes) {
            float sums[4] = {};
#pragma unroll
            for (int j = 0; j < Taps; ++j) {
                const float4 values =
                    *reinterpret_cast<const float4*>(&staged[tt + j][4 * lane]);
                const float quad[4] = {values.x, values.y, values.z, values.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sums[c] += weight[c][j] * quad[c];
                }
            }
            const float4 result = {silu_value(sums[0]), silu_value(sums[1]),
                                   silu_value(sums[2]), silu_value(sums[3])};
            conv1d_l2_prefill_store(
                result, &l2_scratch[token_lane][0], lane, normalize, eps,
                out + static_cast<std::size_t>(tile_begin + tt) * channels +
                    channel);
        }
    } else {
        float weight[4][Taps];
        const float* taps = kernel + static_cast<std::size_t>(channel) * Taps;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int j = 0; j < Taps; ++j) {
                weight[c][j] = taps[c * Taps + j];
            }
        }
        for (int t = tile_begin + token_lane; t < tile_end; t += token_lanes) {
            float sums[4] = {};
            if (t + 1 >= Taps) {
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
            const float4 result = {silu_value(sums[0]), silu_value(sums[1]),
                                   silu_value(sums[2]), silu_value(sums[3])};
            conv1d_l2_prefill_store(
                result, &l2_scratch[token_lane][0], lane, normalize, eps,
                out + static_cast<std::size_t>(t) * channels + channel);
        }
    }
    __syncthreads();
    if (blockIdx.z == 0) {
        const int first = tokens > Taps ? tokens - Taps : 0;
        for (int s = first + token_lane; s < tokens; s += token_lanes) {
            const int row = (past + s) % Taps;
            *reinterpret_cast<float4*>(
                window + static_cast<std::size_t>(row) * channels + channel) =
                *reinterpret_cast<const float4*>(
                    input + static_cast<std::size_t>(s) * channels + channel);
        }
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
    // One token tile per block group: the staged route reads each input row once
    // per tile, so the grid scales with the call width instead of pinning the
    // launch to one block per channel group.
    const int token_tiles =
        (tokens + kConvQuadTileTokens - 1) / kConvQuadTileTokens;
    const bool quad = dispatch_conv1d_quad(
        [&](auto taps) {
            launch_chain(true, block,
                         conv1d_quad_kernel<Silu, decltype(taps)::value>,
                         dim3(static_cast<unsigned>(
                                  conv_quad_block_count(channels, tokens)),
                              1, static_cast<unsigned>(token_tiles)),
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
        static_cast<unsigned>(channels / kConv1dL2HeadDim);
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

Status conv1d_silu_l2_prefill(const float* input, float* window,
                              const float* kernel, int tokens, int channels,
                              int kernel_size, int past, float* out, int groups,
                              int dim, float eps) {
    if (input == nullptr || window == nullptr || kernel == nullptr ||
        out == nullptr || tokens <= 0 || channels <= 0 || kernel_size <= 0 ||
        past < 0) {
        return Status::Error;
    }
    if (!conv1d_silu_l2_prefill_supported(channels, kernel_size, groups, dim)) {
        return Status::Unsupported;
    }
    const int normalized = groups * dim;
    const int token_tiles =
        (tokens + kConvQuadTileTokens - 1) / kConvQuadTileTokens;
    const unsigned channel_blocks =
        static_cast<unsigned>(channels / kConv1dL2HeadDim);
    const dim3 block(kConvL2PrefillChannelLanes, kConvL2PrefillTokenLanes);
    const bool quad = dispatch_conv1d_quad(
        [&](auto taps) {
            launch_chain(true, block,
                         conv1d_quad_l2_prefill_kernel<decltype(taps)::value>,
                         dim3(channel_blocks, 1,
                              static_cast<unsigned>(token_tiles)),
                         input, window, kernel, tokens, channels, past, out,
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
            launch_chain(true, block,
                         conv1d_quad_batch_kernel<decltype(taps)::value>,
                         dim3(static_cast<unsigned>(
                                  conv_quad_block_count(channels, tokens)),
                              sequences),
                         input, pointers, kernel, tokens, channels, out);
        },
        channels, kernel_size);
    if (!quad) {
        launch_chain(true, conv_block(tokens), conv1d_batch_kernel<true>,
                     dim3(static_cast<unsigned>(conv_block_count(channels)),
                          sequences),
                     input, pointers, kernel, tokens, channels, kernel_size, out);
    }
    return finish_launch();
}

Status conv1d_silu_l2_batch(const float* input, float* const* windows,
                            const float* kernel, int tokens, int channels,
                            int kernel_size, const int* pasts, int batch,
                            float* out, int groups, int dim, float eps) {
    if (input == nullptr || windows == nullptr || kernel == nullptr ||
        pasts == nullptr || out == nullptr || tokens <= 0 || channels <= 0 ||
        kernel_size <= 0 || batch <= 0 || batch > kBatchKernelMax) {
        return Status::Error;
    }
    if (!conv1d_silu_l2_batch_supported(tokens, channels, kernel_size, groups,
                                        dim)) {
        return Status::Unsupported;
    }
    WindowPointers pointers{};
    for (int index = 0; index < batch; ++index) {
        pointers.window[index] = windows[index];
        pointers.past[index] = pasts[index];
    }
    const int normalized = groups * dim;
    const unsigned sequences = static_cast<unsigned>(batch);
    const bool quad = dispatch_conv1d_quad(
        [&](auto taps) {
            launch_chain(true, dim3(kConvChannelLanes),
                         conv1d_quad_l2_batch_kernel<decltype(taps)::value>,
                         dim3(static_cast<unsigned>(
                                  channels / kConv1dL2BatchChannelsPerBlock),
                              sequences),
                         input, pointers, kernel, channels, out, normalized, eps);
        },
        channels, kernel_size);
    if (!quad) return Status::Unsupported;
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
