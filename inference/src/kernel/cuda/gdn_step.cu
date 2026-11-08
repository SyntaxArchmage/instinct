#include "gdn_step.h"

#include "batch_limits.h"
#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
// Columns and key-dim chunks per thread group: a block covers kColumns columns
// of one head, kChunks lanes per column. Columns are independent, and the two
// key-dim reductions are kChunks-lane shuffles, so the state update spreads
// over 4x more threads than one thread per column.
constexpr int kChunks = 4;
constexpr int kColumns = 32;
constexpr int kBlockThreads = kChunks * kColumns;
// Key-dim cells per lane kept across the delta-rule passes. The update needs
// the full dot product before it can rescale a cell, so the two passes are
// inherent; retaining the cells keeps the second pass off the state array.
// The cached path applies only when a lane's key slice is exactly
// kCachedCells wide; other key_dim keeps the two-pass loop.
constexpr int kCachedCells = 128 / kChunks;
static_assert(kCachedCells * kChunks >= 128, "cache must cover the 27B key_dim");
static_assert(32 % kChunks == 0, "lane groups must divide a warp");
static_assert((kChunks & (kChunks - 1)) == 0, "lane groups must be a power of two");
static_assert(kBlockThreads % 32 == 0, "block must be a whole number of warps");

// One decayed delta-rule cell update; shared by the scan kernels so their
// arithmetic stays identical (batch-vs-single parity is bitwise).
__device__ __forceinline__ float delta_cell(float cell, float key, float decay,
                                            float scratch) {
    return cell * decay + key * scratch;
}

// Cached pass 1: load this lane's cells and key values, and accumulate the dot
// product. Keeping the key values saves the second pass its k re-read.
__device__ __forceinline__ float load_cells(float (&cells)[kCachedCells],
                                            float (&keys)[kCachedCells],
                                            const float* state, const float* key,
                                            int value_dim) {
    float partial = 0.0f;
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        cells[i] = state[static_cast<std::size_t>(i) * value_dim];
        keys[i] = key[i];
        partial += cells[i] * keys[i];
    }
    return partial;
}

// Cached pass 2: rescale each cell, write it back, and accumulate the output.
__device__ __forceinline__ float update_cells(const float (&cells)[kCachedCells],
                                              const float (&keys)[kCachedCells],
                                              float* state, const float* query,
                                              int value_dim, float decay,
                                              float scratch) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        const float cell = delta_cell(cells[i], keys[i], decay, scratch);
        state[static_cast<std::size_t>(i) * value_dim] = cell;
        sum += cell * query[i];
    }
    return sum;
}

// One block per (head, 32-column group); tokens are processed in order so the
// recurrent state advances by one step each.
__global__ void gdn_scan_kernel(float* __restrict__ state,
                                const float* __restrict__ q,
                                const float* __restrict__ k,
                                const float* __restrict__ v,
                                const float* __restrict__ gate,
                                const float* __restrict__ beta, int tokens,
                                int heads, int key_heads, int key_dim, int value_dim,
                                int qk_stride, int v_stride, int out_stride,
                                float* __restrict__ out) {
    const int head = static_cast<int>(blockIdx.y);
    const int column_base = static_cast<int>(blockIdx.x) * kColumns;
    const int column = column_base + static_cast<int>(threadIdx.x) / kChunks;
    const int chunk = static_cast<int>(threadIdx.x) % kChunks;
    const bool valid = column < value_dim;
    const int key_head = head % key_heads;
    float* column_state = state +
                          static_cast<std::size_t>(head) * key_dim * value_dim +
                          (valid ? column : 0);
    const int chunk_size = (key_dim + kChunks - 1) / kChunks;
    const int begin = chunk * chunk_size;
    const int end = min(begin + chunk_size, key_dim);
    const bool cached = valid && end - begin == kCachedCells;
    float* const state_begin =
        column_state + static_cast<std::size_t>(begin) * value_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(key_dim));
    for (int t = 0; t < tokens; ++t) {
        // The decay/update are per-head constants; recomputing them here avoids
        // the shared broadcast's two block barriers per token (a per-warp
        // shuffle broadcast measured slightly slower).
        const std::size_t head_offset =
            static_cast<std::size_t>(t) * heads + head;
        const float decay = expf(gate[head_offset]);
        const float update = beta[head_offset];
        const std::size_t qk_offset =
            static_cast<std::size_t>(t) * qk_stride + key_head * key_dim;
        const float* q_head = q + qk_offset;
        const float* k_head = k + qk_offset;
        float cells[kCachedCells];
        float keys[kCachedCells];
        float partial = 0.0f;
        if (cached) {
            partial =
                load_cells(cells, keys, state_begin, k_head + begin, value_dim);
        } else if (valid) {
            for (int i = begin; i < end; ++i) {
                partial += column_state[static_cast<std::size_t>(i) * value_dim] *
                           k_head[i];
            }
        }
        // Both reductions run for every lane: the shuffles use the full mask.
        partial = warp_sum<kChunks>(partial);
        float scratch = 0.0f;
        if (valid) {
            scratch = (v[static_cast<std::size_t>(t) * v_stride +
                         static_cast<std::size_t>(head) * value_dim + column] -
                       decay * partial) *
                      update;
        }
        float sum = 0.0f;
        if (cached) {
            sum = update_cells(cells, keys, state_begin, q_head + begin, value_dim,
                               decay, scratch);
        } else if (valid) {
            for (int i = begin; i < end; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * value_dim;
                const float cell =
                    delta_cell(column_state[index], k_head[i], decay, scratch);
                column_state[index] = cell;
                sum += cell * q_head[i];
            }
        }
        sum = warp_sum<kChunks>(sum);
        if (chunk == 0 && valid) {
            out[static_cast<std::size_t>(t) * out_stride +
                static_cast<std::size_t>(head) * value_dim + column] = sum * scale;
        }
    }
}

struct StatePointers {
    float* state[kBatchKernelMax];
};

// One block per (head, 32-column group, sequence); tokens are processed in
// order so each sequence's recurrent state advances by one step each. The
// cached path sits at 168 registers, exactly three CTAs per SM; the launch
// bound keeps a later register bump from silently halving occupancy.
__global__ void __launch_bounds__(kBlockThreads, 3) gdn_scan_batch_kernel(
    const __grid_constant__ StatePointers states, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gate, const float* __restrict__ beta, int tokens,
    int heads, int key_heads, int key_dim, int value_dim, int qk_stride,
    int v_stride, int out_stride, float* __restrict__ out) {
    const int sequence = static_cast<int>(blockIdx.z);
    const int head = static_cast<int>(blockIdx.y);
    const int column_base = static_cast<int>(blockIdx.x) * kColumns;
    const int column = column_base + static_cast<int>(threadIdx.x) / kChunks;
    const int chunk = static_cast<int>(threadIdx.x) % kChunks;
    const bool valid = column < value_dim;
    const int key_head = head % key_heads;
    float* state = states.state[sequence];
    float* column_state = state +
                          static_cast<std::size_t>(head) * key_dim * value_dim +
                          (valid ? column : 0);
    const int chunk_size = (key_dim + kChunks - 1) / kChunks;
    const int begin = chunk * chunk_size;
    const int end = min(begin + chunk_size, key_dim);
    float* const state_begin =
        column_state + static_cast<std::size_t>(begin) * value_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(key_dim));
    const std::size_t batch_base = static_cast<std::size_t>(sequence) * tokens;
    for (int t = 0; t < tokens; ++t) {
        const std::size_t row = batch_base + static_cast<std::size_t>(t);
        const std::size_t head_offset = row * heads + head;
        const float decay = expf(gate[head_offset]);
        const float update = beta[head_offset];
        const std::size_t qk_offset =
            row * qk_stride + static_cast<std::size_t>(key_head) * key_dim;
        const float* q_head = q + qk_offset;
        const float* k_head = k + qk_offset;
        const bool cached = valid && end - begin == kCachedCells;
        float cells[kCachedCells];
        float keys[kCachedCells];
        float partial = 0.0f;
        if (cached) {
            partial =
                load_cells(cells, keys, state_begin, k_head + begin, value_dim);
        } else if (valid) {
            for (int i = begin; i < end; ++i) {
                partial += column_state[static_cast<std::size_t>(i) * value_dim] *
                           k_head[i];
            }
        }
        // Both reductions run for every lane: the shuffles use the full mask.
        partial = warp_sum<kChunks>(partial);
        float scratch = 0.0f;
        if (valid) {
            scratch = (v[row * v_stride +
                         static_cast<std::size_t>(head) * value_dim + column] -
                       decay * partial) *
                      update;
        }
        float sum = 0.0f;
        if (cached) {
            sum = update_cells(cells, keys, state_begin, q_head + begin, value_dim,
                               decay, scratch);
        } else if (valid) {
            for (int i = begin; i < end; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * value_dim;
                const float cell =
                    delta_cell(column_state[index], k_head[i], decay, scratch);
                column_state[index] = cell;
                sum += cell * q_head[i];
            }
        }
        sum = warp_sum<kChunks>(sum);
        if (chunk == 0 && valid) {
            out[row * out_stride + static_cast<std::size_t>(head) * value_dim +
                column] = sum * scale;
        }
    }
}
}  // namespace

Status gdn_step(float* state, const float* q, const float* k, const float* v,
                const float* gate, const float* beta, int heads, int key_heads,
                int key_dim, int value_dim, float* out) {
    return gdn_scan(state, q, k, v, gate, beta, 1, heads, key_heads, key_dim,
                    value_dim, key_heads * key_dim, heads * value_dim,
                    heads * value_dim, out);
}

Status gdn_scan(float* state, const float* q, const float* k, const float* v,
                const float* gate, const float* beta, int tokens, int heads,
                int key_heads, int key_dim, int value_dim, int qk_stride,
                int v_stride, int out_stride, float* out) {
    if (state == nullptr || q == nullptr || k == nullptr || v == nullptr ||
        gate == nullptr || beta == nullptr || out == nullptr || tokens <= 0 ||
        heads <= 0 || key_heads <= 0 || heads % key_heads != 0 || key_dim <= 0 ||
        value_dim <= 0 || qk_stride < key_heads * key_dim ||
        v_stride < heads * value_dim || out_stride < heads * value_dim) {
        return Status::Error;
    }
    const int blocks_per_head = (value_dim + kColumns - 1) / kColumns;
    const dim3 grid(static_cast<unsigned>(blocks_per_head),
                    static_cast<unsigned>(heads));
    gdn_scan_kernel<<<grid, kBlockThreads>>>(
        state, q, k, v, gate, beta, tokens, heads, key_heads, key_dim, value_dim,
        qk_stride, v_stride, out_stride, out);
    return finish_launch();
}

Status gdn_scan_batch(float* const* states, const float* q, const float* k,
                      const float* v, const float* gate, const float* beta,
                      int batch, int tokens, int heads, int key_heads,
                      int key_dim, int value_dim, int qk_stride, int v_stride,
                      int out_stride, float* out) {
    if (states == nullptr || q == nullptr || k == nullptr || v == nullptr ||
        gate == nullptr || beta == nullptr || out == nullptr || batch <= 0 ||
        batch > kBatchKernelMax || tokens <= 0 || heads <= 0 || key_heads <= 0 ||
        heads % key_heads != 0 || key_dim <= 0 || value_dim <= 0 ||
        qk_stride < key_heads * key_dim || v_stride < heads * value_dim ||
        out_stride < heads * value_dim) {
        return Status::Error;
    }
    StatePointers pointers{};
    for (int index = 0; index < batch; ++index) {
        pointers.state[index] = states[index];
    }
    const int blocks_per_head = (value_dim + kColumns - 1) / kColumns;
    const dim3 grid(static_cast<unsigned>(blocks_per_head),
                    static_cast<unsigned>(heads),
                    static_cast<unsigned>(batch));
    gdn_scan_batch_kernel<<<grid, kBlockThreads>>>(
        pointers, q, k, v, gate, beta, tokens, heads, key_heads, key_dim,
        value_dim, qk_stride, v_stride, out_stride, out);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
