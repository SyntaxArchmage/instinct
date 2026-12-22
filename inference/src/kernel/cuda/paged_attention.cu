#include "paged_attention.h"

#include "attention_math.cuh"
#include "batch_limits.h"
#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
namespace {
template <int Values>
__device__ __forceinline__ void paged_attention_range(
    const float* q_row, const float* k_pool, const float* v_pool,
    const int* block_table, int block_tokens, int begin, int end, int kv_head,
    int kv_heads, float (&acc)[Values], float& running_max,
    float& running_sum) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const std::size_t kv_stride =
        static_cast<std::size_t>(kv_heads) * kHeadDim;
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));
    float q_values[Values];
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        q_values[i] = q_row[lane + 32 * i] * scale;
    }
    const int first_block = begin / block_tokens;
    const int last_block = (end - 1) / block_tokens;
    for (int logical = first_block; logical <= last_block; ++logical) {
        const int physical = block_table[logical];
        const int block_start = logical * block_tokens;
        const int first_slot = logical == first_block ? begin - block_start : 0;
        const int last_slot = logical == last_block
                                  ? (end - 1) - block_start
                                  : block_tokens - 1;
        const std::size_t base =
            (static_cast<std::size_t>(physical) * block_tokens) * kv_stride +
            static_cast<std::size_t>(kv_head) * kHeadDim + lane;
        const float* k_row = k_pool + base;
        const float* v_row = v_pool + base;
        for (int slot = first_slot; slot <= last_slot; ++slot) {
            const std::size_t offset =
                static_cast<std::size_t>(slot) * kv_stride;
            float k_values[Values];
            float v_values[Values];
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                k_values[i] = k_row[offset + 32 * i];
                v_values[i] = v_row[offset + 32 * i];
            }
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < Values; ++i) dot += q_values[i] * k_values[i];
            softmax_update<Values>(warp_sum(dot), v_values, acc, running_max,
                                   running_sum);
        }
    }
}

template <int Values>
__device__ __forceinline__ void paged_attention_head(
    const float* q_row, const float* k_pool, const float* v_pool,
    const int* block_table, int block_tokens, int kv_head, int position,
    int kv_heads, float* out_row) {
    const int lane = threadIdx.x & 31;
    float acc[Values] = {};
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    paged_attention_range<Values>(q_row, k_pool, v_pool, block_table,
                                  block_tokens, 0, position + 1, kv_head,
                                  kv_heads, acc, running_max, running_sum);
    const float inv_sum = 1.0f / running_sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        out_row[lane + 32 * i] = acc[i] * inv_sum;
    }
}

struct PagedSequence {
    const float* q;
    const int* block_table;
    int q_len;
    int kv_len;
    float* out;
};

struct PagedAttentionBatch {
    PagedSequence sequences[kBatchKernelMax];
};

template <int Values>
__device__ __forceinline__ void paged_attention_split_head(
    const float* q_row, const float* k_pool, const float* v_pool,
    const int* block_table, int block_tokens, int kv_len, int head,
    int split, int splits, int kv_head, int kv_heads, float* partials) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int chunk = (kv_len + splits - 1) / splits;
    const int split_start = split * chunk < kv_len ? split * chunk : kv_len;
    const int split_end =
        split_start + chunk < kv_len ? split_start + chunk : kv_len;
    float* part = partials +
                  (static_cast<std::size_t>(head) * splits + split) *
                      (kHeadDim + 2);
    if (split_start >= split_end) {
        if (lane == 0) {
            part[kHeadDim] = -INFINITY;
            part[kHeadDim + 1] = 0.0f;
        }
        return;
    }
    float acc[Values] = {};
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    paged_attention_range<Values>(q_row, k_pool, v_pool, block_table,
                                  block_tokens, split_start, split_end, kv_head,
                                  kv_heads, acc, running_max, running_sum);
#pragma unroll
    for (int i = 0; i < Values; ++i) part[lane + 32 * i] = acc[i];
    if (lane == 0) {
        part[kHeadDim] = running_max;
        part[kHeadDim + 1] = running_sum;
    }
}

template <int Values>
__global__ void attention_paged_split_kernel(
    const float* __restrict__ q, const float* __restrict__ k_pool,
    const float* __restrict__ v_pool, const int* __restrict__ block_table,
    int block_tokens, int kv_len, int heads, int kv_heads, int splits,
    float* __restrict__ partials) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    const int warp = static_cast<int>(blockIdx.x);
    const int head = warp / splits;
    const int split = warp - head * splits;
    const int kv_head = head / (heads / kv_heads);
    paged_attention_split_head<Values>(
        q + static_cast<std::size_t>(head) * kHeadDim, k_pool, v_pool,
        block_table, block_tokens, kv_len, head, split, splits, kv_head,
        kv_heads, partials);
    chain_trigger();
}

template <int Values>
__global__ void attention_paged_combine_kernel(
    const float* __restrict__ partials, int heads, int splits,
    float* __restrict__ out) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    const int head = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x & 31;
    const float* base =
        partials + static_cast<std::size_t>(head) * splits * (kHeadDim + 2);
    float global_max = -INFINITY;
    for (int split = 0; split < splits; ++split) {
        const float m = base[split * (kHeadDim + 2) + kHeadDim];
        if (m > global_max) global_max = m;
    }
    float acc[Values] = {};
    float total = 0.0f;
    for (int split = 0; split < splits; ++split) {
        const float* part = base + split * (kHeadDim + 2);
        const float sum = part[kHeadDim + 1];
        if (sum <= 0.0f) continue;
        const float weight = exp2f(part[kHeadDim] - global_max);
        total += sum * weight;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            acc[i] += weight * part[lane + 32 * i];
        }
    }
    const float inv_total = 1.0f / total;
    float* out_row = out + static_cast<std::size_t>(head) * kHeadDim;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        out_row[lane + 32 * i] = acc[i] * inv_total;
    }
    chain_trigger();
}

template <int Values>
void launch_paged_split(const float* q, const float* k_pool,
                        const float* v_pool, const int* block_table,
                        int block_tokens, int kv_len, int heads, int kv_heads,
                        int splits, float* partials) {
    launch_chain(true, dim3(32), attention_paged_split_kernel<Values>,
                 dim3(static_cast<unsigned>(heads * splits)), q, k_pool, v_pool,
                 block_table, block_tokens, kv_len, heads, kv_heads, splits,
                 partials);
}

template <int Values>
void launch_paged_combine(const float* partials, int heads, int splits,
                          float* out) {
    launch_chain(true, dim3(32), attention_paged_combine_kernel<Values>,
                 dim3(static_cast<unsigned>(heads)), partials, heads, splits,
                 out);
}

using PagedSplitLauncher = void (*)(const float*, const float*, const float*,
                                    const int*, int, int, int, int, int,
                                    float*);

using PagedCombineLauncher = void (*)(const float*, int, int, float*);

struct PagedSplitLaunchers {
    PagedSplitLauncher split;
    PagedCombineLauncher combine;
};

constexpr PagedSplitLaunchers kPagedSplitLaunchers[] = {
    {launch_paged_split<1>, launch_paged_combine<1>},
    {launch_paged_split<2>, launch_paged_combine<2>},
    {launch_paged_split<3>, launch_paged_combine<3>},
    {launch_paged_split<4>, launch_paged_combine<4>},
    {launch_paged_split<5>, launch_paged_combine<5>},
    {launch_paged_split<6>, launch_paged_combine<6>},
    {launch_paged_split<7>, launch_paged_combine<7>},
    {launch_paged_split<8>, launch_paged_combine<8>},
};

// One warp per (sequence, query row, head), one warp per block. Single
// sequence prefill and grouped decode share this kernel through descriptors.
// Keys are walked a logical block at a time so the physical block id and base
// address are resolved once per block, then in absolute key order through an
// online softmax. Scalar loads are enough for this first indirect path; GQA
// head grouping and prefetch belong to the tuning pass.
template <int Values>
__global__ void attention_paged_kernel(PagedAttentionBatch batch,
                                       int batch_count,
                                       const float* __restrict__ k_pool,
                                       const float* __restrict__ v_pool,
                                       int block_tokens, int heads,
                                       int kv_heads) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    const int sequence = static_cast<int>(blockIdx.y);
    if (sequence >= batch_count) return;
    const PagedSequence& desc = batch.sequences[sequence];
    const int warp = static_cast<int>(blockIdx.x);
    const int row = warp / heads;
    const int head = warp - row * heads;
    if (row >= desc.q_len) return;
    const int kv_head = head / (heads / kv_heads);
    const int position = desc.kv_len - desc.q_len + row;
    paged_attention_head<Values>(
        desc.q + (static_cast<std::size_t>(row) * heads + head) * kHeadDim,
        k_pool, v_pool, desc.block_table, block_tokens, kv_head, position,
        kv_heads,
        desc.out + (static_cast<std::size_t>(row) * heads + head) * kHeadDim);
    chain_trigger();
}

using PagedLauncher = void (*)(PagedAttentionBatch, int, const float*,
                               const float*, int, int, int, int, int);

template <int Values>
void launch_paged_attention(PagedAttentionBatch batch, int batch_count,
                            const float* k_pool, const float* v_pool,
                            int block_tokens, int heads, int kv_heads,
                            int grid_x, int grid_y) {
    launch_chain(true, dim3(32), attention_paged_kernel<Values>,
                 dim3(grid_x, grid_y), batch, batch_count, k_pool, v_pool,
                 block_tokens, heads, kv_heads);
}

constexpr PagedLauncher kPagedLaunchers[] = {
    launch_paged_attention<1>, launch_paged_attention<2>,
    launch_paged_attention<3>, launch_paged_attention<4>,
    launch_paged_attention<5>, launch_paged_attention<6>,
    launch_paged_attention<7>, launch_paged_attention<8>,
};

struct PagedKvWrite {
    const int* block_table;
    int start_position;
    int rows;
    int source_row;
};

struct PagedKvWriteBatch {
    PagedKvWrite writes[kBatchKernelMax];
};

template <bool Vector>
__device__ __forceinline__ void copy_kv_pair(float* dst_k, float* dst_v,
                                             const float* src_k,
                                             const float* src_v, int kv_dim) {
    const int width = Vector ? kv_dim / 4 : kv_dim;
    for (int column = threadIdx.x; column < width; column += blockDim.x) {
        copy_column<Vector>(dst_k, src_k, column);
        copy_column<Vector>(dst_v, src_v, column);
    }
}

__device__ __forceinline__ std::size_t paged_kv_offset(
    const int* block_table, int block_tokens, int position, int kv_dim) {
    const int logical = position / block_tokens;
    const int slot = position - logical * block_tokens;
    const int physical = block_table[logical];
    return (static_cast<std::size_t>(physical) * block_tokens + slot) * kv_dim;
}

template <bool Vector>
__device__ __forceinline__ void copy_paged_kv_row(
    const float* k_row, const float* v_row, float* k_pool, float* v_pool,
    const int* block_table, int block_tokens, int position, int kv_dim) {
    const std::size_t destination =
        paged_kv_offset(block_table, block_tokens, position, kv_dim);
    copy_kv_pair<Vector>(k_pool + destination, v_pool + destination, k_row,
                         v_row, kv_dim);
}

// One block per (sequence, row): blockIdx.y selects the sequence descriptor,
// blockIdx.x the row inside it. Single-sequence chunks and grouped decode rows
// share this kernel.
template <bool Vector>
__global__ void kv_append_paged_kernel(const float* __restrict__ k,
                                       const float* __restrict__ v,
                                       float* __restrict__ k_pool,
                                       float* __restrict__ v_pool,
                                       PagedKvWriteBatch batch,
                                       int block_tokens, int kv_dim) {
    chain_wait();
    const int sequence = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x);
    const PagedKvWrite& write = batch.writes[sequence];
    if (row >= write.rows) return;
    const int source_row = write.source_row + row;
    copy_paged_kv_row<Vector>(
        k + static_cast<std::size_t>(source_row) * kv_dim,
        v + static_cast<std::size_t>(source_row) * kv_dim, k_pool, v_pool,
        write.block_table, block_tokens, write.start_position + row, kv_dim);
    chain_trigger();
}

template <bool Vector>
__device__ __forceinline__ void gather_paged_kv_row(
    const float* k_pool, const float* v_pool, const int* block_table,
    int block_tokens, int position, int kv_dim, float* k_row, float* v_row) {
    const std::size_t source =
        paged_kv_offset(block_table, block_tokens, position, kv_dim);
    copy_kv_pair<Vector>(k_row, v_row, k_pool + source, v_pool + source, kv_dim);
}

template <bool Vector>
__global__ void kv_copy_paged_kernel(const float* __restrict__ src_k_pool,
                                     const float* __restrict__ src_v_pool,
                                     const int* __restrict__ src_block_table,
                                     int src_block_tokens,
                                     float* __restrict__ dst_k_pool,
                                     float* __restrict__ dst_v_pool,
                                     const int* __restrict__ dst_block_table,
                                     int dst_block_tokens, int start_position,
                                     int kv_dim) {
    chain_wait();
    const int row = start_position + static_cast<int>(blockIdx.x);
    const std::size_t source =
        paged_kv_offset(src_block_table, src_block_tokens, row, kv_dim);
    const std::size_t destination =
        paged_kv_offset(dst_block_table, dst_block_tokens, row, kv_dim);
    copy_kv_pair<Vector>(dst_k_pool + destination, dst_v_pool + destination,
                         src_k_pool + source, src_v_pool + source, kv_dim);
    chain_trigger();
}

template <bool Vector>
__global__ void kv_gather_paged_kernel(const float* __restrict__ k_pool,
                                       const float* __restrict__ v_pool,
                                       const int* __restrict__ block_table,
                                       int block_tokens, int start_position,
                                       int kv_dim, float* __restrict__ k_out,
                                       float* __restrict__ v_out) {
    chain_wait();
    const int row = static_cast<int>(blockIdx.x);
    gather_paged_kv_row<Vector>(
        k_pool, v_pool, block_table, block_tokens, start_position + row, kv_dim,
        k_out + static_cast<std::size_t>(row) * kv_dim,
        v_out + static_cast<std::size_t>(row) * kv_dim);
    chain_trigger();
}

bool paged_copy_aligned(const float* a, const float* b, const float* c,
                        const float* d, int kv_dim) {
    return kv_dim % 4 == 0 && pointer_aligned_16(a) && pointer_aligned_16(b) &&
           pointer_aligned_16(c) && pointer_aligned_16(d);
}

Status launch_paged_append(const PagedKvWriteBatch& batch, int grid_rows,
                           int batch_count, const float* k, const float* v,
                           float* k_pool, float* v_pool, int block_tokens,
                           int kv_dim) {
    const bool aligned = paged_copy_aligned(k, v, k_pool, v_pool, kv_dim);
    const int width = aligned ? kv_dim / 4 : kv_dim;
    const int threads = warp_threads(width);
    const dim3 grid(static_cast<unsigned>(grid_rows),
                    static_cast<unsigned>(batch_count));
    if (aligned) {
        launch_chain(true, dim3(threads), kv_append_paged_kernel<true>, grid, k,
                     v, k_pool, v_pool, batch, block_tokens, kv_dim);
    } else {
        launch_chain(true, dim3(threads), kv_append_paged_kernel<false>, grid, k,
                     v, k_pool, v_pool, batch, block_tokens, kv_dim);
    }
    return finish_launch();
}
}  // namespace

Status attention_paged_split(const float* q, const float* k_pool,
                             const float* v_pool, const int* block_table,
                             int block_tokens, int kv_len, int heads,
                             int kv_heads, int head_dim, int splits,
                             float* partials, float* out) {
    if (q == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_table == nullptr || partials == nullptr || out == nullptr ||
        block_tokens <= 0 || kv_len <= 0 || splits <= 0 ||
        !valid_attention_gqa(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kPagedSplitLaunchers)) {
        return Status::Unsupported;
    }
    if (static_cast<long long>(heads) * splits > 0x7fffffffLL) {
        return Status::Error;
    }
    const PagedSplitLaunchers& launchers = kPagedSplitLaunchers[values - 1];
    launchers.split(q, k_pool, v_pool, block_table, block_tokens, kv_len, heads,
                    kv_heads, splits, partials);
    launchers.combine(partials, heads, splits, out);
    return finish_launch();
}

Status attention_paged(const float* q, const float* k_pool, const float* v_pool,
                       const int* block_table, int block_tokens, int q_len,
                       int kv_len, int heads, int kv_heads, int head_dim,
                       float* out) {
    if (q == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_table == nullptr || out == nullptr || block_tokens <= 0 ||
        q_len <= 0 || kv_len < q_len ||
        !valid_attention_gqa(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kPagedLaunchers)) return Status::Unsupported;
    const long long warps = static_cast<long long>(q_len) * heads;
    if (warps > 0x7fffffffLL) return Status::Error;
    PagedAttentionBatch batch{};
    batch.sequences[0] = {q, block_table, q_len, kv_len, out};
    kPagedLaunchers[values - 1](batch, 1, k_pool, v_pool, block_tokens, heads,
                                kv_heads, static_cast<int>(warps), 1);
    return finish_launch();
}

Status attention_paged_batch(const float* const* q, const float* k_pool,
                             const float* v_pool,
                             const int* const* block_tables, const int* kv_len,
                             int block_tokens, int batch, int heads,
                             int kv_heads, int head_dim, float* const* out) {
    if (q == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_tables == nullptr || kv_len == nullptr || out == nullptr ||
        block_tokens <= 0 || batch <= 0 || batch > kBatchKernelMax ||
        !valid_attention_gqa(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kPagedLaunchers)) return Status::Unsupported;
    PagedAttentionBatch descriptors{};
    for (int index = 0; index < batch; ++index) {
        if (q[index] == nullptr || block_tables[index] == nullptr ||
            out[index] == nullptr || kv_len[index] <= 0) {
            return Status::Error;
        }
        descriptors.sequences[index] = {q[index], block_tables[index], 1,
                                        kv_len[index], out[index]};
    }
    kPagedLaunchers[values - 1](descriptors, batch, k_pool, v_pool,
                                block_tokens, heads, kv_heads, heads, batch);
    return finish_launch();
}

Status attention_kv_append_paged(const float* k, const float* v, float* k_pool,
                                 float* v_pool, const int* block_table,
                                 int block_tokens, int start_position, int rows,
                                 int kv_dim) {
    if (k == nullptr || v == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_table == nullptr || block_tokens <= 0 || start_position < 0 ||
        rows <= 0 || kv_dim <= 0 ||
        static_cast<long long>(start_position) + rows > 0x7fffffffLL) {
        return Status::Error;
    }
    PagedKvWriteBatch batch{};
    batch.writes[0] = {block_table, start_position, rows, 0};
    return launch_paged_append(batch, rows, 1, k, v, k_pool, v_pool,
                               block_tokens, kv_dim);
}

Status attention_kv_append_paged_batch(const float* k, const float* v,
                                       float* k_pool, float* v_pool,
                                       const int* const* block_tables,
                                       int block_tokens, const int* positions,
                                       int batch, int kv_dim) {
    if (k == nullptr || v == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_tables == nullptr || positions == nullptr || block_tokens <= 0 ||
        batch <= 0 || batch > kBatchKernelMax || kv_dim <= 0) {
        return Status::Error;
    }
    PagedKvWriteBatch writes{};
    for (int index = 0; index < batch; ++index) {
        if (block_tables[index] == nullptr || positions[index] < 0) {
            return Status::Error;
        }
        writes.writes[index] = {block_tables[index], positions[index], 1,
                                index};
    }
    return launch_paged_append(writes, 1, batch, k, v, k_pool, v_pool,
                               block_tokens, kv_dim);
}

Status attention_paged_kv_copy(const float* src_k_pool, const float* src_v_pool,
                               const int* src_block_table, int src_block_tokens,
                               float* dst_k_pool, float* dst_v_pool,
                               const int* dst_block_table, int dst_block_tokens,
                               int start_position, int rows, int kv_dim) {
    if (src_k_pool == nullptr || src_v_pool == nullptr ||
        src_block_table == nullptr || dst_k_pool == nullptr ||
        dst_v_pool == nullptr || dst_block_table == nullptr ||
        src_block_tokens <= 0 || dst_block_tokens <= 0 || start_position < 0 ||
        rows <= 0 || kv_dim <= 0 ||
        static_cast<long long>(start_position) + rows > 0x7fffffffLL) {
        return Status::Error;
    }
    const bool aligned = paged_copy_aligned(src_k_pool, src_v_pool, dst_k_pool,
                                            dst_v_pool, kv_dim);
    const int width = aligned ? kv_dim / 4 : kv_dim;
    const int threads = warp_threads(width);
    const dim3 grid(static_cast<unsigned>(rows));
    if (aligned) {
        launch_chain(true, dim3(threads), kv_copy_paged_kernel<true>, grid,
                     src_k_pool, src_v_pool, src_block_table, src_block_tokens,
                     dst_k_pool, dst_v_pool, dst_block_table, dst_block_tokens,
                     start_position, kv_dim);
    } else {
        launch_chain(true, dim3(threads), kv_copy_paged_kernel<false>, grid,
                     src_k_pool, src_v_pool, src_block_table, src_block_tokens,
                     dst_k_pool, dst_v_pool, dst_block_table, dst_block_tokens,
                     start_position, kv_dim);
    }
    return finish_launch();
}

Status attention_kv_gather_paged(const float* k_pool, const float* v_pool,
                                 const int* block_table, int block_tokens,
                                 int start_position, int rows, int kv_dim,
                                 float* k_out, float* v_out) {
    if (k_pool == nullptr || v_pool == nullptr || block_table == nullptr ||
        k_out == nullptr || v_out == nullptr || block_tokens <= 0 ||
        start_position < 0 || rows <= 0 || kv_dim <= 0 ||
        static_cast<long long>(start_position) + rows > 0x7fffffffLL) {
        return Status::Error;
    }
    const bool aligned =
        paged_copy_aligned(k_pool, v_pool, k_out, v_out, kv_dim);
    const int width = aligned ? kv_dim / 4 : kv_dim;
    const int threads = warp_threads(width);
    if (aligned) {
        launch_chain(true, dim3(threads), kv_gather_paged_kernel<true>,
                     dim3(static_cast<unsigned>(rows)), k_pool, v_pool,
                     block_table, block_tokens, start_position, kv_dim,
                     k_out, v_out);
    } else {
        launch_chain(true, dim3(threads), kv_gather_paged_kernel<false>,
                     dim3(static_cast<unsigned>(rows)), k_pool, v_pool,
                     block_table, block_tokens, start_position, kv_dim,
                     k_out, v_out);
    }
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
