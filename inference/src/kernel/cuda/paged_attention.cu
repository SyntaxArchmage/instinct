#include "paged_attention.h"

#include "attention_math.cuh"
#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
constexpr int kPagedWarpsPerBlock = 4;

// One warp per (query row, head). Keys are walked a logical block at a time so
// the physical block id and base address are resolved once per block, then in
// absolute key order through an online softmax. Scalar loads are enough for
// this first indirect path; GQA head grouping and prefetch belong to the
// tuning pass.
template <int Values>
__global__ void attention_paged_kernel(const float* __restrict__ q,
                                       const float* __restrict__ k_pool,
                                       const float* __restrict__ v_pool,
                                       const int* __restrict__ block_table,
                                       int block_tokens, int q_len, int kv_len,
                                       int heads, int kv_heads,
                                       float* __restrict__ out) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const long long warp = static_cast<long long>(blockIdx.x) * kPagedWarpsPerBlock +
                           (threadIdx.x >> 5);
    if (warp >= static_cast<long long>(q_len) * heads) return;
    const int row = static_cast<int>(warp) / heads;
    const int head = static_cast<int>(warp) - row * heads;
    const int kv_head = head / (heads / kv_heads);
    const int position = kv_len - q_len + row;
    const std::size_t kv_stride =
        static_cast<std::size_t>(kv_heads) * kHeadDim;
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));

    const float* q_row =
        q + (static_cast<std::size_t>(row) * heads + head) * kHeadDim;
    float q_values[Values];
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        q_values[i] = q_row[lane + 32 * i] * scale;
    }

    float acc[Values] = {};
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    for (int logical_block = 0; logical_block * block_tokens <= position;
         ++logical_block) {
        const int physical = block_table[logical_block];
        const int block_start = logical_block * block_tokens;
        const int last_slot = min(block_tokens - 1, position - block_start);
        const std::size_t head_offset =
            (static_cast<std::size_t>(physical) * block_tokens) * kv_stride +
            static_cast<std::size_t>(kv_head) * kHeadDim + lane;
        const float* k_row = k_pool + head_offset;
        const float* v_row = v_pool + head_offset;
        for (int slot = 0; slot <= last_slot; ++slot) {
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

    float* out_row =
        out + (static_cast<std::size_t>(row) * heads + head) * kHeadDim;
    const float inv_sum = 1.0f / running_sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        out_row[lane + 32 * i] = acc[i] * inv_sum;
    }
}

using PagedLauncher = void (*)(const float*, const float*, const float*,
                               const int*, int, int, int, int, int, float*,
                               int);

template <int Values>
void launch_paged_attention(const float* q, const float* k_pool,
                            const float* v_pool, const int* block_table,
                            int block_tokens, int q_len, int kv_len, int heads,
                            int kv_heads, float* out, int blocks) {
    launch_chain(false, dim3(32 * kPagedWarpsPerBlock),
                 attention_paged_kernel<Values>, dim3(blocks), q, k_pool, v_pool,
                 block_table, block_tokens, q_len, kv_len, heads, kv_heads, out);
}

constexpr PagedLauncher kPagedLaunchers[] = {
    launch_paged_attention<1>, launch_paged_attention<2>,
    launch_paged_attention<3>, launch_paged_attention<4>,
    launch_paged_attention<5>, launch_paged_attention<6>,
    launch_paged_attention<7>, launch_paged_attention<8>,
};
}  // namespace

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
    if (head_dim % 32 != 0 || head_dim > kMaxAttentionHeadDim) {
        return Status::Unsupported;
    }
    const int values = head_dim / 32;
    const long long warps = static_cast<long long>(q_len) * heads;
    const long long blocks =
        (warps + kPagedWarpsPerBlock - 1) / kPagedWarpsPerBlock;
    if (warps > 0x7fffffffLL || blocks > 0x7fffffffLL) return Status::Error;
    kPagedLaunchers[values - 1](q, k_pool, v_pool, block_table, block_tokens,
                                q_len, kv_len, heads, kv_heads, out,
                                static_cast<int>(blocks));
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
