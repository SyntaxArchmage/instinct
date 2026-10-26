#include "attention.h"

#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
// One warp per (query row, head). Each lane owns Values value positions;
// online softmax keeps the running max, normalizer, and output in registers.
template <int Values>
__global__ void attention_kernel(const float* __restrict__ q,
                                 const float* __restrict__ k,
                                 const float* __restrict__ v, int q_len, int kv_len,
                                 int heads, int kv_heads, int head_dim,
                                 float* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long warp_id = static_cast<long long>(blockIdx.x) * kMaxWarps + warp;
    if (warp_id >= static_cast<long long>(q_len) * heads) return;

    const int t = static_cast<int>(warp_id / heads);
    const int h = static_cast<int>(warp_id % heads);
    const int group = heads / kv_heads;
    const int kv_head = h / group;
    const int keys = kv_len - q_len + t + 1;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    const std::size_t q_offset =
        (static_cast<std::size_t>(t) * heads + h) * head_dim;
    float q_values[Values];
    float acc[Values] = {0.0f};
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        q_values[i] = q[q_offset + lane + 32 * i] * scale;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    for (int j = 0; j < keys; ++j) {
        const std::size_t kv_offset =
            (static_cast<std::size_t>(j) * kv_heads + kv_head) * head_dim;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            dot += q_values[i] * k[kv_offset + lane + 32 * i];
        }
        const float score = warp_sum(dot);
        if (score > running_max) {
            const float old_weight = expf(running_max - score);
            running_sum *= old_weight;
#pragma unroll
            for (int i = 0; i < Values; ++i) acc[i] *= old_weight;
            running_max = score;
            running_sum += 1.0f;
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                acc[i] += v[kv_offset + lane + 32 * i];
            }
        } else {
            const float weight = expf(score - running_max);
            running_sum += weight;
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                acc[i] += weight * v[kv_offset + lane + 32 * i];
            }
        }
    }

    const float inv_sum = 1.0f / running_sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        out[q_offset + lane + 32 * i] = acc[i] * inv_sum;
    }
}

using AttentionLauncher = void (*)(const float*, const float*, const float*, int, int,
                                   int, int, int, float*, int);

template <int Values>
void launch_attention(const float* q, const float* k, const float* v, int q_len,
                      int kv_len, int heads, int kv_heads, int head_dim, float* out,
                      int blocks) {
    attention_kernel<Values><<<blocks, kMaxBlockThreads>>>(
        q, k, v, q_len, kv_len, heads, kv_heads, head_dim, out);
}

constexpr AttentionLauncher kLaunchers[] = {
    launch_attention<1>, launch_attention<2>, launch_attention<3>,
    launch_attention<4>, launch_attention<5>, launch_attention<6>,
    launch_attention<7>, launch_attention<8>,
};
}  // namespace

Status attention(const float* q, const float* k, const float* v, int q_len, int kv_len,
                 int heads, int kv_heads, int head_dim, float* out) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || q_len <= 0 ||
        kv_len < q_len || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 ||
        head_dim <= 0) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (values > static_cast<int>(sizeof(kLaunchers) / sizeof(kLaunchers[0]))) {
        return Status::Unsupported;
    }
    const long long warps = static_cast<long long>(q_len) * heads;
    if (warps > 0x7fffffffLL) return Status::Error;
    const int blocks = static_cast<int>((warps + kMaxWarps - 1) / kMaxWarps);
    kLaunchers[values - 1](q, k, v, q_len, kv_len, heads, kv_heads, head_dim, out,
                           blocks);
    return to_status(cudaGetLastError() == cudaSuccess &&
                     cudaStreamSynchronize(nullptr) == cudaSuccess);
}
}  // namespace instinct::kernel::cuda
