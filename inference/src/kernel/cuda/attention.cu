#include "attention.h"

#include "batch_limits.h"
#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
constexpr float kLog2E = 1.4426950408889634f;

// Online softmax over keys [begin, end) for one (query row, head). Each lane
// owns Values value positions; q_values are pre-scaled by 1/sqrt(d)*log2(e),
// so scores and the running max live in log2 units and exp2f is a single MUFU.
template <int Values>
__device__ __forceinline__ void attend_range(const float* q_values, const float* k,
                                             const float* v, int kv_head,
                                             int kv_heads, int begin, int end,
                                             float (&acc)[Values],
                                             float& running_max,
                                             float& running_sum) {
    const int lane = threadIdx.x & 31;
    for (int j = begin; j < end; ++j) {
        const std::size_t kv_offset =
            (static_cast<std::size_t>(j) * kv_heads + kv_head) * (Values * 32);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            dot += q_values[i] * k[kv_offset + lane + 32 * i];
        }
        const float score = warp_sum(dot);
        if (score > running_max) {
            const float old_weight = exp2f(running_max - score);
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
            const float weight = exp2f(score - running_max);
            running_sum += weight;
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                acc[i] += weight * v[kv_offset + lane + 32 * i];
            }
        }
    }
}

// One (query row, head) decode step; shared by the single- and multi-sequence
// decode kernels.
template <int Values>
__device__ __forceinline__ void attend_head(const float* q, const float* k,
                                            const float* v, int head, int kv_head,
                                            int kv_heads, int keys, float* out) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const std::size_t offset = static_cast<std::size_t>(head) * kHeadDim;
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));

    float q_values[Values];
    float acc[Values] = {0.0f};
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        q_values[i] = q[offset + lane + 32 * i] * scale;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    attend_range<Values>(q_values, k, v, kv_head, kv_heads, 0, keys, acc,
                         running_max, running_sum);

    const float inv_sum = 1.0f / running_sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        out[offset + lane + 32 * i] = acc[i] * inv_sum;
    }
}

// One warp per (query row, head); Values = head_dim / 32 per lane.
template <int Values>
__global__ void attention_kernel(const float* __restrict__ q,
                                 const float* __restrict__ k,
                                 const float* __restrict__ v, int q_len, int kv_len,
                                 int heads, int kv_heads, float* __restrict__ out) {
    constexpr int kHeadDim = Values * 32;
    const int warp = threadIdx.x >> 5;
    const long long warp_id = static_cast<long long>(blockIdx.x) * kMaxWarps + warp;
    if (warp_id >= static_cast<long long>(q_len) * heads) return;

    const int t = static_cast<int>(warp_id / heads);
    const int h = static_cast<int>(warp_id % heads);
    const int group = heads / kv_heads;
    const int kv_head = h / group;
    const int keys = kv_len - q_len + t + 1;
    const std::size_t row_offset =
        static_cast<std::size_t>(t) * heads * kHeadDim;
    attend_head<Values>(q + row_offset, k, v, h, kv_head, kv_heads, keys,
                        out + row_offset);
}

// Group decode: one warp per (sequence, head); Values = head_dim / 32 per lane.
struct AttentionPointers {
    const float* q[kBatchKernelMax];
    const float* k[kBatchKernelMax];
    const float* v[kBatchKernelMax];
    float* out[kBatchKernelMax];
    int kv_len[kBatchKernelMax];
};

template <int Values>
__global__ void attention_batch_kernel(AttentionPointers pointers, int heads,
                                       int kv_heads) {
    constexpr int kHeadDim = Values * 32;
    const int sequence = static_cast<int>(blockIdx.z);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h = static_cast<int>(blockIdx.x) * kMaxWarps + warp;
    if (h >= heads) return;

    const int group = heads / kv_heads;
    const int kv_head = h / group;
    const int keys = pointers.kv_len[sequence];
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));
    const float* q = pointers.q[sequence];
    const float* k = pointers.k[sequence];
    const float* v = pointers.v[sequence];
    float* out = pointers.out[sequence];

    const std::size_t offset = static_cast<std::size_t>(h) * kHeadDim;
    float q_values[Values];
    float acc[Values] = {0.0f};
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        q_values[i] = q[offset + lane + 32 * i] * scale;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    attend_range<Values>(q_values, k, v, kv_head, kv_heads, 0, keys, acc,
                         running_max, running_sum);

    const float inv_sum = 1.0f / running_sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        out[offset + lane + 32 * i] = acc[i] * inv_sum;
    }
}

// Decode split-KV: one warp per (head, split) writes its partial into the
// values block, with (max, sum) in the trailing stats block.
template <int Values>
__global__ void attention_split_kernel(const float* __restrict__ q,
                                       const float* __restrict__ k,
                                       const float* __restrict__ v, int kv_len,
                                       int heads, int kv_heads, int splits,
                                       float* __restrict__ partials) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long warp_id = static_cast<long long>(blockIdx.x) * kMaxWarps + warp;
    if (warp_id >= static_cast<long long>(heads) * splits) return;
    const int h = static_cast<int>(warp_id / splits);
    const int split = static_cast<int>(warp_id % splits);
    const int group = heads / kv_heads;
    const int kv_head = h / group;
    const int chunk = (kv_len + splits - 1) / splits;
    const int begin = split * chunk;
    const int end = min(begin + chunk, kv_len);
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));

    float q_values[Values];
    float acc[Values] = {0.0f};
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        q_values[i] = q[h * kHeadDim + lane + 32 * i] * scale;
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    attend_range<Values>(q_values, k, v, kv_head, kv_heads, begin, end, acc,
                         running_max, running_sum);

    const std::size_t index = static_cast<std::size_t>(h) * splits + split;
    float* partial_values = partials + index * kHeadDim;
    float* partial_stats = partials +
                           static_cast<std::size_t>(heads) * splits * kHeadDim +
                           index * 2;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        partial_values[lane + 32 * i] = acc[i];
    }
    if (lane == 0) {
        partial_stats[0] = running_max;
        partial_stats[1] = running_sum;
    }
}

// One warp per head merges the split partials with a global max rescale.
template <int Values>
__global__ void attention_combine_kernel(const float* __restrict__ partials,
                                         int heads, int splits,
                                         float* __restrict__ out) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int h = static_cast<int>(blockIdx.x) * kMaxWarps + warp;
    if (h >= heads) return;
    const float* stats = partials +
                         static_cast<std::size_t>(heads) * splits * kHeadDim;

    float overall_max = -INFINITY;
    for (int split = 0; split < splits; ++split) {
        overall_max =
            max(overall_max, stats[(static_cast<std::size_t>(h) * splits + split) * 2]);
    }
    float sum = 0.0f;
    float acc[Values] = {0.0f};
    for (int split = 0; split < splits; ++split) {
        const std::size_t index = static_cast<std::size_t>(h) * splits + split;
        const float weight = exp2f(stats[index * 2] - overall_max);
        sum += stats[index * 2 + 1] * weight;
        const float* partial_values = partials + index * kHeadDim;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            acc[i] += partial_values[lane + 32 * i] * weight;
        }
    }
    const float inv_sum = 1.0f / sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        out[h * kHeadDim + lane + 32 * i] = acc[i] * inv_sum;
    }
}

bool valid_shape(int heads, int kv_heads, int head_dim) {
    return heads > 0 && kv_heads > 0 && heads % kv_heads == 0 && head_dim > 0;
}

using AttentionLauncher = void (*)(const float*, const float*, const float*, int, int,
                                   int, int, float*, int);

template <int Values>
void launch_attention(const float* q, const float* k, const float* v, int q_len,
                      int kv_len, int heads, int kv_heads, float* out, int blocks) {
    attention_kernel<Values><<<blocks, kMaxBlockThreads>>>(q, k, v, q_len, kv_len,
                                                           heads, kv_heads, out);
}

using SplitLauncher = void (*)(const float*, const float*, const float*, int, int,
                               int, int, float*, float*, int, int);
template <int Values>
void launch_attention_split(const float* q, const float* k, const float* v, int kv_len,
                            int heads, int kv_heads, int splits, float* partials,
                            float* out, int split_blocks, int combine_blocks) {
    attention_split_kernel<Values><<<split_blocks, kMaxBlockThreads>>>(
        q, k, v, kv_len, heads, kv_heads, splits, partials);
    attention_combine_kernel<Values><<<combine_blocks, kMaxBlockThreads>>>(
        partials, heads, splits, out);
}

using AttentionBatchLauncher = void (*)(AttentionPointers, int, int, int, int);
template <int Values>
void launch_attention_batch(AttentionPointers pointers, int heads, int kv_heads,
                            int blocks, int batch) {
    attention_batch_kernel<Values>
        <<<dim3(blocks, 1, batch), kMaxBlockThreads>>>(pointers, heads, kv_heads);
}

constexpr AttentionLauncher kLaunchers[] = {
    launch_attention<1>, launch_attention<2>, launch_attention<3>,
    launch_attention<4>, launch_attention<5>, launch_attention<6>,
    launch_attention<7>, launch_attention<8>,
};
constexpr SplitLauncher kSplitLaunchers[] = {
    launch_attention_split<1>, launch_attention_split<2>, launch_attention_split<3>,
    launch_attention_split<4>, launch_attention_split<5>, launch_attention_split<6>,
    launch_attention_split<7>, launch_attention_split<8>,
};
constexpr AttentionBatchLauncher kBatchLaunchers[] = {
    launch_attention_batch<1>, launch_attention_batch<2>,
    launch_attention_batch<3>, launch_attention_batch<4>,
    launch_attention_batch<5>, launch_attention_batch<6>,
    launch_attention_batch<7>, launch_attention_batch<8>,
};
}  // namespace

Status attention(const float* q, const float* k, const float* v, int q_len, int kv_len,
                 int heads, int kv_heads, int head_dim, float* out) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || q_len <= 0 ||
        kv_len < q_len || !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (values > static_cast<int>(sizeof(kLaunchers) / sizeof(kLaunchers[0]))) {
        return Status::Unsupported;
    }
    const long long warps = static_cast<long long>(q_len) * heads;
    if (warps > 0x7fffffffLL) return Status::Error;
    kLaunchers[values - 1](q, k, v, q_len, kv_len, heads, kv_heads, out,
                           warp_block_count(static_cast<int>(warps)));
    return finish_launch();
}

Status attention_split(const float* q, const float* k, const float* v, int kv_len,
                       int heads, int kv_heads, int head_dim, int splits,
                       float* partials, float* out) {
    if (q == nullptr || k == nullptr || v == nullptr || partials == nullptr ||
        out == nullptr || kv_len <= 0 || splits <= 0 ||
        !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (values > static_cast<int>(sizeof(kSplitLaunchers) / sizeof(kSplitLaunchers[0]))) {
        return Status::Unsupported;
    }
    const long long warps = static_cast<long long>(heads) * splits;
    if (warps > 0x7fffffffLL) return Status::Error;
    kSplitLaunchers[values - 1](q, k, v, kv_len, heads, kv_heads, splits, partials,
                                out, warp_block_count(static_cast<int>(warps)),
                                warp_block_count(heads));
    return finish_launch();
}

Status attention_batch(const float* const* q, const float* const* k,
                       const float* const* v, const int* kv_len, float* const* out,
                       int batch, int heads, int kv_heads, int head_dim) {
    if (q == nullptr || k == nullptr || v == nullptr || kv_len == nullptr ||
        out == nullptr || batch <= 0 || batch > kBatchKernelMax ||
        !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (values > static_cast<int>(sizeof(kBatchLaunchers) / sizeof(kBatchLaunchers[0]))) {
        return Status::Unsupported;
    }
    AttentionPointers pointers{};
    for (int index = 0; index < batch; ++index) {
        if (q[index] == nullptr || k[index] == nullptr || v[index] == nullptr ||
            out[index] == nullptr || kv_len[index] <= 0) {
            return Status::Error;
        }
        pointers.q[index] = q[index];
        pointers.k[index] = k[index];
        pointers.v[index] = v[index];
        pointers.out[index] = out[index];
        pointers.kv_len[index] = kv_len[index];
    }
    kBatchLaunchers[values - 1](pointers, heads, kv_heads,
                                warp_block_count(heads), batch);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
