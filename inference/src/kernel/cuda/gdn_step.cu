#include "gdn_step.h"

#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
__device__ __forceinline__ void gdn_step_column(float* head_state,
                                                const float* q_head,
                                                const float* k_head,
                                                const float* v_head, float decay,
                                                float update, float scale, int key_dim,
                                                int value_dim, int column,
                                                float* out_head) {
    float scratch = 0.0f;
    for (int i = 0; i < key_dim; ++i) {
        scratch += head_state[static_cast<std::size_t>(i) * value_dim + column] *
                   k_head[i];
    }
    scratch = (v_head[column] - decay * scratch) * update;
    float sum = 0.0f;
    for (int i = 0; i < key_dim; ++i) {
        const std::size_t index = static_cast<std::size_t>(i) * value_dim + column;
        const float cell = head_state[index] * decay + k_head[i] * scratch;
        head_state[index] = cell;
        sum += cell * q_head[i];
    }
    out_head[column] = sum * scale;
}

// One block per value head; each thread owns whole value columns. Tokens are
// processed in order so the recurrent state advances by one step each.
__global__ void gdn_scan_kernel(float* __restrict__ state,
                                const float* __restrict__ q,
                                const float* __restrict__ k,
                                const float* __restrict__ v,
                                const float* __restrict__ gate,
                                const float* __restrict__ beta, int tokens,
                                int heads, int key_heads, int key_dim, int value_dim,
                                int qk_stride, int v_stride, int out_stride,
                                float* __restrict__ out) {
    const int head = static_cast<int>(blockIdx.x);
    const int key_head = head % key_heads;
    float* head_state =
        state + static_cast<std::size_t>(head) * key_dim * value_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(key_dim));
    __shared__ float step_decay;
    __shared__ float step_update;
    for (int t = 0; t < tokens; ++t) {
        if (threadIdx.x == 0) {
            step_decay = expf(gate[static_cast<std::size_t>(t) * heads + head]);
            step_update = beta[static_cast<std::size_t>(t) * heads + head];
        }
        __syncthreads();
        const float decay = step_decay;
        const float update = step_update;
        const std::size_t qk_offset =
            static_cast<std::size_t>(t) * qk_stride + key_head * key_dim;
        const std::size_t v_offset =
            static_cast<std::size_t>(t) * v_stride + head * value_dim;
        const std::size_t out_offset =
            static_cast<std::size_t>(t) * out_stride + head * value_dim;
        for (int column = threadIdx.x; column < value_dim; column += blockDim.x) {
            gdn_step_column(head_state, q + qk_offset, k + qk_offset,
                            v + v_offset, decay, update, scale, key_dim, value_dim,
                            column, out + out_offset);
        }
        __syncthreads();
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
    gdn_scan_kernel<<<heads, warp_threads(value_dim)>>>(
        state, q, k, v, gate, beta, tokens, heads, key_heads, key_dim, value_dim,
        qk_stride, v_stride, out_stride, out);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
