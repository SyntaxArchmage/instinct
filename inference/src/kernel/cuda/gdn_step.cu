#include "gdn_step.h"

#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
// One block per value head. Each thread owns whole value columns, so the state
// column loads are coalesced across the block.
__global__ void gdn_step_kernel(float* __restrict__ state,
                                const float* __restrict__ q,
                                const float* __restrict__ k,
                                const float* __restrict__ v,
                                const float* __restrict__ gate,
                                const float* __restrict__ beta, int key_heads,
                                int key_dim, int value_dim, float* __restrict__ out) {
    const int head = static_cast<int>(blockIdx.x);
    const int key_head = head % key_heads;
    float* head_state =
        state + static_cast<std::size_t>(head) * key_dim * value_dim;
    const float* q_head = q + static_cast<std::size_t>(key_head) * key_dim;
    const float* k_head = k + static_cast<std::size_t>(key_head) * key_dim;
    const float* v_head = v + static_cast<std::size_t>(head) * value_dim;
    float* out_head = out + static_cast<std::size_t>(head) * value_dim;
    const float decay = expf(gate[head]);
    const float update = beta[head];
    const float scale = 1.0f / sqrtf(static_cast<float>(key_dim));

    for (int j = threadIdx.x; j < value_dim; j += blockDim.x) {
        float scratch = 0.0f;
        for (int i = 0; i < key_dim; ++i) {
            scratch += head_state[static_cast<std::size_t>(i) * value_dim + j] *
                       k_head[i];
        }
        scratch = (v_head[j] - decay * scratch) * update;
        float sum = 0.0f;
        for (int i = 0; i < key_dim; ++i) {
            const std::size_t index = static_cast<std::size_t>(i) * value_dim + j;
            const float cell = head_state[index] * decay + k_head[i] * scratch;
            head_state[index] = cell;
            sum += cell * q_head[i];
        }
        out_head[j] = sum * scale;
    }
}
}  // namespace

Status gdn_step(float* state, const float* q, const float* k, const float* v,
                const float* gate, const float* beta, int heads, int key_heads,
                int key_dim, int value_dim, float* out) {
    if (state == nullptr || q == nullptr || k == nullptr || v == nullptr ||
        gate == nullptr || beta == nullptr || out == nullptr || heads <= 0 ||
        key_heads <= 0 || heads % key_heads != 0 || key_dim <= 0 || value_dim <= 0) {
        return Status::Error;
    }
    gdn_step_kernel<<<heads, warp_threads(value_dim)>>>(
        state, q, k, v, gate, beta, key_heads, key_dim, value_dim, out);
    return to_status(cudaGetLastError() == cudaSuccess &&
                     cudaStreamSynchronize(nullptr) == cudaSuccess);
}
}  // namespace instinct::kernel::cuda
