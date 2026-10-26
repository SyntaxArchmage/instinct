#include "rope.h"

#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
__global__ void rope_kernel(float* __restrict__ v, int heads, int head_dim,
                            int half_rot, const float* __restrict__ cos_table,
                            const float* __restrict__ sin_table,
                            int pairs_per_token) {
    const int pair = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (pair >= pairs_per_token) return;
    const int token = static_cast<int>(blockIdx.x);
    const int head = pair / half_rot;
    const int i = pair % half_rot;
    const std::size_t offset =
        (static_cast<std::size_t>(token) * heads + head) * head_dim;
    const float a = v[offset + i];
    const float b = v[offset + i + half_rot];
    const float c = cos_table[static_cast<std::size_t>(token) * half_rot + i];
    const float s = sin_table[static_cast<std::size_t>(token) * half_rot + i];
    v[offset + i] = a * c - b * s;
    v[offset + i + half_rot] = a * s + b * c;
}
}  // namespace

Status rope(float* v, int tokens, int heads, int head_dim, int rot,
            const float* cos_table, const float* sin_table) {
    if (v == nullptr || tokens <= 0 || heads <= 0 || head_dim <= 0 || rot < 0 ||
        rot > head_dim || rot % 2 != 0) {
        return Status::Error;
    }
    if (rot == 0) return Status::Ok;
    if (cos_table == nullptr || sin_table == nullptr) return Status::Error;

    const int half_rot = rot / 2;
    const long long pairs_per_token = static_cast<long long>(heads) * half_rot;
    const long long pair_blocks =
        (pairs_per_token + kMaxBlockThreads - 1) / kMaxBlockThreads;
    if (pairs_per_token > 0x7fffffffLL || pair_blocks > 65535) return Status::Error;

    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(pair_blocks));
    rope_kernel<<<grid, kMaxBlockThreads>>>(v, heads, head_dim, half_rot, cos_table,
                                            sin_table,
                                            static_cast<int>(pairs_per_token));
    return to_status(cudaGetLastError() == cudaSuccess &&
                     cudaStreamSynchronize(nullptr) == cudaSuccess);
}
}  // namespace instinct::kernel::cuda
