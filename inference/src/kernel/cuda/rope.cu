#include "rope.h"

#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
// Absolute-position RoPE: table row is a position, not the call-local token.
template <bool Indexed>
__global__ void rope_positioned_kernel(float* __restrict__ v, int heads,
                                       int head_dim, int half_rot,
                                       const float* __restrict__ cos_table,
                                       const float* __restrict__ sin_table,
                                       int pairs_per_token, int first_position,
                                       RopeBatchPositions positions) {
    chain_wait();
    const int pair = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (pair >= pairs_per_token) return;
    const int token = static_cast<int>(blockIdx.x);
    const int row = Indexed ? positions.value[token] : first_position + token;
    const int head = pair / half_rot;
    const int i = pair % half_rot;
    const std::size_t offset =
        (static_cast<std::size_t>(token) * heads + head) * head_dim;
    const float a = v[offset + i];
    const float b = v[offset + i + half_rot];
    const float c = cos_table[static_cast<std::size_t>(row) * half_rot + i];
    const float s = sin_table[static_cast<std::size_t>(row) * half_rot + i];
    v[offset + i] = a * c - b * s;
    v[offset + i + half_rot] = a * s + b * c;
    chain_trigger();
}
}  // namespace

namespace {
template <bool Indexed>
Status launch_positioned(float* v, int tokens, int heads, int head_dim, int rot,
                         const float* cos_table, const float* sin_table,
                         int first_position, RopeBatchPositions positions) {
    if (v == nullptr || tokens <= 0 || heads <= 0 || head_dim <= 0 || rot < 0 ||
        rot > head_dim || rot % 2 != 0) {
        return Status::Error;
    }
    if (rot == 0) return Status::Ok;
    if (cos_table == nullptr || sin_table == nullptr) return Status::Error;
    const int half_rot = rot / 2;
    const long long pairs_per_token = static_cast<long long>(heads) * half_rot;
    if (pairs_per_token > 0x7fffffffLL) return Status::Error;
    const int pair_blocks = block_count(static_cast<int>(pairs_per_token));
    if (pair_blocks > 65535) return Status::Error;
    const dim3 grid(static_cast<unsigned>(tokens),
                    static_cast<unsigned>(pair_blocks));
    launch_chain(tokens == 1, dim3(kMaxBlockThreads), rope_positioned_kernel<Indexed>,
                 grid, v, heads, head_dim, half_rot, cos_table, sin_table,
                 static_cast<int>(pairs_per_token), first_position, positions);
    return finish_launch();
}
}  // namespace

Status rope_positioned(float* v, int tokens, int heads, int head_dim, int rot,
                       const float* cos_table, const float* sin_table,
                       int first_position) {
    return launch_positioned<false>(v, tokens, heads, head_dim, rot, cos_table,
                                    sin_table, first_position, {});
}

Status rope_positioned_rows(float* v, int tokens, int heads, int head_dim,
                            int rot, const float* cos_table,
                            const float* sin_table, RopeBatchPositions positions) {
    return launch_positioned<true>(v, tokens, heads, head_dim, rot, cos_table,
                                   sin_table, 0, positions);
}

Status rope(float* v, int tokens, int heads, int head_dim, int rot,
            const float* cos_table, const float* sin_table) {
    return rope_positioned(v, tokens, heads, head_dim, rot, cos_table,
                           sin_table, 0);
}
}  // namespace instinct::kernel::cuda
