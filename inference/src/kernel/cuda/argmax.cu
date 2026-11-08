#include "argmax.h"

#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
namespace {
// One block per row: each thread scans a strided slice with four independent
// (value, index) accumulators, then the block reduces with the sampler's
// first-maximum tie-break. A row with any non-finite logit writes -1 instead
// (the host sampler rejects those; the caller fails that row only).
__global__ void argmax_rows_kernel(const float* __restrict__ logits, int vocab,
                                   std::int32_t* __restrict__ ids) {
    const int row = static_cast<int>(blockIdx.x);
    const float* row_logits = logits + static_cast<std::size_t>(row) * vocab;
    const int stride = static_cast<int>(blockDim.x);
    const int base = static_cast<int>(threadIdx.x);
    float values[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int indices[4] = {0, 0, 0, 0};
    bool bad = false;
    for (int i = base; i < vocab; i += 4 * stride) {
#pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const int at = i + lane * stride;
            if (at >= vocab) break;
            const float value = row_logits[at];
            if (!isfinite(value)) bad = true;
            if (value > values[lane]) {
                values[lane] = value;
                indices[lane] = at;
            }
        }
    }
    float best = values[0];
    int best_index = indices[0];
#pragma unroll
    for (int lane = 1; lane < 4; ++lane) {
        if (values[lane] > best ||
            (values[lane] == best && indices[lane] < best_index)) {
            best = values[lane];
            best_index = indices[lane];
        }
    }
    __shared__ float shared_values[kMaxBlockThreads];
    __shared__ int shared_indices[kMaxBlockThreads];
    __shared__ int shared_bad[kMaxBlockThreads];
    const int tid = static_cast<int>(threadIdx.x);
    shared_values[tid] = best;
    shared_indices[tid] = best_index;
    shared_bad[tid] = bad ? 1 : 0;
    __syncthreads();
    for (int step = kMaxBlockThreads / 2; step > 0; step >>= 1) {
        if (tid < step) {
            const float other = shared_values[tid + step];
            const int other_index = shared_indices[tid + step];
            if (other > shared_values[tid] ||
                (other == shared_values[tid] &&
                 other_index < shared_indices[tid])) {
                shared_values[tid] = other;
                shared_indices[tid] = other_index;
            }
            shared_bad[tid] |= shared_bad[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        ids[row] = shared_bad[0] != 0 ? -1 : shared_indices[0];
    }
}
}  // namespace

Status argmax_rows(const float* logits, int rows, int vocab, std::int32_t* ids) {
    if (logits == nullptr || ids == nullptr || rows <= 0 || vocab <= 0) {
        return Status::Error;
    }
    argmax_rows_kernel<<<rows, kMaxBlockThreads>>>(logits, vocab, ids);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
