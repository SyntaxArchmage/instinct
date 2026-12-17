#include "argmax.h"

#include "launch.cuh"
#include "reduction.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
namespace {
// A row is split so one decode step's rows cover the SMs instead of one block
// per row scanning 1 MB alone: about four elements per thread, capped so the
// grid stays small for short rows (a 1k vocab runs one split).
constexpr int kArgmaxSplitsMax = 64;
// Packed reduction key: ordered-float value in the high 32 bits, ~index in the
// low 32. Larger wins, so the first maximum wins ties; all-ones marks a split
// that saw a non-finite logit and zero is neutral (no elements).
constexpr unsigned long long kArgmaxBad = ~0ull;

__device__ __forceinline__ unsigned long long argmax_key(float value, int index) {
    // Ordered-float maps -0.0 below +0.0; the sampler compares with `>`, so
    // normalize the signed zero before ranking or ties would diverge.
    if (value == 0.0f) value = 0.0f;
    unsigned bits = __float_as_uint(value);
    bits = (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
    return (static_cast<unsigned long long>(bits) << 32) |
           static_cast<unsigned>(~static_cast<unsigned>(index));
}

// One block per (row, split): a thread-strided scan with four independent
// accumulators, then a block reduce with the sampler's first-maximum tie-break.
// A split that saw a non-finite logit writes the bad marker.
__global__ void argmax_partials_kernel(const float* __restrict__ logits,
                                       int vocab, int splits,
                                       unsigned long long* __restrict__ partials) {
    chain_wait();
    const int row = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.x);
    const float* row_logits = logits + static_cast<std::size_t>(row) * vocab;
    const int chunk = (vocab + splits - 1) / splits;
    const int begin = split * chunk;
    const int end = min(begin + chunk, vocab);
    const int stride = static_cast<int>(blockDim.x);
    const int base = begin + static_cast<int>(threadIdx.x);
    float values[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int indices[4] = {0, 0, 0, 0};
    bool bad = false;
    for (int i = base; i < end; i += 4 * stride) {
#pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            const int at = i + lane * stride;
            if (at >= end) break;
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
    // One tie-break encoding end to end: each thread packs its winner, and the
    // block reduces with max (the bad marker is all-ones, zero is neutral).
    __shared__ unsigned long long shared[kMaxBlockThreads];
    const int tid = static_cast<int>(threadIdx.x);
    shared[tid] = bad ? kArgmaxBad
                      : (isfinite(best) ? argmax_key(best, best_index) : 0ull);
    __syncthreads();
    for (int step = kMaxBlockThreads / 2; step > 0; step >>= 1) {
        if (tid < step) {
            shared[tid] = max(shared[tid], shared[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        partials[static_cast<std::size_t>(row) * splits + split] = shared[0];
    }
    chain_trigger();
}

// One block reduces the splits of every row and unpacks the id; the bad marker
// fails that row only, matching the host sampler.
__global__ void argmax_finish_kernel(const unsigned long long* __restrict__ partials,
                                     int rows, int splits,
                                     std::int32_t* __restrict__ ids) {
    chain_wait();
    const int row = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    unsigned long long best = 0;
    for (int split = 0; split < splits; ++split) {
        best = max(best, partials[static_cast<std::size_t>(row) * splits + split]);
    }
    if (best == kArgmaxBad) {
        ids[row] = -1;
    } else {
        ids[row] = static_cast<std::int32_t>(
            ~static_cast<int>(static_cast<unsigned>(best & 0xFFFFFFFFu)));
    }
    chain_trigger();
}

// Thread-local partials buffer, grown on demand (the DeferSync contract keeps
// one stream and one call at a time per host thread).
struct ArgmaxWorkspace {
    void* buffer = nullptr;
    std::size_t bytes = 0;
};
inline thread_local ArgmaxWorkspace argmax_workspace;

bool ensure_argmax_workspace(std::size_t bytes) {
    if (bytes <= argmax_workspace.bytes) return true;
    const std::size_t capacity = std::max(bytes, argmax_workspace.bytes * 2);
    if (argmax_workspace.buffer != nullptr) (void)cudaFree(argmax_workspace.buffer);
    argmax_workspace = {};
    void* buffer = nullptr;
    if (cudaMalloc(&buffer, capacity) != cudaSuccess) return false;
    argmax_workspace.buffer = buffer;
    argmax_workspace.bytes = capacity;
    return true;
}
}  // namespace

Status argmax_rows(const float* logits, int rows, int vocab, std::int32_t* ids) {
    if (logits == nullptr || ids == nullptr || rows <= 0 || vocab <= 0 ||
        rows > kMaxBlockThreads) {
        return Status::Error;
    }
    const int splits = std::min(kArgmaxSplitsMax,
                                std::max(1, vocab / (4 * kMaxBlockThreads)));
    const std::size_t bytes = static_cast<std::size_t>(rows) * splits *
                              sizeof(unsigned long long);
    if (!ensure_argmax_workspace(bytes)) return Status::Error;
    auto* partials = static_cast<unsigned long long*>(argmax_workspace.buffer);
    launch_chain(true, dim3(kMaxBlockThreads), argmax_partials_kernel,
                 dim3(splits, rows), logits, vocab, splits, partials);
    launch_chain(true, dim3(kMaxBlockThreads), argmax_finish_kernel, dim3(1),
                 partials, rows, splits, ids);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
