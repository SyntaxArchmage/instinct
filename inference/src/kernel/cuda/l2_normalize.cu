#include "l2_normalize.h"

#include "launch.cuh"
#include "reduction.cuh"

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
__global__ void l2_normalize_heads_kernel(float* values, int groups, int dim,
                                          int stride, float eps) {
    chain_wait();
    const int index = static_cast<int>(blockIdx.x);
    const int row = index / groups;
    const int head = index % groups;
    float* head_values = values + static_cast<std::size_t>(row) * stride +
                         static_cast<std::size_t>(head) * dim;
    const int lane = static_cast<int>(threadIdx.x);
    if (dim <= static_cast<int>(blockDim.x)) {
        const float value = lane < dim ? head_values[lane] : 0.0f;
        const float inv = rsqrtf(block_sum(value * value) + eps);
        if (lane < dim) head_values[lane] = value * inv;
    } else {
        const float inv = rsqrtf(block_sum_sq(head_values, dim) + eps);
        for (int i = lane; i < dim; i += blockDim.x) head_values[i] *= inv;
    }
    chain_trigger();
}
}  // namespace

Status l2_normalize_heads(float* values, int rows, int groups, int dim, int stride,
                          float eps) {
    if (values == nullptr || rows <= 0 || groups <= 0 || dim <= 0 || stride <= 0) {
        return Status::Error;
    }
    const long long head_values = static_cast<long long>(groups) * dim;
    if (head_values > stride) return Status::Error;
    const long long total = static_cast<long long>(rows) * groups;
    if (total > 0x7fffffffLL) return Status::Error;
    launch_chain(true, dim3(warp_threads(dim)), l2_normalize_heads_kernel,
                 dim3(static_cast<unsigned>(total)), values, groups, dim, stride,
                 eps);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
