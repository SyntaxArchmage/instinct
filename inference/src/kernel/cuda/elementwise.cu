#include "elementwise.h"

#include "launch.cuh"
#include "reduction.cuh"

namespace instinct::kernel::cuda {
namespace {
enum class UnaryOp { Sigmoid, Silu, Softplus };

template <UnaryOp Op>
__device__ float apply(float value) {
    if constexpr (Op == UnaryOp::Sigmoid) {
        return 1.0f / (1.0f + expf(-value));
    } else if constexpr (Op == UnaryOp::Silu) {
        return value * apply<UnaryOp::Sigmoid>(value);
    } else {
        static_assert(Op == UnaryOp::Softplus, "unhandled unary op");
        return value > 20.0f ? value : logf(1.0f + expf(value));
    }
}

template <UnaryOp Op>
__global__ void unary_kernel(const float* x, int size, float* out) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) out[index] = apply<Op>(x[index]);
}

__global__ void mul_kernel(const float* a, const float* b, int size, float* out) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) out[index] = a[index] * b[index];
}

__global__ void residual_add_kernel(const float* a, const float* b, int size,
                                    float* out) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) out[index] = a[index] + b[index];
}

template <UnaryOp Op>
Status launch_unary(const float* x, int size, float* out) {
    if (x == nullptr || out == nullptr || size <= 0) return Status::Error;
    unary_kernel<Op><<<block_count(size), kMaxBlockThreads>>>(x, size, out);
    return finish_launch();
}
}  // namespace

Status sigmoid(const float* x, int size, float* out) {
    return launch_unary<UnaryOp::Sigmoid>(x, size, out);
}

Status silu(const float* x, int size, float* out) {
    return launch_unary<UnaryOp::Silu>(x, size, out);
}

Status softplus(const float* x, int size, float* out) {
    return launch_unary<UnaryOp::Softplus>(x, size, out);
}

Status mul(const float* a, const float* b, int size, float* out) {
    if (a == nullptr || b == nullptr || out == nullptr || size <= 0) return Status::Error;
    mul_kernel<<<block_count(size), kMaxBlockThreads>>>(a, b, size, out);
    return finish_launch();
}

Status residual_add(const float* a, const float* b, int size, float* out) {
    if (a == nullptr || b == nullptr || out == nullptr || size <= 0) return Status::Error;
    residual_add_kernel<<<block_count(size), kMaxBlockThreads>>>(a, b, size, out);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
