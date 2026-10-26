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

__global__ void sigmoid_mul_strided_kernel(const float* value, const float* gate,
                                           int size, int gate_stride, float* out,
                                           int total) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int row = index / size;
    const int i = index - row * size;
    out[index] = value[index] *
                 apply<UnaryOp::Sigmoid>(
                     gate[static_cast<std::size_t>(row) * gate_stride + i]);
}

__global__ void softplus_affine_kernel(const float* x, const float* bias,
                                       const float* scale, int cols, float* out,
                                       int total) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int column = index % cols;
    out[index] =
        apply<UnaryOp::Softplus>(x[index] + bias[column]) * scale[column];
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

Status sigmoid_mul_strided(const float* value, const float* gate, int rows, int size,
                           int gate_stride, float* out) {
    if (value == nullptr || gate == nullptr || out == nullptr || rows <= 0 ||
        size <= 0 || gate_stride < size) {
        return Status::Error;
    }
    const long long total = static_cast<long long>(rows) * size;
    if (total > 0x7fffffffLL) return Status::Error;
    sigmoid_mul_strided_kernel<<<block_count(static_cast<int>(total)),
                                 kMaxBlockThreads>>>(
        value, gate, size, gate_stride, out, static_cast<int>(total));
    return finish_launch();
}

Status softplus_affine(const float* x, const float* bias, const float* scale, int rows,
                       int cols, float* out) {
    if (x == nullptr || bias == nullptr || scale == nullptr || out == nullptr ||
        rows <= 0 || cols <= 0) {
        return Status::Error;
    }
    const long long total = static_cast<long long>(rows) * cols;
    if (total > 0x7fffffffLL) return Status::Error;
    softplus_affine_kernel<<<block_count(static_cast<int>(total)), kMaxBlockThreads>>>(
        x, bias, scale, cols, out, static_cast<int>(total));
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
