#include "elementwise.h"

#include "activation.cuh"
#include "launch.cuh"
#include "q8_workspace.cuh"
#include "reduction.cuh"

#include <cuda_fp16.h>

namespace instinct::kernel::cuda {
namespace {
enum class UnaryOp { Sigmoid, Silu, Softplus };

template <UnaryOp Op>
__device__ float apply(float value) {
    if constexpr (Op == UnaryOp::Sigmoid) {
        return sigmoid_value(value);
    } else if constexpr (Op == UnaryOp::Silu) {
        return silu_value(value);
    } else {
        static_assert(Op == UnaryOp::Softplus, "unhandled unary op");
        return softplus_value(value);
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

__global__ void silu_mul_kernel(const float* value, const float* gate, int size,
                                float* out) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) out[index] = value[index] * apply<UnaryOp::Silu>(gate[index]);
}

__global__ void residual_add_kernel(const float* a, const float* b, int size,
                                    float* out) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < size) out[index] = a[index] + b[index];
}

__global__ void sigmoid_mul_strided_kernel(const float* value, const float* gate,
                                           int size, int gate_stride, float* out,
                                           int total) {
    chain_wait();
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int row = index / size;
    const int i = index - row * size;
    out[index] = value[index] *
                 apply<UnaryOp::Sigmoid>(
                     gate[static_cast<std::size_t>(row) * gate_stride + i]);
    chain_trigger();
}

// Decode-width gate kernel that also fills the q8 workspace for the rows it
// writes. The host predicate admits only widths of whole 32-value blocks and
// kMaxBlockThreads is a whole number of warps, so every lane is live and a
// warp's 32 values are exactly one q8 block in canonical order. The f32 value
// uses the plain kernel's expression, and the fill quantizes that register
// value, so it is bitwise with quantize_q8_rows over the written rows: the
// warp's zero-seeded fmax tree finds the same block max (fmax is exact and
// drops NaN, so an all-NaN block still collapses to scale 0), each lane stores
// its int8 byte at the lane-major offset the dp4a tiles read
// (q8_workspace.cuh), and lane 0 writes the block scale.
static_assert(kMaxBlockThreads % kQ8BlockValues == 0,
              "a warp must never span two q8 blocks");
__global__ void sigmoid_mul_strided_q8_kernel(const float* value, const float* gate,
                                              int size, int gate_stride, float* out,
                                              int8_t* __restrict__ q8,
                                              float* __restrict__ scales,
                                              int total) {
    chain_wait();
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int row = index / size;
    const int i = index - row * size;
    const float result =
        value[index] * apply<UnaryOp::Sigmoid>(
                           gate[static_cast<std::size_t>(row) * gate_stride + i]);
    out[index] = result;
    // The rows are contiguous 32-value blocks, so this thread's warp is one
    // whole block and `lane` is the value's position inside it.
    const int lane = index % kQ8BlockValues;
    float max_abs = fmaxf(0.0f, fabsf(result));
#pragma unroll
    for (int offset = kQ8BlockValues / 2; offset > 0; offset >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, offset));
    }
    const float qscale = q8_scale(max_abs);
    const int8_t quantized = q8_value(result, q8_inv_scale(qscale));
    q8[index - lane + q8_group_offset(lane >> 2) + (lane & 3)] = quantized;
    if (lane == 0) scales[index / kQ8BlockValues] = qscale;
    chain_trigger();
}

// Prefill-width gate kernel that also fills the caller-owned f16 tile. The
// width predicate is the q8 one, so the launch's warps are whole 32-value
// blocks in the contiguous [rows, size] order and each lane is one value of the
// block. The f32 value uses the plain kernel's expression and the tile stores
// the q8-dequantized form with f32_to_f16_kernel's zero-seeded block max and
// conversion, so the tile is bitwise with the staging pass over the written
// rows.
__global__ void sigmoid_mul_strided_f16_kernel(const float* value, const float* gate,
                                               int size, int gate_stride, float* out,
                                               __half* __restrict__ tile, int total) {
    const int index = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) return;
    const int row = index / size;
    const int i = index - row * size;
    const float result =
        value[index] * apply<UnaryOp::Sigmoid>(
                           gate[static_cast<std::size_t>(row) * gate_stride + i]);
    out[index] = result;
    // The rows are contiguous 32-value blocks, so this thread's warp is one
    // whole block and this lane is one value of it.
    const float qscale = q8_scale(q8_block_max(result));
    tile[index] = q8_dequant_half(q8_value(result, q8_inv_scale(qscale)), qscale);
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

template <typename Kernel>
Status launch_binary(const float* a, const float* b, int size, float* out,
                     Kernel kernel) {
    if (a == nullptr || b == nullptr || out == nullptr || size <= 0) {
        return Status::Error;
    }
    kernel<<<block_count(size), kMaxBlockThreads>>>(a, b, size, out);
    return finish_launch();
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
    return launch_binary(a, b, size, out, mul_kernel);
}

Status residual_add(const float* a, const float* b, int size, float* out) {
    return launch_binary(a, b, size, out, residual_add_kernel);
}

Status silu_mul(const float* value, const float* gate, int size, float* out) {
    return launch_binary(value, gate, size, out, silu_mul_kernel);
}

Status sigmoid_mul_strided(const float* value, const float* gate, int rows, int size,
                           int gate_stride, float* out) {
    if (value == nullptr || gate == nullptr || out == nullptr || rows <= 0 ||
        size <= 0 || gate_stride < size) {
        return Status::Error;
    }
    const long long total = static_cast<long long>(rows) * size;
    if (total > 0x7fffffffLL) return Status::Error;
    launch_chain(rows == 1, dim3(kMaxBlockThreads), sigmoid_mul_strided_kernel,
                 dim3(block_count(static_cast<int>(total))), value, gate, size,
                 gate_stride, out, static_cast<int>(total));
    return finish_launch();
}

bool sigmoid_mul_strided_q8_supported(int rows, int size, int gate_stride) {
    // The fill's warp trees assume every lane of a 32-value block is active,
    // so the width must be whole q8 blocks; rows * size then is whole warps.
    return rows > 0 && size > 0 && gate_stride >= size &&
           size % kQ8BlockValues == 0 &&
           static_cast<long long>(rows) * size <= 0x7fffffffLL;
}

Status sigmoid_mul_strided_q8(const float* value, const float* gate, int rows,
                              int size, int gate_stride, float* out,
                              std::uint64_t* generation) {
    if (generation == nullptr || value == nullptr || gate == nullptr ||
        out == nullptr ||
        !sigmoid_mul_strided_q8_supported(rows, size, gate_stride)) {
        return Status::Error;
    }
    const int total = rows * size;
    if (!ensure_q8_workspace(static_cast<std::size_t>(total))) {
        return Status::Error;
    }
    // The pointers are taken after the ensure: a growing workspace moves them.
    launch_chain(rows == 1, dim3(kMaxBlockThreads), sigmoid_mul_strided_q8_kernel,
                 dim3(block_count(total)), value, gate, size, gate_stride, out,
                 q8_workspace.values, q8_workspace.scales, total);
    const Status status = finish_launch();
    if (status == Status::Ok) *generation = advance_q8_generation();
    return status;
}

bool sigmoid_mul_strided_f16_supported(int rows, int size, int gate_stride) {
    // The tile fill has exactly the q8 fill's launch geometry (one warp per
    // 32-value block), so it is covered on the same widths.
    return sigmoid_mul_strided_q8_supported(rows, size, gate_stride);
}

Status sigmoid_mul_strided_f16(const float* value, const float* gate, int rows,
                               int size, int gate_stride, float* out, void* tile) {
    if (value == nullptr || gate == nullptr || out == nullptr || tile == nullptr ||
        !sigmoid_mul_strided_f16_supported(rows, size, gate_stride)) {
        return Status::Error;
    }
    const int total = rows * size;
    sigmoid_mul_strided_f16_kernel<<<block_count(total), kMaxBlockThreads>>>(
        value, gate, size, gate_stride, out, static_cast<__half*>(tile), total);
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
