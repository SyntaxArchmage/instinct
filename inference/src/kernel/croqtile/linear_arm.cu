#include "kernel/croqtile/linear_arm.h"

#include "kernel/cuda/epilogue.cuh"
#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/q8_workspace.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

// The generated kernels need the CroqTile runtime and CUTLASS headers; CMake
// adds them only when INSTINCT_WITH_CROQTILE is on. They also bring in
// `using namespace choreo;`, so keep them last and qualify cuda:: names.
#include "generated/q4_0_wgmma_17408.cu"
#include "generated/q4_0_wgmma_5120.cu"
#include "generated/q4_0_wgmma_6144.cu"

namespace instinct::kernel::croqtile {
namespace {
// The arm's intermediate tensors: f16 activations [seq, in_dim] and the WGMMA
// output [out_dim, seq] before the transpose into y. Owned per host thread,
// matching the engine's one-stream/one-forward-at-a-time contract; the buffers
// grow once to the largest routed shape and are then reused.
struct Workspace {
    void* act = nullptr;
    void* out = nullptr;
    std::size_t act_capacity = 0;
    std::size_t out_capacity = 0;
};
thread_local Workspace workspace;

// Grow-only: the MLP alternates between gate/up (out 17408, in 5120) and down
// (out 5120, in 17408) every layer, so matching an exact shape would free and
// reallocate twice per block. Capacity is the max over the routed shapes.
bool reserve(void*& pointer, std::size_t& capacity, std::size_t bytes) {
    if (bytes <= capacity) return true;
    if (pointer != nullptr) (void)cudaFree(pointer);
    pointer = nullptr;
    capacity = 0;
    if (cudaMalloc(&pointer, bytes) != cudaSuccess) return false;
    capacity = bytes;
    return true;
}

bool ensure_workspace(int seq, int out_dim, int in_dim) {
    const std::size_t act_bytes =
        static_cast<std::size_t>(seq) * in_dim * sizeof(__half);
    const std::size_t out_bytes =
        static_cast<std::size_t>(out_dim) * seq * sizeof(float);
    return reserve(workspace.act, workspace.act_capacity, act_bytes) &&
           reserve(workspace.out, workspace.out_capacity, out_bytes);
}

// q8 workspace (lane-major 32-value blocks) -> f16 activations. The block
// geometry and lane-major offset come from the shared q8_workspace helpers.
__global__ void q8_to_f16_kernel(const std::int8_t* values, const float* scales,
                                 __half* out, long elements) {
    const long e = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= elements) return;
    const long block = e / cuda::kQ8BlockValues;
    const int within = static_cast<int>(e - block * cuda::kQ8BlockValues);
    const int offset = cuda::q8_group_offset(within >> 2) + (within & 3);
    out[e] = __float2half(
        scales[block] *
        static_cast<float>(values[block * cuda::kQ8BlockValues + offset]));
}

// [rows, cols] -> [cols, rows], 32x32 shared tiles, with the linear epilogue
// applied on the way out. The epilogue's data tensor is [cols, rows] (token,
// out), matching dst, so it is indexed by the destination coordinate.
__global__ void transpose_epilogue_kernel(const float* src, float* dst, int rows,
                                          int cols, cuda::EpilogueArgs epilogue) {
    __shared__ float tile[32][33];
    const int sx = blockIdx.x * 32 + threadIdx.x;
    const int sy = blockIdx.y * 32 + threadIdx.y;
    if (sx < cols && sy < rows) {
        tile[threadIdx.y][threadIdx.x] = src[static_cast<long>(sy) * cols + sx];
    }
    __syncthreads();
    const int dy = blockIdx.x * 32 + threadIdx.y;
    const int dx = blockIdx.y * 32 + threadIdx.x;
    if (dy < cols && dx < rows) {
        const long index = static_cast<long>(dy) * rows + dx;
        cuda::store_epilogue(tile[threadIdx.x][threadIdx.y], index, dx, epilogue,
                             dst);
    }
}

bool wgmma_device() {
    static const bool ok = [] {
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return false;
        int major = 0;
        int minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                   device) != cudaSuccess) {
            return false;
        }
        if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                   device) != cudaSuccess) {
            return false;
        }
        return major == 9 && minor == 0;
    }();
    return ok;
}
}  // namespace

cuda::Status linear_q4_0(const void* weight, std::int32_t w_type, const float* x,
                         int seq, int out_dim, int in_dim,
                         cuda::EpilogueArgs epilogue, float* y,
                         const cuda::Q4Activation* prepared) {
    if (!cuda::valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return cuda::Status::Error;
    }
    if (w_type != instinct::kernel::kTypeQ4_0) {
        return cuda::Status::Unsupported;
    }
    // The generated kernels are specialized per in_dim (5120 for the MLP
    // gate/up and the attention/GDN input projections, 6144 for the attention
    // output projection, 17408 for the MLP down): constant weight strides are
    // what keep the qs copy vectorized. They also run at most one 128-token
    // tile per block. The plan registers only keys inside this envelope;
    // everything else falls back to Default.
    if ((in_dim != 5120 && in_dim != 6144 && in_dim != 17408) || seq > 128) {
        return cuda::Status::Unsupported;
    }
    if (!wgmma_device()) return cuda::Status::Unsupported;

    if (prepared == nullptr && !cuda::quantize_activation_q8(x, seq, in_dim)) {
        return cuda::Status::Error;
    }
    if (!ensure_workspace(seq, out_dim, in_dim)) return cuda::Status::Error;

    const long elements = static_cast<long>(seq) * in_dim;
    constexpr int kThreads = 256;
    const long blocks = (elements + kThreads - 1) / kThreads;
    q8_to_f16_kernel<<<blocks, kThreads>>>(
        cuda::q8_workspace.values, cuda::q8_workspace.scales,
        static_cast<__half*>(workspace.act), elements);

    // The packed Q4_0 buffer is viewed as qs bytes and as f16 scale words; both
    // views alias the same model weight storage.
    const dim3 grid((out_dim + 63) / 64, (seq + 127) / 128);
    auto* wq =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight));
    auto* wd = reinterpret_cast<f16*>(const_cast<void*>(weight));
    if (in_dim == 5120) {
        __choreo_device_q4_0_wgmma_5120<<<grid, 128>>>(
            wq, wd, static_cast<f16*>(workspace.act),
            static_cast<float*>(workspace.out), static_cast<unsigned>(in_dim),
            static_cast<unsigned>(out_dim), static_cast<unsigned>(seq));
    } else if (in_dim == 6144) {
        __choreo_device_q4_0_wgmma_6144<<<grid, 128>>>(
            wq, wd, static_cast<f16*>(workspace.act),
            static_cast<float*>(workspace.out), static_cast<unsigned>(in_dim),
            static_cast<unsigned>(out_dim), static_cast<unsigned>(seq));
    } else {
        __choreo_device_q4_0_wgmma_17408<<<grid, 128>>>(
            wq, wd, static_cast<f16*>(workspace.act),
            static_cast<float*>(workspace.out), static_cast<unsigned>(in_dim),
            static_cast<unsigned>(out_dim), static_cast<unsigned>(seq));
    }

    const dim3 tgrid((seq + 31) / 32, (out_dim + 31) / 32);
    transpose_epilogue_kernel<<<tgrid, dim3(32, 32)>>>(
        static_cast<const float*>(workspace.out), y, out_dim, seq, epilogue);
    return cuda::finish_launch();
}
}  // namespace instinct::kernel::croqtile
