#include "kernel/croqtile/linear_arm.h"

#include "kernel/cuda/epilogue.cuh"
#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/q8_workspace.cuh"
#include "kernel/cuda/quant_units.cuh"
#include "kernel/plan.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

// The generated kernels need the CroqTile runtime and CUTLASS headers; CMake
// adds them only when INSTINCT_WITH_CROQTILE is on. They also bring in
// `using namespace choreo;`, so keep them last and qualify cuda:: names.
#include "generated/q4_0_wgmma_17408.cu"
#include "generated/q4_0_wgmma_17408_split4.cu"
#include "generated/q4_0_wgmma_17408_split4_f16p_pipe.cu"
#include "generated/q4_0_wgmma_17408_split4_f16p_pipe_n32.cu"
#include "generated/q4_0_wgmma_17408_split4_pipe.cu"
#include "generated/q4_1_wgmma_17408_split4.cu"
#include "generated/q4_1_wgmma_17408_split4_f16p_pipe.cu"
#include "generated/q4_1_wgmma_17408_split4_f16p_pipe_n32.cu"
#include "generated/q4_1_wgmma_17408_split4_pipe.cu"
#include "generated/q4_0_wgmma_5120.cu"
#include "generated/q4_0_wgmma_5120_pipe.cu"
#include "generated/q4_0_wgmma_5120_split2.cu"
#include "generated/q4_0_wgmma_5120_split2_b3.cu"
#include "generated/q4_0_wgmma_5120_split2_b3_f16p_pipe.cu"
#include "generated/q4_0_wgmma_5120_split2_b3_f16p_pipe_n32.cu"
#include "generated/q4_0_wgmma_5120_split2_pipe.cu"
#include "generated/q4_0_wgmma_5120_split4.cu"
#include "generated/q4_0_wgmma_5120_split4_pipe.cu"
#include "generated/q4_0_wgmma_5120_split8.cu"
#include "generated/q4_0_wgmma_5120_split8_f16p_pipe.cu"
#include "generated/q4_0_wgmma_6144.cu"
#include "generated/q4_0_wgmma_6144_split4.cu"
#include "generated/q4_0_wgmma_6144_split4_f16p_pipe.cu"
#include "generated/q4_0_wgmma_6144_split4_f16p_pipe_n32.cu"
#include "generated/q4_0_wgmma_6144_split4_pipe.cu"
#include "generated/f16_gemm_6144_split4.cu"
#include "generated/f16_gemm_6144_split4_f16p.cu"
#include "generated/f16_gemm_6144_split4_f16p_pipe.cu"
#include "generated/f16_gemm_6144_split4_pipe.cu"
#include "generated/f16_gemm_6144_split4_q5k.cu"
#include "generated/f16_gemm_6144_split4_q5k_n32.cu"

namespace instinct::kernel::croqtile {
namespace {
// The arm's intermediate tensors: f16 activations [seq, in_dim], the unsplit
// WGMMA output [out_dim, seq] before the transpose into y, the split-K partials
// [splits, out_dim, seq] the combine pass reduces, and the f16 staging buffer
// for Q5_K weights [out_dim, in_dim]. Owned per host thread, matching the
// engine's one-stream/one-forward-at-a-time contract; the buffers grow once to
// the largest routed shape and are then reused.
struct Workspace {
    void* act = nullptr;
    void* act_swiglu = nullptr;
    void* out = nullptr;
    void* partials = nullptr;
    void* partials_up = nullptr;
    void* partials_wq = nullptr;
    void* weights = nullptr;
    std::size_t act_capacity = 0;
    std::size_t act_swiglu_capacity = 0;
    std::size_t out_capacity = 0;
    std::size_t partial_capacity = 0;
    std::size_t partial_up_capacity = 0;
    std::size_t partial_wq_capacity = 0;
    std::size_t weights_capacity = 0;
    std::uint64_t swiglu_generation = 0;
};
thread_local Workspace workspace;

// The fused attention triple overlaps two independent launch groups: the wk/wv
// pair runs on this thread's second stream while the default stream runs wq and
// its transpose. The stream is non-blocking so the legacy default stream does
// not implicitly serialize against it; the two events order the pair after the
// activation tile's producer and the paired combine after the pair. One forward
// runs at a time per thread, so the single stream and its two events are
// reused; like the workspace they are intentionally never destroyed.
struct OverlayStream {
    cudaStream_t stream = nullptr;
    cudaEvent_t tile_ready = nullptr;
    cudaEvent_t pair_done = nullptr;
};

OverlayStream& overlay_stream() {
    static thread_local OverlayStream state = [] {
        OverlayStream created;
        if (cudaStreamCreateWithFlags(&created.stream, cudaStreamNonBlocking) !=
                cudaSuccess ||
            cudaEventCreateWithFlags(&created.tile_ready,
                                     cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&created.pair_done,
                                     cudaEventDisableTiming) != cudaSuccess) {
            created.stream = nullptr;
        }
        return created;
    }();
    return state;
}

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

// The split count is a property of the generated kernel; 0 means the unsplit
// arm. Every registered wide 5120 row now takes the split route at the full
// tile: the attention wq row (192 output blocks) is the smallest of them, and
// its 2-way split doubles the grid to 384 blocks, which is what fills the
// prologue window (measured 0.066 vs 0.081 ms against the unsplit pipe on the
// f16-partials form; the older 0.163 vs 0.151 ms decision priced the f32 split
// before the ring repair, see wide_5120_split).
constexpr int kSplitSeq = 128;         // the registered prefill width
constexpr int kSplitBlockLimit = 128;  // output blocks below one full wave
// The pipelined kernels carry a future ring with one slot per warp of the
// 128-thread block plus the 127 bytes the aligned ring pointer can consume.
constexpr int kPipeWarps = 128 / 32;
constexpr int kPipeRingShared =
    kPipeWarps * static_cast<int>(sizeof(choreo::future_ring<6>)) + 127;
// The f16 ssm_out pipeline's two-stage weight/activation arena is dynamic
// shared memory; after it come the per-warp ring slots and the 1023 bytes the
// 1024-byte swizzle alignment can consume. test_croqtile_pipe asserts the
// artifact's alignment and pool repairs.
constexpr int kF16StageShared = 2 * 64 * 64 * 2 + 2 * 128 * 64 * 2;
constexpr int kF16PipeSharedBytes =
    kF16StageShared +
    kPipeWarps * static_cast<int>(sizeof(choreo::future_ring<6>)) + (1024 - 1);

int split_count(int in_dim, int out_blocks) {
    // The wk/wv pair is the only launch at 16 output blocks; four splits leave
    // it at 64 blocks, so the 5120 arm carries a deeper variant for it.
    if (in_dim == 5120 && out_blocks <= 16) return 8;
    // The GDN z row (6144, 96 output blocks), the attention wq row (12288,
    // 192), the wide GDN wqkv row (10240, 160) and the MLP gate/up rows
    // (17408, 272) take the 2-way split: z's 192-block launch fits one
    // two-block wave at the natural register count, while wq's 384, wqkv's 320
    // and gate/up's 544 blocks need the three-block-bound artifact to fill the
    // machine (kernel-only 0.097 vs 0.121, 0.174 vs 0.187 and 0.066 vs 0.081 ms
    // for wq on the f16-partials form). Unregistered 5120 shapes with fewer
    // than 128 output blocks keep the 4-way split.
    if (in_dim == 5120 &&
        (out_blocks == 96 || out_blocks == 160 || out_blocks == 192 ||
         out_blocks == 272)) {
        return 2;
    }
    switch (in_dim) {
        case 5120: return 4;
        case 6144: return 4;
        case 17408: return 4;
        default: return 0;
    }
}

// The wide 5120 rows at 128 or more output blocks take the split route for
// every seq in (0, kSplitSeq]: the GDN wqkv row (10240x5120, 160 blocks -> 320)
// and the MLP gate/up rows (17408x5120, 272 blocks -> 544), both on the
// three-block-bound split2 artifact, and the attention wq row (12288, 192
// blocks) on the same split count (see split_count and f16_partials_route).
// The split arms always compute a padded 128-token WGMMA tile with zero rows
// past seq and the combine reads only the first seq columns, so partial chunks
// share the pipelined f16-partials split2 b3 arm (~0.06-0.10 ms) instead of
// falling back to the unsplit serial kernel.
bool wide_5120_split(int in_dim, int seq, int out_dim) {
    return in_dim == 5120 && seq > 0 && seq <= kSplitSeq &&
           (out_dim == 10240 || out_dim == 12288 || out_dim == 17408);
}

bool ensure_workspace(int seq, int out_dim, int in_dim, int splits) {
    // Split arms stage a full 128-token activation tile and pad the partials to
    // it, so a partial chunk costs and stores exactly like a full one.
    const int act_rows = splits > 0 ? kSplitSeq : seq;
    const std::size_t act_bytes =
        static_cast<std::size_t>(act_rows) * in_dim * sizeof(__half);
    if (!reserve(workspace.act, workspace.act_capacity, act_bytes)) return false;
    if (splits > 0) {
        const std::size_t partial_bytes = static_cast<std::size_t>(splits) *
                                          out_dim * kSplitSeq * sizeof(float);
        return reserve(workspace.partials, workspace.partial_capacity,
                       partial_bytes);
    }
    const std::size_t out_bytes =
        static_cast<std::size_t>(out_dim) * seq * sizeof(float);
    return reserve(workspace.out, workspace.out_capacity, out_bytes);
}

// q8 workspace (lane-major 32-value blocks) -> f16 activations, eight
// consecutive values per thread. An 8-aligned chunk always spans exactly two
// 4-value lane words of the same 32-value block, so one thread loads the
// block's scale once, reads the two lane-major 4-byte words, applies the same
// float scale * int8 expression and __float2half conversion per value, and
// writes one 16-byte store. The lane offsets come from the shared q8_workspace
// helpers. Rows past `valid` are zeroed in 16-byte stores (every routed in_dim
// is a multiple of eight, so `valid` stays 8-aligned); the masked tail keeps
// any other element count correct.
__global__ void q8_to_f16_kernel(const std::int8_t* values, const float* scales,
                                 __half* out, long elements, long valid) {
    const long e =
        (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (e + 7 < elements) {
        if (e >= valid) {
            *reinterpret_cast<uint4*>(out + e) = make_uint4(0, 0, 0, 0);
            return;
        }
        const long block = e / cuda::kQ8BlockValues;
        const int within = static_cast<int>(e - block * cuda::kQ8BlockValues);
        const int group = within >> 2;
        const std::int8_t* base =
            values + block * cuda::kQ8BlockValues;
        const int low = *reinterpret_cast<const int*>(
            base + cuda::q8_group_offset(group));
        const int high = *reinterpret_cast<const int*>(
            base + cuda::q8_group_offset(group + 1));
        const float scale = scales[block];
        alignas(16) __half staged[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::int8_t v0 =
                static_cast<std::int8_t>((low >> (8 * i)) & 0xFF);
            const std::int8_t v1 =
                static_cast<std::int8_t>((high >> (8 * i)) & 0xFF);
            staged[i] = __float2half(scale * static_cast<float>(v0));
            staged[4 + i] = __float2half(scale * static_cast<float>(v1));
        }
        *reinterpret_cast<uint4*>(out + e) =
            *reinterpret_cast<const uint4*>(staged);
    } else if (e < elements) {
        for (long i = e; i < elements; ++i) {
            if (i >= valid) {
                out[i] = __float2half(0.0f);
                continue;
            }
            const long block = i / cuda::kQ8BlockValues;
            const int within =
                static_cast<int>(i - block * cuda::kQ8BlockValues);
            const int offset =
                cuda::q8_group_offset(within >> 2) + (within & 3);
            out[i] = __float2half(
                scales[block] *
                static_cast<float>(
                    values[block * cuda::kQ8BlockValues + offset]));
        }
    }
}

// f32 activation rows -> f16 in one pass, eight consecutive values per thread.
// The value the q8 workspace path would reconstruct is computed in registers
// instead: the 32-value block's scale is the standalone quantizer's max/127,
// each value is rounded to int8 with the same expression, and the dequantized
// value is converted and stored, so the tile is bitwise with
// quantize_activation_q8 + q8_to_f16_kernel while the q8 values and scales are
// never written or read back. The four threads that share a block reduce its
// max through lane shuffles; every launched thread runs the shuffles so a tail
// warp never leaves them partial.
// Rows past `valid` are zeroed in 16-byte stores, and every routed in_dim is a
// multiple of the 32-value block, so a block never straddles the valid edge and
// the element count is always a multiple of eight (no scalar tail).
__device__ __forceinline__ __half quantize_to_half(float value, float scale,
                                                   float inv_scale) {
    return __float2half(scale *
                        static_cast<float>(cuda::q8_value(value, inv_scale)));
}

__global__ void f32_to_f16_kernel(const float* __restrict__ x,
                                  __half* __restrict__ out, long elements,
                                  long valid) {
    const long e =
        (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    const bool full = e + 7 < elements;
    float4 low = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 high = low;
    float max_abs = 0.0f;
    if (full && e < valid) {
        low = *reinterpret_cast<const float4*>(x + e);
        high = *reinterpret_cast<const float4*>(x + e + 4);
        max_abs = fmaxf(fmaxf(fabsf(low.x), fabsf(low.y)),
                        fmaxf(fabsf(low.z), fabsf(low.w)));
        max_abs = fmaxf(max_abs, fmaxf(fmaxf(fabsf(high.x), fabsf(high.y)),
                                       fmaxf(fabsf(high.z), fabsf(high.w))));
        // The standalone quantizer folds each block into a max that starts at
        // zero, so a chunk of NaNs contributes nothing (fmaxf returns its
        // non-NaN operand); fold that zero in here so a NaN-only block lands on
        // the same scale-0, all-zero tile instead of a NaN scale.
        max_abs = fmaxf(0.0f, max_abs);
    }
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 1));
    max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 2));
    if (!full) return;
    if (e >= valid) {
        *reinterpret_cast<uint4*>(out + e) = make_uint4(0, 0, 0, 0);
        return;
    }
    const float scale = cuda::q8_scale(max_abs);
    const float inv = cuda::q8_inv_scale(scale);
    alignas(16) __half staged[8];
    staged[0] = quantize_to_half(low.x, scale, inv);
    staged[1] = quantize_to_half(low.y, scale, inv);
    staged[2] = quantize_to_half(low.z, scale, inv);
    staged[3] = quantize_to_half(low.w, scale, inv);
    staged[4] = quantize_to_half(high.x, scale, inv);
    staged[5] = quantize_to_half(high.y, scale, inv);
    staged[6] = quantize_to_half(high.z, scale, inv);
    staged[7] = quantize_to_half(high.w, scale, inv);
    *reinterpret_cast<uint4*>(out + e) =
        *reinterpret_cast<const uint4*>(staged);
}

// Packed Q5_K [out_dim, in_dim] -> f16, eight consecutive values per thread.
// Q5_KBlock owns the 176-byte block layout (d, dmin, 12 packed scale/min bytes,
// 32 high-bit bytes, 128 nibble bytes). A 32-value group shares one scale/min
// pair, and its eight-value lane chunks share the same ql bytes and qh bit, so
// one thread hoists d, dmin, scale and minimum once, loads the group's eight ql
// bytes and eight qh bytes as two 8-byte words, keeps the exact warp_value
// float expression per value, and writes one 16-byte store. The element offset
// is a multiple of eight, so both the weight loads and the f16 store are
// naturally aligned. Staging once per call keeps the dequant out of the MMA
// fragment: ssm_out pays 21.6 MB read + 63 MB write here, and the GEMM then
// streams the f16 copy once. The scalar tail keeps any non-multiple-of-eight
// element count correct.
__global__ void q5_k_to_f16_kernel(const std::uint8_t* weights, __half* out,
                                   long elements) {
    const long e =
        (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (e + 7 < elements) {
        const long block = e / cuda::Q5_KBlock::kSize;
        const int within =
            static_cast<int>(e - block * cuda::Q5_KBlock::kSize);
        const int group = within / 32;
        const int lane = within % 32;
        const std::uint8_t* base =
            weights + block * cuda::Q5_KBlock::kBytes;
        const float d = cuda::load_f16(base);
        const float minimum_scale = cuda::load_f16(base + 2);
        int scale = 0;
        int minimum = 0;
        cuda::Q5_KBlock::scale_min(base + 4, group, scale, minimum);
        const std::uint64_t ql = *reinterpret_cast<const std::uint64_t*>(
            base + 48 + (group >> 1) * 32 + lane);
        const std::uint64_t qh =
            *reinterpret_cast<const std::uint64_t*>(base + 16 + lane);
        // The odd group's values live in the high nibbles of the shared ql
        // bytes, exactly as warp_value selects them.
        const int shift = (group & 1) ? 4 : 0;
        alignas(16) __half values[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int low =
                static_cast<int>((ql >> (8 * i + shift)) & 0x0F);
            const int high =
                static_cast<int>((qh >> (8 * i + group)) & 1);
            const int q = low | (high << 4);
            values[i] = __float2half(
                d * static_cast<float>(scale) * static_cast<float>(q) -
                minimum_scale * static_cast<float>(minimum));
        }
        *reinterpret_cast<uint4*>(out + e) =
            *reinterpret_cast<const uint4*>(values);
    } else if (e < elements) {
        for (long i = e; i < elements; ++i) {
            const long block = i / cuda::Q5_KBlock::kSize;
            const int within =
                static_cast<int>(i - block * cuda::Q5_KBlock::kSize);
            out[i] = __float2half(cuda::Q5_KBlock::warp_value(
                weights + block * cuda::Q5_KBlock::kBytes, within % 32,
                within / 32));
        }
    }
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

// Applies the routed elementwise epilogue to four consecutive destination
// values. The math is store_epilogue's, with the epilogue data read as float4;
// the unrouted kinds return false so the caller keeps the scalar per-element
// path (and its SoftplusAffine bias/scale semantics).
__device__ __forceinline__ bool float4_epilogue(float4& value, long index,
                                                cuda::EpilogueArgs epilogue) {
    switch (epilogue.kind) {
        case cuda::Epilogue::None:
            return true;
        case cuda::Epilogue::Residual: {
            const float4 data =
                *reinterpret_cast<const float4*>(epilogue.data + index);
            value.x += data.x;
            value.y += data.y;
            value.z += data.z;
            value.w += data.w;
            return true;
        }
        case cuda::Epilogue::SiluMul: {
            const float4 data =
                *reinterpret_cast<const float4*>(epilogue.data + index);
            value.x *= cuda::silu_value(data.x);
            value.y *= cuda::silu_value(data.y);
            value.z *= cuda::silu_value(data.z);
            value.w *= cuda::silu_value(data.w);
            return true;
        }
        default:
            return false;
    }
}

// Stores four consecutive destination values, applying float4_epilogue when the
// kind is routed and falling back to store_epilogue's per-element path
// otherwise (which keeps the SoftplusAffine bias/scale semantics).
__device__ __forceinline__ void store_float4_epilogue(float4 value, long index,
                                                      int out,
                                                      cuda::EpilogueArgs epilogue,
                                                      float* dst) {
    if (float4_epilogue(value, index, epilogue)) {
        *reinterpret_cast<float4*>(dst + index) = value;
    } else {
        cuda::store_epilogue(value.x, index + 0, out + 0, epilogue, dst);
        cuda::store_epilogue(value.y, index + 1, out + 1, epilogue, dst);
        cuda::store_epilogue(value.z, index + 2, out + 2, epilogue, dst);
        cuda::store_epilogue(value.w, index + 3, out + 3, epilogue, dst);
    }
}

// True when a transpose pass can use the float4 tiling: a full 32x32 tile (so
// there are no masked tails) and a routed elementwise epilogue.
bool float4_epilogue_route(int seq, int out_dim, cuda::EpilogueArgs epilogue) {
    return seq % 32 == 0 && out_dim % 32 == 0 &&
           (epilogue.kind == cuda::Epilogue::None ||
            epilogue.kind == cuda::Epilogue::Residual ||
            epilogue.kind == cuda::Epilogue::SiluMul);
}

// The precondition every f16-partials path shares: a partial or full tile in
// (0, kSplitSeq] with 32-row output blocks and an elementwise routed epilogue.
// The split kernels always compute a padded 128-token WGMMA tile with zero
// rows past seq, and the combine reads only the first seq columns, so partial
// chunks can share the pipelined f16-partials kernels; the seq % 32 != 0
// combine takes the scalar templated half path below.
bool f16_partials_route(int seq, int out_dim, cuda::EpilogueArgs epilogue) {
    return seq > 0 && seq <= kSplitSeq && out_dim % 32 == 0 &&
           (epilogue.kind == cuda::Epilogue::None ||
            epilogue.kind == cuda::Epilogue::Residual ||
            epilogue.kind == cuda::Epilogue::SiluMul);
}

// True for the row whose unsplit pipe stores the transposed output itself: the
// attention wq row (12288x5120) at the 128-token tile with a None epilogue.
// The folded store is a plain transposing copy, so it cannot carry an
// elementwise epilogue; every other row keeps the [out_dim, tokens]
// intermediate and the transpose pass.
bool folded_store_route(int seq, int out_dim, int in_dim,
                        cuda::EpilogueArgs epilogue) {
    return seq == kSplitSeq && in_dim == 5120 && out_dim == 12288 &&
           epilogue.kind == cuda::Epilogue::None;
}

// [rows, cols] -> [cols, rows] with the linear epilogue, float4 on both global
// sides: an 8x32 block moves four consecutive tokens per thread on the load and
// four consecutive out rows per thread on the store. The padded shared tile
// keeps both phases bank-conflict free. The elementwise math and the epilogue
// data reads are exactly those of store_epilogue; only the access width changes.
// Full 32x32 tiles with the routed epilogue kinds only: partial tiles and the
// unrouted kinds keep the scalar kernel below. The default branch still calls
// store_epilogue per element so a misrouted kind cannot change semantics.
__global__ void transpose_epilogue_float4_kernel(const float* src, float* dst,
                                                 int rows, int cols,
                                                 cuda::EpilogueArgs epilogue) {
    __shared__ float tile[32][33];
    const int sx = blockIdx.x * 32 + threadIdx.x * 4;
    const int sy = blockIdx.y * 32 + threadIdx.y;
    const float4 values = *reinterpret_cast<const float4*>(
        src + static_cast<long>(sy) * cols + sx);
    tile[threadIdx.y][threadIdx.x * 4 + 0] = values.x;
    tile[threadIdx.y][threadIdx.x * 4 + 1] = values.y;
    tile[threadIdx.y][threadIdx.x * 4 + 2] = values.z;
    tile[threadIdx.y][threadIdx.x * 4 + 3] = values.w;
    __syncthreads();
    const int token = blockIdx.x * 32 + threadIdx.y;
    const int out = blockIdx.y * 32 + threadIdx.x * 4;
    float v0 = tile[threadIdx.x * 4 + 0][threadIdx.y];
    float v1 = tile[threadIdx.x * 4 + 1][threadIdx.y];
    float v2 = tile[threadIdx.x * 4 + 2][threadIdx.y];
    float v3 = tile[threadIdx.x * 4 + 3][threadIdx.y];
    const long index = static_cast<long>(token) * rows + out;
    store_float4_epilogue(make_float4(v0, v1, v2, v3), index, out, epilogue,
                          dst);
}

// Four consecutive partial values at lane width, f32 or f16. The f16 form is
// the gate/up route's half-width artifact: it reads the same 8-byte-aligned
// element offsets the f32 form reads as one 8-byte load of four halves and
// converts the same two half2 pairs in order, so a consumer sees exactly the
// f16 values its producer stored. The offset is always a multiple of four half
// elements (8 bytes): sx = blockIdx.x * 32 + threadIdx.x * 4 is a multiple of
// four, partial_stride is 128 or a multiple of 32, and splitting the partial
// buffers by split * rows * partial_stride preserves the 8-byte alignment of
// the device workspace allocations.
__device__ __forceinline__ float4 load_partial4(const float* partials,
                                                long offset) {
    return *reinterpret_cast<const float4*>(partials + offset);
}

__device__ __forceinline__ float4 load_partial4(const __half* partials,
                                                long offset) {
    const uint2 raw = *reinterpret_cast<const uint2*>(partials + offset);
    const __half2 low = __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(raw.x)),
        __ushort_as_half(static_cast<unsigned short>(raw.x >> 16)));
    const __half2 high = __halves2half2(
        __ushort_as_half(static_cast<unsigned short>(raw.y)),
        __ushort_as_half(static_cast<unsigned short>(raw.y >> 16)));
    const float2 lo = __half22float2(low);
    const float2 hi = __half22float2(high);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// Split-K partials at float4 width: an 8x32 block loads four consecutive
// tokens per thread for every split (partial stride 128, so the loads are
// 16-byte aligned) into four independent accumulators in the same fixed split
// order, transposes through the padded tile, and stores four consecutive out
// rows per thread with the per-element epilogue. Only full 32x32 tiles with a
// routed kind; partial chunks and other kinds keep the scalar kernel, whose
// per-element sum order is identical. `Partial` is float for the f32-partials
// routes and __half for the gate/up f16-partials route.
template <typename Partial>
__global__ void combine_epilogue_float4_kernel(const Partial* partials,
                                               float* dst, int rows, int cols,
                                               int partial_stride, int splits,
                                               cuda::EpilogueArgs epilogue) {
    cuda::chain_wait();
    __shared__ float tile[32][33];
    const int sx = blockIdx.x * 32 + threadIdx.x * 4;
    const int sy = blockIdx.y * 32 + threadIdx.y;
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int split = 0; split < splits; ++split) {
        const float4 part = load_partial4(
            partials,
            (static_cast<long>(split) * rows + sy) * partial_stride + sx);
        value.x += part.x;
        value.y += part.y;
        value.z += part.z;
        value.w += part.w;
    }
    tile[threadIdx.y][threadIdx.x * 4 + 0] = value.x;
    tile[threadIdx.y][threadIdx.x * 4 + 1] = value.y;
    tile[threadIdx.y][threadIdx.x * 4 + 2] = value.z;
    tile[threadIdx.y][threadIdx.x * 4 + 3] = value.w;
    __syncthreads();
    const int token = blockIdx.x * 32 + threadIdx.y;
    const int out = blockIdx.y * 32 + threadIdx.x * 4;
    float4 result = make_float4(
        tile[threadIdx.x * 4 + 0][threadIdx.y],
        tile[threadIdx.x * 4 + 1][threadIdx.y],
        tile[threadIdx.x * 4 + 2][threadIdx.y],
        tile[threadIdx.x * 4 + 3][threadIdx.y]);
    const long index = static_cast<long>(token) * rows + out;
    store_float4_epilogue(result, index, out, epilogue, dst);
    cuda::chain_trigger();
}

// The fused MLP gate/up pair's combine: two split-K partial sets reduced in
// one pass that writes gate_y (the gate sum, the None epilogue's float4 store),
// up_y (the up sum times silu of the in-register gate value) and optionally the
// same swiglu values as an f16 [token, out] tile, which the MLP's down row
// consumes as its prepared activation. The sums take the same fixed split order
// and float4 lane shape as the separate combine_epilogue_float4_kernel calls,
// and the up multiply is the same silu_value expression float4_epilogue applies
// to its data tensor, so both f32 outputs are bitwise with the two single-row
// combines. `Partial` is __half on the gate/up f16-partials route (both sets
// share it); `gate_dst` and `f16_dst` may be null (a caller that only wants the
// f16 handoff passes no gate buffer). `quantize_f16` rounds the swiglu tile
// through the same 32-value q8 scale tree as f32_to_f16_kernel: a partial
// prefill chunk's separate down arm would stage the f32 up rows through that
// pass, so the direct tile must match it bitwise for chunked-prefill parity;
// the full 128-token tile keeps its existing raw f16 handoff. Full 32x32 tiles
// only; the fused route covers 32-multiple seq chunks up to 128 x 17408.
template <typename Partial>
__global__ void combine_gate_up_float4_kernel(const Partial* gate_partials,
                                              const Partial* up_partials,
                                              float* gate_dst, float* up_dst,
                                              __half* f16_dst, int rows,
                                              int partial_stride, int splits,
                                              bool quantize_f16) {
    cuda::chain_wait();
    __shared__ float gate_tile[32][33];
    __shared__ float up_tile[32][33];
    const int sx = blockIdx.x * 32 + threadIdx.x * 4;
    const int sy = blockIdx.y * 32 + threadIdx.y;
    float4 gate = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 up = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int split = 0; split < splits; ++split) {
        const long offset =
            (static_cast<long>(split) * rows + sy) * partial_stride + sx;
        const float4 gate_part = load_partial4(gate_partials, offset);
        const float4 up_part = load_partial4(up_partials, offset);
        gate.x += gate_part.x;
        gate.y += gate_part.y;
        gate.z += gate_part.z;
        gate.w += gate_part.w;
        up.x += up_part.x;
        up.y += up_part.y;
        up.z += up_part.z;
        up.w += up_part.w;
    }
    gate_tile[threadIdx.y][threadIdx.x * 4 + 0] = gate.x;
    gate_tile[threadIdx.y][threadIdx.x * 4 + 1] = gate.y;
    gate_tile[threadIdx.y][threadIdx.x * 4 + 2] = gate.z;
    gate_tile[threadIdx.y][threadIdx.x * 4 + 3] = gate.w;
    up_tile[threadIdx.y][threadIdx.x * 4 + 0] = up.x;
    up_tile[threadIdx.y][threadIdx.x * 4 + 1] = up.y;
    up_tile[threadIdx.y][threadIdx.x * 4 + 2] = up.z;
    up_tile[threadIdx.y][threadIdx.x * 4 + 3] = up.w;
    __syncthreads();
    const int token = blockIdx.x * 32 + threadIdx.y;
    const int out = blockIdx.y * 32 + threadIdx.x * 4;
    const long index = static_cast<long>(token) * rows + out;
    const float4 gate_result = make_float4(
        gate_tile[threadIdx.x * 4 + 0][threadIdx.y],
        gate_tile[threadIdx.x * 4 + 1][threadIdx.y],
        gate_tile[threadIdx.x * 4 + 2][threadIdx.y],
        gate_tile[threadIdx.x * 4 + 3][threadIdx.y]);
    float4 up_result = make_float4(
        up_tile[threadIdx.x * 4 + 0][threadIdx.y],
        up_tile[threadIdx.x * 4 + 1][threadIdx.y],
        up_tile[threadIdx.x * 4 + 2][threadIdx.y],
        up_tile[threadIdx.x * 4 + 3][threadIdx.y]);
    up_result.x *= cuda::silu_value(gate_result.x);
    up_result.y *= cuda::silu_value(gate_result.y);
    up_result.z *= cuda::silu_value(gate_result.z);
    up_result.w *= cuda::silu_value(gate_result.w);
    if (gate_dst != nullptr) {
        store_float4_epilogue(gate_result, index, out, {}, gate_dst);
    }
    if (up_dst != nullptr) {
        *reinterpret_cast<float4*>(up_dst + index) = up_result;
    }
    if (f16_dst != nullptr) {
        // The down row's act tile is [token, out] f16; the four lanes are one
        // 8-byte store (index is a multiple of four).
        alignas(8) __half staged[4];
        if (quantize_f16) {
            // One 32-column block is the eight lanes of this token row; the
            // max, scale and per-value expression match f32_to_f16_kernel, so
            // the tile is bitwise with staging the f32 up rows through it.
            float max_abs = fmaxf(
                0.0f, fmaxf(fmaxf(fabsf(up_result.x), fabsf(up_result.y)),
                            fmaxf(fabsf(up_result.z), fabsf(up_result.w))));
            max_abs =
                fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, 1));
            max_abs =
                fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, 2));
            max_abs =
                fmaxf(max_abs, __shfl_xor_sync(0xFFFFFFFFu, max_abs, 4));
            const float scale = cuda::q8_scale(max_abs);
            const float inv = cuda::q8_inv_scale(scale);
            staged[0] = quantize_to_half(up_result.x, scale, inv);
            staged[1] = quantize_to_half(up_result.y, scale, inv);
            staged[2] = quantize_to_half(up_result.z, scale, inv);
            staged[3] = quantize_to_half(up_result.w, scale, inv);
        } else {
            staged[0] = __float2half(up_result.x);
            staged[1] = __float2half(up_result.y);
            staged[2] = __float2half(up_result.z);
            staged[3] = __float2half(up_result.w);
        }
        *reinterpret_cast<uint2*>(f16_dst + index) =
            *reinterpret_cast<const uint2*>(staged);
    }
    cuda::chain_trigger();
}

// The fused wk/wv plan pair's combine: two f16 split partial sets reduced in
// one pass, both sums transposed through padded tiles and stored as plain f32
// float4s (the pair's epilogue is None). The per-element arithmetic is exactly
// combine_epilogue_float4_kernel<__half>'s: the same fixed split order, the same
// float4 lane shape and the same plain store, so both outputs are bitwise with
// the two single-row combines.
__global__ void combine_pair_float4_kernel(const __half* partials0,
                                           const __half* partials1, float* dst0,
                                           float* dst1, int rows,
                                           int partial_stride, int splits) {
    cuda::chain_wait();
    __shared__ float tile0[32][33];
    __shared__ float tile1[32][33];
    const int sx = blockIdx.x * 32 + threadIdx.x * 4;
    const int sy = blockIdx.y * 32 + threadIdx.y;
    float4 value0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 value1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int split = 0; split < splits; ++split) {
        const long offset =
            (static_cast<long>(split) * rows + sy) * partial_stride + sx;
        const float4 part0 = load_partial4(partials0, offset);
        const float4 part1 = load_partial4(partials1, offset);
        value0.x += part0.x;
        value0.y += part0.y;
        value0.z += part0.z;
        value0.w += part0.w;
        value1.x += part1.x;
        value1.y += part1.y;
        value1.z += part1.z;
        value1.w += part1.w;
    }
    tile0[threadIdx.y][threadIdx.x * 4 + 0] = value0.x;
    tile0[threadIdx.y][threadIdx.x * 4 + 1] = value0.y;
    tile0[threadIdx.y][threadIdx.x * 4 + 2] = value0.z;
    tile0[threadIdx.y][threadIdx.x * 4 + 3] = value0.w;
    tile1[threadIdx.y][threadIdx.x * 4 + 0] = value1.x;
    tile1[threadIdx.y][threadIdx.x * 4 + 1] = value1.y;
    tile1[threadIdx.y][threadIdx.x * 4 + 2] = value1.z;
    tile1[threadIdx.y][threadIdx.x * 4 + 3] = value1.w;
    __syncthreads();
    const int token = blockIdx.x * 32 + threadIdx.y;
    const int out = blockIdx.y * 32 + threadIdx.x * 4;
    const long index = static_cast<long>(token) * rows + out;
    *reinterpret_cast<float4*>(dst0 + index) =
        make_float4(tile0[threadIdx.x * 4 + 0][threadIdx.y],
                    tile0[threadIdx.x * 4 + 1][threadIdx.y],
                    tile0[threadIdx.x * 4 + 2][threadIdx.y],
                    tile0[threadIdx.x * 4 + 3][threadIdx.y]);
    *reinterpret_cast<float4*>(dst1 + index) =
        make_float4(tile1[threadIdx.x * 4 + 0][threadIdx.y],
                    tile1[threadIdx.x * 4 + 1][threadIdx.y],
                    tile1[threadIdx.x * 4 + 2][threadIdx.y],
                    tile1[threadIdx.x * 4 + 3][threadIdx.y]);
    cuda::chain_trigger();
}

// The fused GDN wqkv/z pair's combine: two f16 split partial sets of different
// heights reduced in one pass. The grid's y tiles walk the first matrix's row
// tiles then the second's, and each block picks its matrix (and its row count,
// partial base and destination) from that split, then runs exactly
// combine_epilogue_float4_kernel<__half>'s fixed split order, float4 lane shape
// and plain store, so both outputs are bitwise with the two single-row
// combines.
__global__ void combine_pair_varying_float4_kernel(
    const __half* partials0, const __half* partials1, float* dst0, float* dst1,
    int rows0, int rows1, int partial_stride, int splits) {
    cuda::chain_wait();
    __shared__ float tile[32][33];
    const int row_tiles0 = rows0 / 32;
    const bool second = static_cast<int>(blockIdx.y) >= row_tiles0;
    const __half* partials = second ? partials1 : partials0;
    float* dst = second ? dst1 : dst0;
    const int rows = second ? rows1 : rows0;
    const int row_tile =
        static_cast<int>(blockIdx.y) - (second ? row_tiles0 : 0);
    const int sx = blockIdx.x * 32 + threadIdx.x * 4;
    const int sy = row_tile * 32 + threadIdx.y;
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int split = 0; split < splits; ++split) {
        const float4 part = load_partial4(
            partials,
            (static_cast<long>(split) * rows + sy) * partial_stride + sx);
        value.x += part.x;
        value.y += part.y;
        value.z += part.z;
        value.w += part.w;
    }
    tile[threadIdx.y][threadIdx.x * 4 + 0] = value.x;
    tile[threadIdx.y][threadIdx.x * 4 + 1] = value.y;
    tile[threadIdx.y][threadIdx.x * 4 + 2] = value.z;
    tile[threadIdx.y][threadIdx.x * 4 + 3] = value.w;
    __syncthreads();
    const int token = blockIdx.x * 32 + threadIdx.y;
    const int out = row_tile * 32 + threadIdx.x * 4;
    const long index = static_cast<long>(token) * rows + out;
    *reinterpret_cast<float4*>(dst + index) =
        make_float4(tile[threadIdx.x * 4 + 0][threadIdx.y],
                    tile[threadIdx.x * 4 + 1][threadIdx.y],
                    tile[threadIdx.x * 4 + 2][threadIdx.y],
                    tile[threadIdx.x * 4 + 3][threadIdx.y]);
    cuda::chain_trigger();
}

// The fused attention prologue's single combine: the wq row's two split
// partials and the wk/wv pair's eight, folded in one pass. blockIdx.y walks
// wq's 32-row output tiles first, then wk's, then wv's, and every block picks
// its matrix (row count, split count, partial base and destination) from that
// range, then runs combine_pair_float4_kernel's fixed split order, float4 lane
// shape and plain store. That is the same sum order and the same transposed
// store combine_epilogue_float4_kernel<__half> gives each row on its own, so
// all three outputs are bitwise with the single-row combines.
__global__ void combine_triple_float4_kernel(
    const __half* partials0, const __half* partials1, const __half* partials2,
    float* dst0, float* dst1, float* dst2, int rows0, int rows1,
    int partial_stride, int splits0, int splits1) {
    cuda::chain_wait();
    __shared__ float tile[32][33];
    const int tiles0 = rows0 / 32;
    const int tiles1 = rows1 / 32;
    const int y = static_cast<int>(blockIdx.y);
    const bool first = y < tiles0;
    const bool second = !first && y < tiles0 + tiles1;
    const __half* partials =
        first ? partials0 : (second ? partials1 : partials2);
    float* dst = first ? dst0 : (second ? dst1 : dst2);
    const int rows = first ? rows0 : rows1;
    const int splits = first ? splits0 : splits1;
    const int row_tile = first ? y : (second ? y - tiles0 : y - tiles0 - tiles1);
    const int sx = blockIdx.x * 32 + threadIdx.x * 4;
    const int sy = row_tile * 32 + threadIdx.y;
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int split = 0; split < splits; ++split) {
        const float4 part = load_partial4(
            partials,
            (static_cast<long>(split) * rows + sy) * partial_stride + sx);
        value.x += part.x;
        value.y += part.y;
        value.z += part.z;
        value.w += part.w;
    }
    tile[threadIdx.y][threadIdx.x * 4 + 0] = value.x;
    tile[threadIdx.y][threadIdx.x * 4 + 1] = value.y;
    tile[threadIdx.y][threadIdx.x * 4 + 2] = value.z;
    tile[threadIdx.y][threadIdx.x * 4 + 3] = value.w;
    __syncthreads();
    const int token = blockIdx.x * 32 + threadIdx.y;
    const int out = row_tile * 32 + threadIdx.x * 4;
    const long index = static_cast<long>(token) * rows + out;
    *reinterpret_cast<float4*>(dst + index) =
        make_float4(tile[threadIdx.x * 4 + 0][threadIdx.y],
                    tile[threadIdx.x * 4 + 1][threadIdx.y],
                    tile[threadIdx.x * 4 + 2][threadIdx.y],
                    tile[threadIdx.x * 4 + 3][threadIdx.y]);
    cuda::chain_trigger();
}

// One scalar partial element, f32 or f16, converted exactly like the float4
// reader's __half22float2 path so the scalar combine stays bitwise with the
// float4 combine and with the f32-partials scalar kernel.
__device__ __forceinline__ float load_partial(const float* partials, long offset) {
    return partials[offset];
}

__device__ __forceinline__ float load_partial(const __half* partials,
                                              long offset) {
    return __half2float(partials[offset]);
}

// Split-K partials [splits, rows, cols] -> [cols, rows]: the sum goes in a
// fixed split order, so repeated calls are bitwise identical, and the transpose
// plus epilogue is the same store the unsplit path's transpose uses. `Partial`
// is float for f32 partials or __half for the f16-partials routes whose seq is
// not a multiple of 32 (the float4 combine handles the full 32x32 tiles).
template <typename Partial>
__global__ void combine_epilogue_kernel(const Partial* partials, float* dst,
                                        int rows, int cols, int partial_stride,
                                        int splits, cuda::EpilogueArgs epilogue) {
    __shared__ float tile[32][33];
    const int sx = blockIdx.x * 32 + threadIdx.x;
    const int sy = blockIdx.y * 32 + threadIdx.y;
    if (sx < cols && sy < rows) {
        float value = 0.0f;
        for (int split = 0; split < splits; ++split) {
            value += load_partial(
                partials,
                (static_cast<long>(split) * rows + sy) * partial_stride + sx);
        }
        tile[threadIdx.y][threadIdx.x] = value;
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

// Activation staging, shared by the Q4_0, Q4_1, Q5_K and fused paths. A live
// prepared q8 handle already holds this activation, so the tile is dequantized
// from the workspace; without one the f32 input is rounded and written in a
// single pass, which drops the workspace write and read-back and one launch.
// Split arms pass pad_to_split so the activation tile is always 128 rows.
void stage_activation(const float* x, int seq, int in_dim, bool pad_to_split,
                      const cuda::Q4Activation* prepared) {
    const long valid = static_cast<long>(seq) * in_dim;
    const long elements =
        static_cast<long>(pad_to_split ? kSplitSeq : seq) * in_dim;
    constexpr int kThreads = 256;
    const long chunks = (elements + 7) / 8;
    const long blocks = (chunks + kThreads - 1) / kThreads;
    if (prepared == nullptr) {
        f32_to_f16_kernel<<<blocks, kThreads>>>(
            x, static_cast<__half*>(workspace.act), elements, valid);
        return;
    }
    q8_to_f16_kernel<<<blocks, kThreads>>>(
        cuda::q8_workspace.values, cuda::q8_workspace.scales,
        static_cast<__half*>(workspace.act), elements, valid);
}

// Split partials -> y with the transpose and epilogue, shared by the split
// Q4_0 and Q5_K paths. `partials_f16` selects the f16-partials read path: full
// 32x32 tiles use the float4 combine, while partial chunks whose seq is not a
// multiple of 32 use the scalar combine_epilogue_kernel<__half>.
// `partial_stride` is the partial row stride: the padded 128-token tile for
// every route except the seq 32 N32 down tile, which stores 32 tokens per row.
void combine_to_output(int seq, int out_dim, int splits,
                       cuda::EpilogueArgs epilogue, float* y,
                       bool partials_f16 = false,
                       int partial_stride = kSplitSeq) {
    if (float4_epilogue_route(seq, out_dim, epilogue)) {
        const dim3 tgrid(seq / 32, out_dim / 32);
        // Chained: the combine starts into the split row's drain (its
        // chain_trigger fires once its partial stores are issued and this
        // kernel's chain_wait flushes them) and its own chain_trigger releases
        // the next chained row into its drain.
        if (partials_f16) {
            cuda::launch_chain(
                true, dim3(8, 32), combine_epilogue_float4_kernel<__half>, tgrid,
                static_cast<const __half*>(workspace.partials), y, out_dim, seq,
                partial_stride, splits, epilogue);
        } else {
            cuda::launch_chain(
                true, dim3(8, 32), combine_epilogue_float4_kernel<float>, tgrid,
                static_cast<const float*>(workspace.partials), y, out_dim, seq,
                partial_stride, splits, epilogue);
        }
    } else {
        const dim3 tgrid((seq + 31) / 32, (out_dim + 31) / 32);
        if (partials_f16) {
            combine_epilogue_kernel<__half><<<tgrid, dim3(32, 32)>>>(
                static_cast<const __half*>(workspace.partials), y, out_dim,
                seq, partial_stride, splits, epilogue);
        } else {
            combine_epilogue_kernel<float><<<tgrid, dim3(32, 32)>>>(
                static_cast<const float*>(workspace.partials), y, out_dim, seq,
                partial_stride, splits, epilogue);
        }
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

// The pipelined f16 GEMM keeps its two-stage arena in dynamic shared memory, so
// the launch has to opt into the 50207-byte pool once. If the attribute cannot
// be set the arm falls back to the serial split4 kernel.
bool f16_pipe_available() {
    static const bool ok = [] {
        return cudaFuncSetAttribute(
                   __choreo_device_f16_gemm_6144_split4_pipe,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   kF16PipeSharedBytes) == cudaSuccess;
    }();
    return ok;
}

bool f16_partials_pipe_available() {
    static const bool ok = [] {
        return cudaFuncSetAttribute(
                   __choreo_device_f16_gemm_6144_split4_f16p_pipe,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   kF16PipeSharedBytes) == cudaSuccess;
    }();
    return ok;
}

// The Q5_K row's in-shared decode kernel carries a 75776-byte pool of operand
// and packed-byte stages in dynamic shared memory, so its launch opts into the
// pool once. If the attribute cannot be set the arm keeps the staged f16 route.
bool q5k_pipe_available() {
    static const bool ok = [] {
        return cudaFuncSetAttribute(
                   __choreo_device_f16_gemm_6144_split4_q5k,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   kQ5KSharedBytes) == cudaSuccess;
    }();
    return ok;
}

// The Q5_K row's 32-token companion carries a 38912-byte pool of three 4 KB
// activation tiles, two weight tiles and the packed hq/ql stages in dynamic
// shared memory, so its launch opts into that pool once. If the attribute
// cannot be set, the seq 32 partial chunk falls back to the padded N128 kernel.
bool q5k_n32_pipe_available() {
    static const bool ok = [] {
        return cudaFuncSetAttribute(
                   __choreo_device_f16_gemm_6144_split4_q5k_n32,
                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                   kQ5KSharedBytes_n32) == cudaSuccess;
    }();
    return ok;
}

// The f16 tile a live prepared handle names, shared by the Q4_0 and Q4_1 down
// paths and the fused gate/up pair. A caller-owned tile is identified by
// `data` (the owner keeps it alive for the call, so the handle carries no
// generation); the arm-owned tile must carry the current arm generation plus
// this call's seq/in_dim, and its buffer must hold the tile. A dead or
// mismatched handle yields null and the call stages from x, so a stale tile is
// never consumed.
const f16* f16_activation_tile(const cuda::F16Activation* prepared_f16, int seq,
                               int in_dim) {
    if (prepared_f16 == nullptr || prepared_f16->seq != seq ||
        prepared_f16->in_dim != in_dim) {
        return nullptr;
    }
    if (prepared_f16->data != nullptr) {
        return static_cast<const f16*>(prepared_f16->data);
    }
    if (prepared_f16->generation == 0 ||
        prepared_f16->generation != workspace.swiglu_generation ||
        static_cast<std::size_t>(seq) * in_dim * sizeof(__half) >
            workspace.act_swiglu_capacity) {
        return nullptr;
    }
    return static_cast<const f16*>(workspace.act_swiglu);
}

// The f16 activation tile a routed GEMM reads: the live prepared tile when one
// resolves, otherwise the staging pass over x into the arm-owned tile. `pad`
// stages the whole split tile so a partial chunk's combine can read its first
// seq columns. The caller reserves the tile buffer before asking, since the
// staging pass writes the arm-owned one.
f16* activation_tile_or_stage(const float* x, int seq, int in_dim, bool pad,
                              const cuda::Q4Activation* prepared,
                              const cuda::F16Activation* prepared_f16) {
    const f16* ready = f16_activation_tile(prepared_f16, seq, in_dim);
    if (ready == nullptr) stage_activation(x, seq, in_dim, pad, prepared);
    return ready != nullptr ? const_cast<f16*>(ready)
                            : static_cast<f16*>(workspace.act);
}

// Q5_K shares the split-K geometry with the Q4_0 arm but not the weight path.
// At the full 128-token tile and at the seq 32 partial chunk with the float4
// combine the GEMM decodes the packed weights into its shared f16 A tile
// straight from the block headers, so the 63 MB f16 staging pass, the f16
// re-read and the per-call factor plane are gone; every other call (wider
// partial chunks, an epilogue outside the float4 combine, or a build whose
// kernel cannot take the dynamic-shared pool) stages the weights to f16 once
// per call and runs the plain f16 GEMM on them. The plan registers only the
// ssm_out shape (in_dim 6144, out_dim 5120, Residual) at the full tile and
// partial chunks up to it, so everything else stays on Default. A live
// prepared f16 tile (the gate-norm epilogue's fill) replaces the activation
// staging pass at the full tile and at the seq 32 partial chunk (which stages
// the unpadded 32-row tile otherwise); wider partial chunks stage the padded
// 128-row tile from the prepared q8 handle (or x).
cuda::Status linear_q5_k(const void* weight, const float* x, int seq, int out_dim,
                         int in_dim, cuda::EpilogueArgs epilogue, float* y,
                         const cuda::Q4Activation* prepared,
                         const cuda::F16Activation* prepared_f16) {
    constexpr int kSplits = 4;
    if (in_dim != 6144 || seq > kSplitSeq || out_dim % 64 != 0) {
        return cuda::Status::Unsupported;
    }
    if (!wgmma_device()) return cuda::Status::Unsupported;

    if (!reserve(workspace.act, workspace.act_capacity,
                 static_cast<std::size_t>(kSplitSeq) * in_dim * sizeof(__half)) ||
        !reserve(workspace.partials, workspace.partial_capacity,
                 static_cast<std::size_t>(kSplits) * out_dim * kSplitSeq *
                     sizeof(float))) {
        return cuda::Status::Error;
    }

    const int out_blocks = (out_dim + 63) / 64;
    const dim3 grid(out_blocks, 1, kSplits);
    // A supported route (full or partial seq) stores f16 partials and runs the
    // f16-partials pipe kernels when available; the serial f32 GEMM covers
    // shapes and epilogues outside that route.
    const bool want_f16p = f16_partials_route(seq, out_dim, epilogue);
    const bool q5k_n32 = want_f16p && seq == 32 && q5k_n32_pipe_available();

    // A caller-owned f16 tile may hold only its seq rows. The full tile and
    // the seq 32 partial chunk consume a live tile when present (the seq 32
    // chunk runs the unpadded 32-row activation, staging from the prepared q8
    // handle or x otherwise); wider partial chunks stage the padded 128-row
    // tile once from the prepared q8 handle (or x).
    const cuda::F16Activation* tile =
        seq == kSplitSeq ? prepared_f16 : nullptr;
    f16* act = q5k_n32
                   ? activation_tile_or_stage(x, seq, in_dim, false, prepared,
                                              prepared_f16)
                   : activation_tile_or_stage(x, seq, in_dim, true, prepared,
                                              tile);

    if (q5k_n32) {
        // The packed weights are read once by the N32 GEMM; the per-group
        // (d*scale, min_scale*min) factors come from each block's own header.
        // The chained launch starts into the gate-norm producer's drain and
        // releases the combine, which reads the 32-token partial rows.
        cuda::launch_chain(
            true, dim3(128), static_cast<std::size_t>(kQ5KSharedBytes_n32),
            __choreo_device_f16_gemm_6144_split4_q5k_n32, grid,
            static_cast<const unsigned char*>(weight), act,
            static_cast<__half*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(32));
        combine_to_output(seq, out_dim, kSplits, epilogue, y, true, 32);
        return cuda::finish_launch();
    }
    if (want_f16p && q5k_pipe_available()) {
        // The packed weights are read once by the GEMM; the per-group
        // (d*scale, min_scale*min) factors come from each block's own header.
        // The chained launch starts into the gate-norm producer's drain and
        // releases the combine.
        cuda::launch_chain(
            true, dim3(128), static_cast<std::size_t>(kQ5KSharedBytes),
            __choreo_device_f16_gemm_6144_split4_q5k, grid,
            static_cast<const unsigned char*>(weight), act,
            static_cast<__half*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(kSplitSeq));
        combine_to_output(seq, out_dim, kSplits, epilogue, y, true);
        return cuda::finish_launch();
    }

    if (!reserve(workspace.weights, workspace.weights_capacity,
                 static_cast<std::size_t>(out_dim) * in_dim * sizeof(__half))) {
        return cuda::Status::Error;
    }
    const long weight_elements = static_cast<long>(out_dim) * in_dim;
    constexpr int kThreads = 256;
    const long weight_chunks = (weight_elements + 7) / 8;
    q5_k_to_f16_kernel<<<(weight_chunks + kThreads - 1) / kThreads, kThreads>>>(
        static_cast<const std::uint8_t*>(weight),
        static_cast<__half*>(workspace.weights), weight_elements);

    const bool routed_f16p = want_f16p && f16_partials_pipe_available();
    if (routed_f16p) {
        __choreo_device_f16_gemm_6144_split4_f16p_pipe<<<grid, 128,
                                                        kF16PipeSharedBytes>>>(
            static_cast<f16*>(workspace.weights), act,
            static_cast<__half*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(kSplitSeq));
    } else if (seq == kSplitSeq && f16_pipe_available()) {
        // Full-tile ssm_out runs the pipelined two-stage f16 GEMM when the
        // f16-partials variant is unavailable; partial chunks keep the serial
        // split4 kernel here because they only pad the activation.
        __choreo_device_f16_gemm_6144_split4_pipe<<<grid, 128,
                                                   kF16PipeSharedBytes>>>(
            static_cast<f16*>(workspace.weights), act,
            static_cast<float*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(kSplitSeq));
    } else {
        __choreo_device_f16_gemm_6144_split4<<<grid, 128>>>(
            static_cast<f16*>(workspace.weights), act,
            static_cast<float*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(kSplitSeq));
    }
    combine_to_output(seq, out_dim, kSplits, epilogue, y, routed_f16p);
    return cuda::finish_launch();
}

// Q4_1 keeps the packed weights: its 20-byte block is the Q4_0 layout plus a
// per-block min, so the split kernel dequantizes in the fragment as d*q + m
// from two f16 views one word apart. The plan registers only the 8 Q4_1
// ffn_down blocks (in_dim 17408, out_dim 5120, Residual) at the full tile and
// partial chunks up to it; the seq 32 partial chunk runs the unpadded 32-token
// N32 artifact and stride-32 combine.
cuda::Status linear_q4_1(const void* weight, const float* x, int seq, int out_dim,
                         int in_dim, cuda::EpilogueArgs epilogue, float* y,
                         const cuda::Q4Activation* prepared,
                         const cuda::F16Activation* prepared_f16) {
    constexpr int kSplits = 4;
    if (in_dim != 17408 || seq > kSplitSeq || out_dim % 64 != 0) {
        return cuda::Status::Unsupported;
    }
    if (!wgmma_device()) return cuda::Status::Unsupported;

    // The Q4_1 down rows consume the fused pair's f16 swiglu tile exactly like
    // the Q4_0 path: a live handle replaces the staging pass.
    if (!reserve(workspace.act, workspace.act_capacity,
                 static_cast<std::size_t>(kSplitSeq) * in_dim * sizeof(__half)) ||
        !reserve(workspace.partials, workspace.partial_capacity,
                 static_cast<std::size_t>(kSplits) * out_dim * kSplitSeq *
                     sizeof(float))) {
        return cuda::Status::Error;
    }

    // The packed Q4_1 buffer is viewed as qs bytes and as the two f16 words of
    // each block: d at the block's first word, m at the next one.
    const int out_blocks = (out_dim + 63) / 64;
    const dim3 grid(out_blocks, 1, kSplits);
    auto* wq =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight));
    auto* wd = reinterpret_cast<f16*>(const_cast<void*>(weight));
    // The Q4_1 down row stores f16 partials on the supported full or partial
    // route when the f16-partials pipe kernel is available; other shapes and
    // epilogues keep the f32 split4 kernel.
    const bool f16_partials = f16_partials_route(seq, out_dim, epilogue);
    // The seq 32 partial chunk runs the 32-token N32 artifact unpadded; the
    // full tile and wider partial chunks keep the padded 128-token artifact.
    const bool down32 = f16_partials && seq == 32;
    f16* act =
        activation_tile_or_stage(x, seq, in_dim, !down32, prepared, prepared_f16);
    if (f16_partials) {
        // The Q4_1 down row consumes the same gate/up combine output, so it is
        // chained exactly like the Q4_0 row.
        if (down32) {
            cuda::launch_chain(
                true, dim3(128),
                __choreo_device_q4_1_wgmma_17408_split4_f16p_pipe_n32, grid, wq,
                wd, wd + 1, act, static_cast<__half*>(workspace.partials),
                static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
                static_cast<unsigned>(32));
        } else {
            cuda::launch_chain(
                true, dim3(128),
                __choreo_device_q4_1_wgmma_17408_split4_f16p_pipe, grid, wq, wd,
                wd + 1, act, static_cast<__half*>(workspace.partials),
                static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
                static_cast<unsigned>(kSplitSeq));
        }
    } else if (seq == kSplitSeq) {
        // Full-tile Q4_1 down runs the pipelined two-stage rotation; partial
        // chunks keep the serial split4 kernel (they only pad the activation).
        // The 320-block launch uses the bound the measured route chose (see
        // the artifact's provenance header).
        __choreo_device_q4_1_wgmma_17408_split4_pipe<<<grid, 128,
                                                      kPipeRingShared>>>(
            wq, wd, wd + 1, act,
            static_cast<float*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(kSplitSeq));
    } else {
        __choreo_device_q4_1_wgmma_17408_split4<<<grid, 128>>>(
            wq, wd, wd + 1, act,
            static_cast<float*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(kSplitSeq));
    }
    combine_to_output(seq, out_dim, kSplits, epilogue, y, f16_partials,
                      down32 ? 32 : kSplitSeq);
    return cuda::finish_launch();
}
}  // namespace

cuda::Status linear_arm(const void* weight, std::int32_t w_type, const float* x,
                         int seq, int out_dim, int in_dim,
                         cuda::EpilogueArgs epilogue, float* y,
                         const cuda::Q4Activation* prepared,
                         const cuda::F16Activation* prepared_f16) {
    if (!cuda::valid_linear_args(weight, x, y, seq, out_dim, in_dim)) {
        return cuda::Status::Error;
    }
    if (w_type == instinct::kernel::kTypeQ5_K) {
        return linear_q5_k(weight, x, seq, out_dim, in_dim, epilogue, y, prepared,
                           prepared_f16);
    }
    if (w_type == instinct::kernel::kTypeQ4_1) {
        return linear_q4_1(weight, x, seq, out_dim, in_dim, epilogue, y,
                            prepared, prepared_f16);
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

    // Split-K geometry: the arm's per-block cost is one serial K loop, so a
    // launch whose output blocks fit inside a wave leaves that loop on the
    // critical path for every block. Splitting K across output-block-sized
    // slices fills the machine; the combine pass reduces the fixed-order
    // partials. The split kernels assume exact 64-row tiles; partial chunks
    // stage a padded 128-token activation and the combine reads only their
    // first `seq` columns, except the seq 32 Q4_0 wide-5120, attention wo and
    // down routes which run unpadded 32-token N32 kernels and a 32-token
    // partial stride.
    const int out_blocks = (out_dim + 63) / 64;
    const bool wide_split = wide_5120_split(in_dim, seq, out_dim);
    const int splits =
        out_dim % 64 == 0 && (out_blocks < kSplitBlockLimit || wide_split)
            ? split_count(in_dim, out_blocks)
            : 0;
    if (!ensure_workspace(seq, out_dim, in_dim, splits)) {
        return cuda::Status::Error;
    }

    // The split rows whose store and combine dominate take f16 partials at the
    // full tile when the combine's float4 path applies: the 5120 rows (GDN z,
    // GDN wqkv and MLP gate/up, 2-way split), the 17408 Q4_0 down row (4-way)
    // and the attention wk/wv pair (8-way) store half the bytes and the combine
    // reads half. The wq row, the Q4_1 split4 row and the other split rows keep
    // f32 partials, and an epilogue outside the float4 combine keeps the
    // matching f32 kernel.
    const bool f16_partials =
        f16_partials_route(seq, out_dim, epilogue) &&
        ((splits == 2 && in_dim == 5120) || (splits == 4 && in_dim == 17408) ||
         (splits == 4 && in_dim == 6144) || (splits == 8 && in_dim == 5120));

    // The seq 32 partial chunks of the wide 5120 split-2 rows, the attention
    // wo row and the Q4_0 down row run the 32-token N32 artifacts unpadded and
    // write 32-token partial rows; the full tile and wider partial chunks keep
    // the padded 128-token artifacts.
    const bool wide32 = f16_partials && splits == 2 && in_dim == 5120 &&
                        seq == 32;
    const bool wo32 = f16_partials && splits == 4 && in_dim == 6144 &&
                      seq == 32;
    const bool down32 = f16_partials && splits == 4 && in_dim == 17408 &&
                        seq == 32;
    f16* act;
    if (wide32) {
        // The 32-token WGMMA tile consumes the unpadded activation rows; stage
        // them once from the prepared q8 handle (or x) into workspace.act.
        stage_activation(x, seq, in_dim, false, prepared);
        act = static_cast<f16*>(workspace.act);
    } else {
        act = activation_tile_or_stage(x, seq, in_dim,
                                       splits > 0 && !down32 && !wo32, prepared,
                                       prepared_f16);
    }

    // The packed Q4_0 buffer is viewed as qs bytes and as f16 scale words; both
    // views alias the same model weight storage.
    const dim3 grid((out_dim + 63) / 64, (seq + 127) / 128);
    auto* wq =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight));
    auto* wd = reinterpret_cast<f16*>(const_cast<void*>(weight));
    if (splits > 0) {
        const dim3 sgrid(out_blocks, 1, splits);
        if (splits == 8) {
            // The wk/wv pair takes the pipelined f16-partials split8 when the
            // combine's float4 path applies; partial chunks keep the serial
            // split8 kernel (they only pad the activation).
            if (f16_partials) {
                cuda::launch_chain(
                    true, dim3(128),
                    static_cast<std::size_t>(kPipeRingShared),
                    __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe, sgrid, wq,
                    wd, act, static_cast<__half*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim),
                    static_cast<unsigned>(kSplitSeq), nullptr, nullptr);
            } else {
                __choreo_device_q4_0_wgmma_5120_split8<<<sgrid, 128>>>(
                    wq, wd, act,
                    static_cast<float*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim),
                    static_cast<unsigned>(kSplitSeq));
            }
        } else if (in_dim == 5120) {
            // The z row is 96 output blocks x 2 splits = 192 blocks, the wide
            // wqkv row 160 x 2 = 320 and gate/up 272 x 2 = 544; all three take
            // the three-block-bound f16-partials artifact. The seq 32 partial
            // chunk runs the 32-token N32 artifact over the unpadded activation;
            // wider partial chunks and the full tile keep the padded N128
            // artifact, and routes without f16 partials keep their serial
            // kernel (the serial split2 on z, the unsplit pipe on the wide
            // rows, whose split route needs the full tile).
            if (splits == 2) {
                if (f16_partials) {
                    if (wide32) {
                        cuda::launch_chain(
                            true, dim3(128),
                            __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe_n32,
                            sgrid, wq, wd, act,
                            static_cast<__half*>(workspace.partials),
                            static_cast<unsigned>(in_dim),
                            static_cast<unsigned>(out_dim),
                            static_cast<unsigned>(32), nullptr, nullptr);
                    } else {
                        __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe<<<
                            sgrid, 128, kPipeRingShared>>>(
                            wq, wd, act,
                            static_cast<__half*>(workspace.partials),
                            static_cast<unsigned>(in_dim),
                            static_cast<unsigned>(out_dim),
                            static_cast<unsigned>(kSplitSeq));
                    }
                } else if (wide_5120_split(in_dim, seq, out_dim)) {
                    __choreo_device_q4_0_wgmma_5120_split2_b3<<<
                        sgrid, 128, kPipeRingShared>>>(
                        wq, wd, act,
                        static_cast<float*>(workspace.partials),
                        static_cast<unsigned>(in_dim),
                        static_cast<unsigned>(out_dim),
                        static_cast<unsigned>(kSplitSeq));
                } else if (seq == kSplitSeq) {
                    __choreo_device_q4_0_wgmma_5120_split2_pipe<<<
                        sgrid, 128, kPipeRingShared>>>(
                        wq, wd, act,
                        static_cast<float*>(workspace.partials),
                        static_cast<unsigned>(in_dim),
                        static_cast<unsigned>(out_dim),
                        static_cast<unsigned>(kSplitSeq));
                } else {
                    __choreo_device_q4_0_wgmma_5120_split2<<<sgrid, 128>>>(
                        wq, wd, act,
                        static_cast<float*>(workspace.partials),
                        static_cast<unsigned>(in_dim),
                        static_cast<unsigned>(out_dim),
                        static_cast<unsigned>(kSplitSeq));
                }
            } else if (seq == kSplitSeq) {
                __choreo_device_q4_0_wgmma_5120_split4_pipe<<<
                    sgrid, 128, kPipeRingShared>>>(
                    wq, wd, act,
                    static_cast<float*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim),
                    static_cast<unsigned>(kSplitSeq));
            } else {
                __choreo_device_q4_0_wgmma_5120_split4<<<sgrid, 128>>>(
                    wq, wd, act,
                    static_cast<float*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim),
                    static_cast<unsigned>(kSplitSeq));
            }
        } else if (in_dim == 6144) {
            // The attention wo row is 80 output blocks x 4 splits = 320
            // blocks: the three-block bound keeps it in one wave. The seq 32
            // partial chunk runs the 32-token N32 artifact over the unpadded
            // activation; wider partial chunks and the full tile keep the
            // padded N128 f16-partials artifact when the combine's float4 path
            // applies, and the remaining partial chunks keep the serial split4
            // kernel. Its launch is chained: it starts into the attention
            // combine's drain and releases the epilogue combine.
            if (f16_partials) {
                if (wo32) {
                    cuda::launch_chain(
                        true, dim3(128),
                        __choreo_device_q4_0_wgmma_6144_split4_f16p_pipe_n32,
                        sgrid, wq, wd, act,
                        static_cast<__half*>(workspace.partials),
                        static_cast<unsigned>(in_dim),
                        static_cast<unsigned>(out_dim),
                        static_cast<unsigned>(32));
                } else {
                    cuda::launch_chain(
                        true, dim3(128),
                        static_cast<std::size_t>(kPipeRingShared),
                        __choreo_device_q4_0_wgmma_6144_split4_f16p_pipe, sgrid,
                        wq, wd, act, static_cast<__half*>(workspace.partials),
                        static_cast<unsigned>(in_dim),
                        static_cast<unsigned>(out_dim),
                        static_cast<unsigned>(kSplitSeq));
                }
            } else if (seq == kSplitSeq) {
                __choreo_device_q4_0_wgmma_6144_split4_pipe<<<
                    sgrid, 128, kPipeRingShared>>>(
                    wq, wd, act,
                    static_cast<float*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim),
                    static_cast<unsigned>(kSplitSeq));
            } else {
                __choreo_device_q4_0_wgmma_6144_split4<<<sgrid, 128>>>(
                    wq, wd, act,
                    static_cast<float*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim),
                    static_cast<unsigned>(kSplitSeq));
            }
        } else if (in_dim == 17408 && (seq == kSplitSeq || f16_partials)) {
            // The 4-way split down row is 80 output blocks per split (320
            // total). The pipelined kernel carries the measured launch bound
            // (see the artifact's provenance header) and, when the f16-partials
            // route applies, the f16-partials variant for full and partial
            // tiles alike (the activation tile is padded with zero rows past
            // seq and the combine reads only the first seq columns). The seq 32
            // partial chunk instead runs the unpadded 32-token N32 artifact and
            // combines with its 32-token partial stride.
            if (down32) {
                // The down row consumes the gate/up combine's output, so its
                // launch is chained: it starts into the combine's drain and its
                // own trigger releases the next chained row.
                cuda::launch_chain(
                    true, dim3(128),
                    __choreo_device_q4_0_wgmma_17408_split4_f16p_pipe_n32, sgrid,
                    wq, wd, act, static_cast<__half*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim), static_cast<unsigned>(32));
            } else if (f16_partials) {
                // The down row consumes the gate/up combine's output, so its
                // launch is chained: it starts into the combine's drain and its
                // own trigger releases the next chained row.
                cuda::launch_chain(
                    true, dim3(128),
                    __choreo_device_q4_0_wgmma_17408_split4_f16p_pipe, sgrid, wq,
                    wd, act, static_cast<__half*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim),
                    static_cast<unsigned>(kSplitSeq));
            } else {
                __choreo_device_q4_0_wgmma_17408_split4_pipe<<<
                    sgrid, 128, kPipeRingShared>>>(
                    wq, wd, act,
                    static_cast<float*>(workspace.partials),
                    static_cast<unsigned>(in_dim),
                    static_cast<unsigned>(out_dim),
                    static_cast<unsigned>(kSplitSeq));
            }
        } else {
            __choreo_device_q4_0_wgmma_17408_split4<<<sgrid, 128>>>(
                wq, wd, act,
                static_cast<float*>(workspace.partials),
                static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
                static_cast<unsigned>(kSplitSeq));
        }
        combine_to_output(seq, out_dim, splits, epilogue, y, f16_partials,
                          (down32 || wide32 || wo32) ? 32 : kSplitSeq);
        return cuda::finish_launch();
    }
    if (in_dim == 5120) {
        // The pipelined kernel pays for its two-stage rotation in registers, so
        // it only wins on the full 128-token tile with at least a full wave of
        // output blocks (the 272-block gate/up rows and the 192-block wq row).
        // Narrow and partial routes keep the serial kernel.
        if (seq == kSplitSeq && out_dim % 64 == 0 &&
            out_blocks >= kSplitBlockLimit) {
            // The wq row's pipe stores the transposed output itself, so its
            // [out_dim, tokens] intermediate and the transpose pass below are
            // gone on that route.
            const bool folded =
                folded_store_route(seq, out_dim, in_dim, epilogue);
            // The kernel indexes one future_ring slot per warp of its
            // 128-thread block; test_croqtile_pipe asserts both this pool size
            // and the source-level ring repair.
            __choreo_device_q4_0_wgmma_5120_pipe<<<grid, 128,
                                                   kPipeRingShared>>>(
                wq, wd, act, folded ? y : static_cast<float*>(workspace.out),
                static_cast<unsigned>(in_dim),
                static_cast<unsigned>(out_dim), static_cast<unsigned>(seq),
                folded);
            if (folded) return cuda::finish_launch();
        } else {
            __choreo_device_q4_0_wgmma_5120<<<grid, 128>>>(
                wq, wd, act,
                static_cast<float*>(workspace.out),
                static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
                static_cast<unsigned>(seq));
        }
    } else if (in_dim == 6144) {
        __choreo_device_q4_0_wgmma_6144<<<grid, 128>>>(
            wq, wd, act,
            static_cast<float*>(workspace.out), static_cast<unsigned>(in_dim),
            static_cast<unsigned>(out_dim), static_cast<unsigned>(seq));
    } else {
        __choreo_device_q4_0_wgmma_17408<<<grid, 128>>>(
            wq, wd, act,
            static_cast<float*>(workspace.out), static_cast<unsigned>(in_dim),
            static_cast<unsigned>(out_dim), static_cast<unsigned>(seq));
    }

    // Full 32x32 tiles with the routed elementwise epilogues take the float4
    // transpose; partial chunks (shared-end rows) and unrouted kinds keep the
    // scalar kernel.
    if (float4_epilogue_route(seq, out_dim, epilogue)) {
        const dim3 tgrid(seq / 32, out_dim / 32);
        transpose_epilogue_float4_kernel<<<tgrid, dim3(8, 32)>>>(
            static_cast<const float*>(workspace.out), y, out_dim, seq,
            epilogue);
    } else {
        const dim3 tgrid((seq + 31) / 32, (out_dim + 31) / 32);
        transpose_epilogue_kernel<<<tgrid, dim3(32, 32)>>>(
            static_cast<const float*>(workspace.out), y, out_dim, seq,
            epilogue);
    }
    return cuda::finish_launch();
}

cuda::Status linear_gate_up(const void* gate_weight, const void* up_weight,
                            std::int32_t gate_type, std::int32_t up_type,
                            const float* x, int seq, int out_dim, int in_dim,
                            float* gate_y, float* up_y,
                            const cuda::Q4Activation* prepared,
                            cuda::F16Activation* swiglu, bool skip_up,
                            const cuda::F16Activation* prepared_f16) {
    if (gate_weight == nullptr || up_weight == nullptr || x == nullptr ||
        up_y == nullptr || seq <= 0 || out_dim <= 0 || in_dim <= 0) {
        return cuda::Status::Error;
    }
    // The fused route is the plan's gate/up shape: Q4_0 weights, 17408x5120
    // at the 128-token tile or any 32-multiple partial prefill chunk. The
    // 32-token partial chunk runs its dedicated N=32 WGMMA artifact over the
    // live caller-owned f16 tile or 32 staged activation rows; wider partial
    // chunks and the full tile keep the N=128 artifact over the padded 128-row
    // activation, and the paired combine reads only the first seq token tiles
    // in both cases. Anything else stays with the caller's two calls.
    if (gate_type != instinct::kernel::kTypeQ4_0 ||
        up_type != instinct::kernel::kTypeQ4_0) {
        return cuda::Status::Unsupported;
    }
    if (seq <= 0 || seq > kSplitSeq || seq % 32 != 0 || in_dim != 5120 ||
        out_dim != 17408) {
        return cuda::Status::Unsupported;
    }
    if (!wgmma_device()) return cuda::Status::Unsupported;

    constexpr int kSplits = 2;
    const std::size_t partial_bytes = static_cast<std::size_t>(kSplits) *
                                      out_dim * kSplitSeq * sizeof(float);
    const std::size_t swiglu_bytes = swiglu != nullptr
                                         ? static_cast<std::size_t>(kSplitSeq) *
                                               out_dim * sizeof(__half)
                                         : 0;
    if (!reserve(workspace.act, workspace.act_capacity,
                 static_cast<std::size_t>(kSplitSeq) * in_dim *
                     sizeof(__half)) ||
        !reserve(workspace.partials, workspace.partial_capacity,
                 partial_bytes) ||
        !reserve(workspace.partials_up, workspace.partial_up_capacity,
                 partial_bytes) ||
        (swiglu != nullptr &&
         !reserve(workspace.act_swiglu, workspace.act_swiglu_capacity,
                  swiglu_bytes))) {
        return cuda::Status::Error;
    }

    // gate and up share the prepared activation: consume the caller-owned f16
    // tile when one is live at the full tile or the seq 32 partial chunk,
    // otherwise stage once into the padded 128-row tile (a wider partial
    // chunk's f16 tile may hold only its seq rows), and run both bounded 2-way
    // f16-partials kernels in one packed grid before the paired combine. The
    // grid's y dimension selects the matrix
    // (weight view and partials), so the 272 output blocks x 2 splits of both
    // matrices form a single 1088-block launch instead of two 544-block ones
    // that each end in a half-empty wave; the token block stays 0, which is
    // what each single-matrix launch passes. The single-row path would stage
    // the same tile twice and would read f32 partials; both sets here are f16,
    // so the kernels write half the bytes and the combine reads half.
    f16* act;
    if (seq == 32) {
        // The 32-token WGMMA tile consumes the unpadded activation rows; consume
        // a live caller-owned f16 tile when present, else stage them once from
        // the prepared q8 handle (or x) into workspace.act.
        act = activation_tile_or_stage(x, seq, in_dim, false, prepared,
                                       prepared_f16);
    } else {
        const cuda::F16Activation* tile =
            seq == kSplitSeq ? prepared_f16 : nullptr;
        act = activation_tile_or_stage(x, seq, in_dim, true, prepared, tile);
    }
    const int out_blocks = (out_dim + 63) / 64;
    const dim3 sgrid(out_blocks, 2, kSplits);
    auto* gate_wq =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(gate_weight));
    auto* gate_wd = reinterpret_cast<f16*>(const_cast<void*>(gate_weight));
    auto* up_wq =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(up_weight));
    // The fused gate/up grid is 1,088 blocks over 456 resident slots, so its
    // last wave runs 2.39 waves in and at partial occupancy, and the trace shows
    // it overlaps no successor at all across all 16,384 instances. Chaining it
    // lets the next kernel start into that drain; the artifact's chain_wait
    // keeps the result exact (it still blocks until every prerequisite grid has
    // flushed) and its chain_trigger only decides when the successor may begin.
    if (seq == 32) {
        cuda::launch_chain(
            true, dim3(128),
            __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe_n32, sgrid,
            gate_wq, gate_wd, act, static_cast<__half*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(32), up_wq,
            static_cast<__half*>(workspace.partials_up));
    } else {
        cuda::launch_chain(
            true, dim3(128), __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe,
            sgrid, gate_wq, gate_wd, act,
            static_cast<__half*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim),
            static_cast<unsigned>(kSplitSeq), up_wq,
            static_cast<__half*>(workspace.partials_up));
    }
    const int partial_stride = seq == 32 ? 32 : kSplitSeq;
    const dim3 tgrid(seq / 32, out_dim / 32);
    // The f32 up store is dropped only when the caller resolved that the down
    // row will consume the f16 tile instead (skip_up); the handle has to be
    // filled for that, so the two conditions travel together.
    const bool skip_f32_up = skip_up && swiglu != nullptr;
    cuda::launch_chain(
        true, dim3(8, 32), combine_gate_up_float4_kernel<__half>, tgrid,
        static_cast<const __half*>(workspace.partials),
        static_cast<const __half*>(workspace.partials_up), gate_y,
        skip_f32_up ? nullptr : up_y,
        swiglu != nullptr ? static_cast<__half*>(workspace.act_swiglu) : nullptr,
        out_dim, partial_stride, kSplits, seq < kSplitSeq);
    const cuda::Status status = cuda::finish_launch();
    if (status == cuda::Status::Ok && swiglu != nullptr) {
        // The f16 tile is live for the next linear_residual on this thread; a
        // newer fill (or any other arm call that does not touch the tile)
        // cannot match this generation.
        ++workspace.swiglu_generation;
        *swiglu = cuda::F16Activation{seq, out_dim,
                                      workspace.swiglu_generation};
    }
    return status;
}

cuda::Status linear_pair(const void* weight0, const void* weight1,
                         std::int32_t type0, std::int32_t type1,
                         const float* x, int seq, int out_dim, int in_dim,
                         float* y0, float* y1,
                         const cuda::Q4Activation* prepared,
                         const cuda::F16Activation* prepared_f16) {
    if (weight0 == nullptr || weight1 == nullptr || x == nullptr ||
        y0 == nullptr || y1 == nullptr || seq <= 0 || out_dim <= 0 ||
        in_dim <= 0) {
        return cuda::Status::Error;
    }
    // The fused route is the plan's exact wk/wv shape: Q4_0 weights,
    // 1024x5120 at the 128-token tile, where both rows run the pipelined
    // 8-way split with f16 partials. Anything else stays with the caller's two
    // calls.
    if (type0 != instinct::kernel::kTypeQ4_0 ||
        type1 != instinct::kernel::kTypeQ4_0) {
        return cuda::Status::Unsupported;
    }
    if (seq != kSplitSeq || in_dim != 5120 || out_dim != 1024) {
        return cuda::Status::Unsupported;
    }
    if (!wgmma_device()) return cuda::Status::Unsupported;

    constexpr int kSplits = 8;
    const std::size_t partial_bytes = static_cast<std::size_t>(kSplits) *
                                      out_dim * kSplitSeq * sizeof(__half);
    if (!reserve(workspace.act, workspace.act_capacity,
                 static_cast<std::size_t>(kSplitSeq) * in_dim *
                     sizeof(__half)) ||
        !reserve(workspace.partials, workspace.partial_capacity,
                 partial_bytes) ||
        !reserve(workspace.partials_up, workspace.partial_up_capacity,
                 partial_bytes)) {
        return cuda::Status::Error;
    }

    // Both matrices share the prepared activation: consume the caller-owned f16
    // tile when one is live, otherwise stage once, and run the packed split8
    // f16-partials grid before the paired combine. The grid's y dimension
    // selects the matrix (weight view, scale view and partials), so the 16
    // output blocks x 8 splits of both matrices form a single 256-block launch
    // instead of two 128-block ones, each of which closed in a half-empty wave.
    // The single-row path would stage the same tile twice and run two combines.
    f16* act =
        activation_tile_or_stage(x, seq, in_dim, true, prepared, prepared_f16);
    const int out_blocks = (out_dim + 63) / 64;
    const dim3 sgrid(out_blocks, 2, kSplits);
    auto* wq0 =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight0));
    auto* wd0 = reinterpret_cast<f16*>(const_cast<void*>(weight0));
    auto* wq1 =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight1));
    cuda::launch_chain(
        true, dim3(128), static_cast<std::size_t>(kPipeRingShared),
        __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe, sgrid, wq0, wd0, act,
        static_cast<__half*>(workspace.partials), static_cast<unsigned>(in_dim),
        static_cast<unsigned>(out_dim), static_cast<unsigned>(kSplitSeq), wq1,
        static_cast<__half*>(workspace.partials_up));
    const dim3 tgrid(seq / 32, out_dim / 32);
    cuda::launch_chain(
        true, dim3(8, 32), combine_pair_float4_kernel, tgrid,
        static_cast<const __half*>(workspace.partials),
        static_cast<const __half*>(workspace.partials_up), y0, y1, out_dim,
        kSplitSeq, kSplits);
    return cuda::finish_launch();
}

cuda::Status linear_pair_varying(const void* weight0, const void* weight1,
                                 std::int32_t type0, std::int32_t type1,
                                 const float* x, int seq, int out_dim0,
                                 int out_dim1, int in_dim, float* y0, float* y1,
                                 const cuda::Q4Activation* prepared,
                                 const cuda::F16Activation* prepared_f16,
                                 const NarrowPairLeg* narrow_leg,
                                 bool* narrow_launched) {
    if (weight0 == nullptr || weight1 == nullptr || x == nullptr ||
        y0 == nullptr || y1 == nullptr || seq <= 0 || out_dim0 <= 0 ||
        out_dim1 <= 0 || in_dim <= 0) {
        return cuda::Status::Error;
    }
    // The fused route is the plan's GDN wqkv/z pair: Q4_0 weights, 10240x5120
    // and 6144x5120 at the 128-token tile or any 32-multiple partial prefill
    // chunk up to it, where both rows run the bounded 2-way split with f16
    // partials. The 32-token chunk uses the dedicated N=32 artifact over the
    // unpadded 32-row activation; wider chunks and the full tile keep the N=128
    // artifact over the padded 128-row activation. Anything else stays with
    // the caller's two calls.
    if (type0 != instinct::kernel::kTypeQ4_0 ||
        type1 != instinct::kernel::kTypeQ4_0) {
        return cuda::Status::Unsupported;
    }
    if (seq <= 0 || seq > kSplitSeq || seq % 32 != 0 || in_dim != 5120 ||
        out_dim0 != 10240 || out_dim1 != 6144) {
        return cuda::Status::Unsupported;
    }
    if (!wgmma_device()) return cuda::Status::Unsupported;
    OverlayStream& overlay = overlay_stream();
    if (overlay.stream == nullptr) return cuda::Status::Unsupported;

    constexpr int kSplits = 2;
    const std::size_t partial0_bytes = static_cast<std::size_t>(kSplits) *
                                       out_dim0 * kSplitSeq * sizeof(__half);
    const std::size_t partial1_bytes = static_cast<std::size_t>(kSplits) *
                                       out_dim1 * kSplitSeq * sizeof(__half);
    if (!reserve(workspace.act, workspace.act_capacity,
                 static_cast<std::size_t>(kSplitSeq) * in_dim *
                     sizeof(__half)) ||
        !reserve(workspace.partials, workspace.partial_capacity,
                 partial0_bytes) ||
        !reserve(workspace.partials_up, workspace.partial_up_capacity,
                 partial1_bytes)) {
        return cuda::Status::Error;
    }

    // Both matrices share the prepared activation: consume the caller-owned f16
    // tile when one is live, otherwise stage once, and run the two bounded
    // 2-way f16-partials kernels into separate partial sets before one paired
    // combine over both heights. The two single-row calls would stage the same
    // tile twice and run two combines. z's 192 blocks fill 1.45 of the 3 block
    // slots per SM while wqkv's 320 blocks fill 2.42, so z runs on the overlay
    // stream under wqkv on the default stream; the combine waits for z's event,
    // which also keeps its partial buffer alive until the combine has read it.
    // z's wider grid outlives wqkv's by ~49 us at the deployed shape, so the
    // optional narrow leg (beta/alpha, independent of both rows) runs on the
    // default stream between wqkv and that wait and fills z's tail instead of
    // following the combine.
    const bool partial32 = seq == 32;
    f16* act = partial32
                   ? activation_tile_or_stage(x, seq, in_dim, false, prepared,
                                              prepared_f16)
                   : activation_tile_or_stage(x, seq, in_dim, true, prepared,
                                              prepared_f16);
    auto* wq0 =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight0));
    auto* wd0 = reinterpret_cast<f16*>(const_cast<void*>(weight0));
    auto* wq1 =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight1));
    auto* wd1 = reinterpret_cast<f16*>(const_cast<void*>(weight1));
    const dim3 sgrid0((out_dim0 + 63) / 64, 1, kSplits);
    const dim3 sgrid1((out_dim1 + 63) / 64, 1, kSplits);
    if (cudaEventRecord(overlay.tile_ready, nullptr) != cudaSuccess ||
        cudaStreamWaitEvent(overlay.stream, overlay.tile_ready) != cudaSuccess) {
        return cuda::Status::Error;
    }
    if (partial32) {
        __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe_n32<<<
            sgrid1, 128, 0, overlay.stream>>>(
            wq1, wd1, act, static_cast<__half*>(workspace.partials_up),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim1),
            static_cast<unsigned>(32));
    } else {
        __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe<<<sgrid1, 128,
                                                              kPipeRingShared,
                                                              overlay.stream>>>(
            wq1, wd1, act, static_cast<__half*>(workspace.partials_up),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim1),
            static_cast<unsigned>(kSplitSeq));
    }
    if (cudaEventRecord(overlay.pair_done, overlay.stream) != cudaSuccess) {
        return cuda::Status::Error;
    }
    if (partial32) {
        __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe_n32<<<
            sgrid0, 128>>>(
            wq0, wd0, act, static_cast<__half*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim0),
            static_cast<unsigned>(32));
    } else {
        __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe<<<
            sgrid0, 128, kPipeRingShared>>>(
            wq0, wd0, act,
            static_cast<__half*>(workspace.partials),
            static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim0),
            static_cast<unsigned>(kSplitSeq));
    }
    if (narrow_leg != nullptr) {
        // The narrow pair reads the same f32 activation with its own F32
        // weights and only the scan consumes its outputs, so it runs here
        // instead of after the combined store; the caller only opts in when
        // the narrow entry takes its single-launch route, and skips its own
        // launch when this one ran.
        const cuda::Status narrow = cuda::linear_sigmoid_softplus_pair(
            narrow_leg->sigmoid_weight, narrow_leg->softplus_weight,
            narrow_leg->type, x, seq, narrow_leg->out_dim, in_dim,
            narrow_leg->bias, narrow_leg->scale, narrow_leg->sigmoid_y,
            narrow_leg->softplus_y, prepared);
        if (narrow != cuda::Status::Ok) return narrow;
        if (narrow_launched != nullptr) *narrow_launched = true;
    }
    if (cudaStreamWaitEvent(nullptr, overlay.pair_done) != cudaSuccess) {
        return cuda::Status::Error;
    }
    const dim3 tgrid(seq / 32, (out_dim0 + out_dim1) / 32);
    const int partial_stride = partial32 ? 32 : kSplitSeq;
    cuda::launch_chain(
        true, dim3(8, 32), combine_pair_varying_float4_kernel, tgrid,
        static_cast<const __half*>(workspace.partials),
        static_cast<const __half*>(workspace.partials_up), y0, y1, out_dim0,
        out_dim1, partial_stride, kSplits);
    return cuda::finish_launch();
}

cuda::Status linear_triple(const void* weight0, const void* weight1,
                           const void* weight2, std::int32_t type0,
                           std::int32_t type1, std::int32_t type2, int seq,
                           int out_dim0, int out_dim1, int out_dim2, int in_dim,
                           float* y0, float* y1, float* y2,
                           const cuda::F16Activation* prepared_f16) {
    if (weight0 == nullptr || weight1 == nullptr || weight2 == nullptr ||
        y0 == nullptr || y1 == nullptr || y2 == nullptr || seq <= 0 ||
        out_dim0 <= 0 || out_dim1 <= 0 || out_dim2 <= 0 || in_dim <= 0) {
        return cuda::Status::Error;
    }
    // The fused route is the plan's exact attention prologue: Q4_0 weights,
    // 12288/1024/1024 x 5120 at the 128-token tile, with the pre-norm's
    // caller-owned f16 tile live. Anything else stays with the caller's wq
    // call plus the wk/wv pair.
    if (type0 != instinct::kernel::kTypeQ4_0 ||
        type1 != instinct::kernel::kTypeQ4_0 ||
        type2 != instinct::kernel::kTypeQ4_0) {
        return cuda::Status::Unsupported;
    }
    if (seq != kSplitSeq || in_dim != 5120 || out_dim0 != 12288 ||
        out_dim1 != 1024 || out_dim2 != 1024) {
        return cuda::Status::Unsupported;
    }
    if (!wgmma_device()) return cuda::Status::Unsupported;
    const f16* tile = f16_activation_tile(prepared_f16, seq, in_dim);
    if (tile == nullptr) return cuda::Status::Unsupported;
    OverlayStream& overlay = overlay_stream();
    if (overlay.stream == nullptr) return cuda::Status::Unsupported;

    // The wq row takes the 2-way split f16-partials artifact (192 output blocks
    // -> 384, filling the prologue window), so it needs its own partial set; the
    // pair keeps its two split8 f16 partial sets. The activation is the caller's
    // tile, so nothing here stages one.
    constexpr int kWqSplits = 2;
    constexpr int kSplits = 8;
    const std::size_t partial_bytes = static_cast<std::size_t>(kSplits) *
                                      out_dim1 * kSplitSeq * sizeof(__half);
    const std::size_t wq_partial_bytes = static_cast<std::size_t>(kWqSplits) *
                                         out_dim0 * kSplitSeq * sizeof(__half);
    if (!reserve(workspace.partials, workspace.partial_capacity,
                 partial_bytes) ||
        !reserve(workspace.partials_up, workspace.partial_up_capacity,
                 partial_bytes) ||
        !reserve(workspace.partials_wq, workspace.partial_wq_capacity,
                 wq_partial_bytes)) {
        return cuda::Status::Error;
    }

    auto* wq0 =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight0));
    auto* wd0 = reinterpret_cast<f16*>(const_cast<void*>(weight0));
    auto* wq1 =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight1));
    auto* wd1 = reinterpret_cast<f16*>(const_cast<void*>(weight1));
    auto* wq2 =
        const_cast<unsigned char*>(static_cast<const unsigned char*>(weight2));
    f16* act = const_cast<f16*>(tile);

    // The pair only needs the activation tile, so it starts on the overlay
    // stream once the tile's producer (a pre-norm launch on the default
    // stream) is done. wq runs on the default stream underneath the pair's
    // single 256-block packed grid; the combine waits for the pair's event,
    // which also keeps the partial buffers alive until it has read them.
    if (cudaEventRecord(overlay.tile_ready, nullptr) != cudaSuccess ||
        cudaStreamWaitEvent(overlay.stream, overlay.tile_ready) != cudaSuccess) {
        return cuda::Status::Error;
    }
    const dim3 pair_grid((out_dim1 + 63) / 64, 2, kSplits);
    cuda::launch_chain(
        true, overlay.stream, dim3(128),
        static_cast<std::size_t>(kPipeRingShared),
        __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe, pair_grid, wq1, wd1,
        act, static_cast<__half*>(workspace.partials),
        static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim1),
        static_cast<unsigned>(kSplitSeq), wq2,
        static_cast<__half*>(workspace.partials_up));
    if (cudaEventRecord(overlay.pair_done, overlay.stream) != cudaSuccess) {
        return cuda::Status::Error;
    }
    // The wq row is now the 2-way split f16-partials artifact: 384 blocks, one
    // of which co-resides with one pair block per SM. It writes its two partial
    // sets for the combine below rather than a transposed row, so the combine
    // also folds it into y0.
    const dim3 wide_grid((out_dim0 + 63) / 64, (seq + 127) / 128, kWqSplits);
    __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe<<<
        wide_grid, 128, kPipeRingShared>>>(
        wq0, wd0, act, static_cast<__half*>(workspace.partials_wq),
        static_cast<unsigned>(in_dim), static_cast<unsigned>(out_dim0),
        static_cast<unsigned>(kSplitSeq));
    if (cudaStreamWaitEvent(nullptr, overlay.pair_done) != cudaSuccess) {
        return cuda::Status::Error;
    }
    const dim3 triple_tgrid(seq / 32, out_dim0 / 32 + (2 * out_dim1) / 32);
    cuda::launch_chain(
        true, dim3(8, 32), combine_triple_float4_kernel, triple_tgrid,
        static_cast<const __half*>(workspace.partials_wq),
        static_cast<const __half*>(workspace.partials),
        static_cast<const __half*>(workspace.partials_up), y0, y1, y2, out_dim0,
        out_dim1, kSplitSeq, kWqSplits, kSplits);
    return cuda::finish_launch();
}
}  // namespace instinct::kernel::croqtile

namespace instinct::kernel::cuda {
bool linear_residual_consumes_f16_tile(std::int32_t w_type, int seq, int out_dim,
                                       int in_dim) {
    if (w_type != instinct::kernel::kTypeQ5_K || seq <= 0 || out_dim <= 0 ||
        in_dim <= 0) {
        return false;
    }
    if (in_dim != 6144 || seq > croqtile::kSplitSeq || out_dim % 64 != 0) {
        return false;
    }
    if (!croqtile::wgmma_device()) return false;
    return plan::lookup({plan::Op::Linear, w_type, seq, out_dim, in_dim,
                         static_cast<std::int32_t>(Epilogue::Residual)}) ==
           plan::Arm::CroqTileQ4Wgmma;
}
}  // namespace instinct::kernel::cuda
