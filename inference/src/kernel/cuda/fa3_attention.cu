// Calls the vendored FlashAttention-3 forward kernels without torch: fills
// Flash_fwd_params as hopper/flash_api.cpp's mha_fwd does for a causal,
// paged-KV call with seqused_k (the form SGLang decodes and prefills with).

#include "fa3_attention.h"

#include "launch.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cutlass/numeric_types.h>

#include "flash.h"
#include "heuristics.h"
#include "tile_size.h"

#include <cmath>
#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
constexpr int kHeadDim = 256;
// Scheduler metadata for one sequence, as mha_fwd lays it out: batches padded
// to 4 ints, one vector each for split counts, m-block counts, batch order and
// head order, then the tile semaphore.
constexpr int kBatchPad = 4;
constexpr int kMetadataInts = 4 * kBatchPad + 1;

__global__ void f32_to_f16_kernel(const float* in, __half* out, std::size_t n) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 4;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const float4 v = reinterpret_cast<const float4*>(in)[i];
        const __half2 low = __floats2half2_rn(v.x, v.y);
        const __half2 high = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<uint2*>(out)[i] =
            make_uint2(*reinterpret_cast<const unsigned*>(&low),
                       *reinterpret_cast<const unsigned*>(&high));
    }
}

__global__ void f16_to_f32_kernel(const __half* in, float* out, std::size_t n) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n / 4;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const uint2 raw = reinterpret_cast<const uint2*>(in)[i];
        const float2 low = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 high = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        reinterpret_cast<float4*>(out)[i] = make_float4(low.x, low.y, high.x, high.y);
    }
}

int convert_blocks(std::size_t n) {
    const std::size_t blocks = (n / 4 + 255) / 256;
    return static_cast<int>(blocks < 4096 ? blocks : 4096);
}

// Device scratch that only grows, one per host thread. cudaFree waits for the
// kernels still reading the old allocation.
struct Scratch {
    void* data = nullptr;
    std::size_t size = 0;
    bool reserve(std::size_t bytes) {
        if (bytes <= size) return true;
        if (data != nullptr) cudaFree(data);
        data = nullptr;
        size = 0;
        if (cudaMalloc(&data, bytes) != cudaSuccess) return false;
        size = bytes;
        return true;
    }
};

struct Workspace {
    Scratch q, out, lse, metadata, seqused_k, out_partial, lse_partial;
};

int round_up(int value, int multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

// The three choices below mirror get_pagedkv_tma, get_num_splits and
// get_pack_gqa of hopper/flash_api.cpp for SM90 and a varlen call.
auto fwd_tile(const Flash_fwd_params& p, bool non_tma_paged) {
    return tile_size_fwd_sm90(p.d_rounded, p.dv_rounded, p.is_causal, p.is_local, 2, false,
                              non_tma_paged, false, use_one_mma_wg(p));
}

bool paged_kv_tma(const Flash_fwd_params& p) {
    const auto tile = fwd_tile(p, false);
    return p.page_size % std::get<1>(tile) == 0 &&
           p.seqlen_q * (p.h / p.h_k) > std::get<0>(tile);
}

int split_count(const Flash_fwd_params& p) {
    const auto tile = fwd_tile(p, !p.pagedkv_tma);
    const int block_m = std::get<0>(tile);
    const int block_n = std::get<1>(tile);
    const int packed_q = p.seqlen_q * (p.h / p.h_k);
    const int n_blocks = (p.seqlen_k + block_n - 1) / block_n;
    const int m_blocks = (packed_q + block_m - 1) / block_m;
    const int kv_head_size = p.seqlen_k * (p.d + p.dv) * 2;
    const int total = (p.total_q * (p.h / p.h_k) + block_m - 1) / block_m * p.h_k;
    return num_splits_heuristic(total, p.num_sm, n_blocks, m_blocks, kv_head_size,
                                p.is_causal, 128);
}

bool pack_gqa(const Flash_fwd_params& p) {
    if (!p.pagedkv_tma || p.num_splits > 1) return true;
    if (p.h == p.h_k) return false;
    const auto tile = fwd_tile(p, false);
    return should_pack_gqa(true, p.seqlen_q, p.h / p.h_k, std::get<0>(tile));
}

template <bool Split, bool PagedNonTma, bool PackGqa>
void run(Flash_fwd_params& params) {
    run_mha_fwd_<90, cutlass::half_t, kHeadDim, kHeadDim, Split, PagedNonTma, false, PackGqa>(
        params, nullptr);
}

// The instantiations that exist: split and non-TMA paged kernels always pack
// GQA heads.
void launch(Flash_fwd_params& params) {
    const bool split = params.num_splits > 1;
    const bool paged = !params.pagedkv_tma;
    if (split && paged) return run<true, true, true>(params);
    if (split) return run<true, false, true>(params);
    if (paged) return run<false, true, true>(params);
    if (params.pack_gqa) return run<false, false, true>(params);
    run<false, false, false>(params);
}

struct Device {
    int major = 0, minor = 0, sms = 0;
};

const Device& current_device() {
    static const Device info = [] {
        Device d;
        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) return d;
        cudaDeviceGetAttribute(&d.major, cudaDevAttrComputeCapabilityMajor, device);
        cudaDeviceGetAttribute(&d.minor, cudaDevAttrComputeCapabilityMinor, device);
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, device);
        return d;
    }();
    return info;
}
}  // namespace

bool attention_paged_fa3_supported(int heads, int kv_heads, int head_dim) {
    return head_dim == kHeadDim && kv_heads > 0 && heads % kv_heads == 0 &&
           current_device().major == 9 && current_device().minor == 0;
}

Status attention_paged_fa3(const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
                           const int* block_table, int block_tokens, int q_len,
                           int kv_len, int heads, int kv_heads, int head_dim,
                           float* out) {
    if (q == nullptr || k_pool == nullptr || v_pool == nullptr || block_table == nullptr ||
        out == nullptr || block_tokens <= 0 || q_len <= 0 || kv_len < q_len) {
        return Status::Error;
    }
    if (!attention_paged_fa3_supported(heads, kv_heads, head_dim)) return Status::Unsupported;

    static thread_local Workspace ws;
    const std::size_t values = static_cast<std::size_t>(q_len) * heads * kHeadDim;
    const std::size_t lse_floats = static_cast<std::size_t>(heads) * q_len;
    if (!ws.q.reserve(values * sizeof(__half)) || !ws.out.reserve(values * sizeof(__half)) ||
        !ws.lse.reserve(lse_floats * sizeof(float)) ||
        !ws.metadata.reserve(kMetadataInts * sizeof(int)) ||
        !ws.seqused_k.reserve(sizeof(int))) {
        return Status::Error;
    }
    int* const seqused_k = static_cast<int*>(ws.seqused_k.data);
    // From pageable memory the copy is staged before the call returns.
    if (cudaMemcpyAsync(seqused_k, &kv_len, sizeof(int), cudaMemcpyHostToDevice, nullptr) !=
            cudaSuccess) {
        return Status::Error;
    }
    f32_to_f16_kernel<<<convert_blocks(values), 256>>>(q, static_cast<__half*>(ws.q.data), values);

    const int pages = (kv_len + block_tokens - 1) / block_tokens;
    const std::ptrdiff_t q_row = static_cast<std::ptrdiff_t>(heads) * kHeadDim;
    const std::ptrdiff_t kv_row = static_cast<std::ptrdiff_t>(kv_heads) * kHeadDim;

    Flash_fwd_params params = {};
    params.q_ptr = ws.q.data;
    params.k_ptr = const_cast<PagedKv*>(k_pool);
    params.v_ptr = const_cast<PagedKv*>(v_pool);
    params.o_ptr = ws.out.data;
    params.q_batch_stride = params.o_batch_stride = q_len * q_row;
    params.q_row_stride = params.o_row_stride = q_row;
    params.q_head_stride = params.o_head_stride = kHeadDim;
    params.k_batch_stride = params.v_batch_stride = block_tokens * kv_row;
    params.k_row_stride = params.v_row_stride = kv_row;
    params.k_head_stride = params.v_head_stride = kHeadDim;
    params.v_dim_stride = 1;
    params.softmax_lse_ptr = ws.lse.data;
    params.seqused_k = seqused_k;

    params.b = params.b_k = 1;
    params.h = heads;
    params.h_k = kv_heads;
    params.seqlen_q = params.total_q = q_len;
    params.seqlen_k = params.total_k = pages * block_tokens;
    params.seqlen_q_rounded = round_up(q_len, 128);
    params.seqlen_k_rounded = round_up(params.seqlen_k, 128);
    params.d = params.d_rounded = params.dv = params.dv_rounded = kHeadDim;
    params.scale_softmax = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    params.p_dropout = params.rp_dropout = 1.0f;
    params.p_dropout_in_uint8_t = 255;
    // One query row is causal by construction.
    params.is_causal = q_len > 1;
    params.window_size_left = params.seqlen_k - 1;
    params.window_size_right = 0;
    params.arch = 90;
    params.num_sm = current_device().sms;

    params.page_table = const_cast<int*>(block_table);
    params.page_table_batch_stride = pages;
    params.page_size = block_tokens;
    // Only the extent of the page dimension; indexing goes through the table.
    params.num_pages = 1 << 20;

    params.prepare_varlen_pdl = true;
    params.pagedkv_tma = paged_kv_tma(params);
    params.num_splits = split_count(params);
    params.pack_gqa = pack_gqa(params);

    int* const metadata = static_cast<int*>(ws.metadata.data);
    params.varlen_sort_batches = true;
    params.head_swizzle = params.is_causal;
    const int vectors = params.head_swizzle ? 4 : 3;
    params.num_splits_dynamic_ptr = metadata;
    params.num_m_blocks_ptr = metadata + kBatchPad;
    params.varlen_batch_idx_ptr = metadata + 2 * kBatchPad;
    params.num_nheads_in_l2_ptr = params.head_swizzle ? metadata + 3 * kBatchPad : nullptr;
    params.tile_count_semaphore_offset = vectors * kBatchPad;
    params.tile_count_semaphore = metadata + params.tile_count_semaphore_offset;

    if (params.num_splits > 1) {
        const std::size_t splits = static_cast<std::size_t>(params.num_splits);
        if (!ws.out_partial.reserve(splits * values * sizeof(float)) ||
            !ws.lse_partial.reserve(splits * lse_floats * sizeof(float))) {
            return Status::Error;
        }
        params.oaccum_ptr = ws.out_partial.data;
        params.softmax_lseaccum_ptr = ws.lse_partial.data;
        params.oaccum_row_stride = kHeadDim;
        params.oaccum_head_stride = static_cast<std::ptrdiff_t>(q_len) * kHeadDim;
        params.oaccum_batch_stride = heads * params.oaccum_head_stride;
        params.oaccum_split_stride = params.oaccum_batch_stride;
        params.lseaccum_head_stride = q_len;
        params.lseaccum_batch_stride = static_cast<std::ptrdiff_t>(heads) * q_len;
        params.lseaccum_split_stride = params.lseaccum_batch_stride;
    }

    launch(params);
    if (params.num_splits > 1) {
        run_mha_fwd_combine_<cutlass::half_t, float, 128>(params, nullptr, true);
    }
    f16_to_f32_kernel<<<convert_blocks(values), 256>>>(static_cast<const __half*>(ws.out.data),
                                                      out, values);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
