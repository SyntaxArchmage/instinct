// Generated artifact by CroqTile (choreo 1.0.8.pre-beta) -- do not edit.
// CroqTile: Apache-2.0 with CHOREO exceptions; CUTLASS: BSD-3-Clause.
// Source: f16_gemm_6144_split4_f16p.co (sha256 0302a87451ffd82c32418731656968b59699dd2b55942add85a21e8fe6427bb5)
// Command: choreo -es -t cute -arch=sm_90a f16_gemm_6144_split4_f16p.co -o generated/f16_gemm_6144_split4_f16p.cu
// The f16 partials need no post-generation repair: choreo lowers
// `mma.store` into the shared f16 tile with its f32->f16 stmatrix form
// (store_fragment_d_stmatrix_f32_f16), so the conversion happens once on
// the store and the global partials are half the f32 kernel bytes.
// linear_arm.cu includes this file and owns the launch.


#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "cutlass/arch/barrier.h"
#include "cutlass/cutlass.h"
#include <cutlass/arch/reg_reconfig.h>

#ifdef __CUDACC__
#pragma nv_diag_suppress 20054
#endif
// include the choreo header;
#define __CHOREO_ENABLE_CUDA_RUNTIME_ENV_CHECK__
#define __CHOREO_REQUIRED_GPU_DEVICE_SM__ 90
#include "choreo.h"
#include <cooperative_groups.h>
using namespace choreo;

// f16 GEMM, WGMMA arm specialized to in_dim = 6144 with a 4-way split-K and
// f16 partials, used for the 27B GDN ssm_out after the Q5_K weights are
// staged to f16. Each split sum is stored into a shared f16 tile (choreo's
// f32->f16 stmatrix lowering), so the global partials are half the f32
// kernel bytes; this serial form is the pipelined variant's bitwise
// reference.
// Each block_k owns one cdiv(cdiv(K, TILE_K), SPLIT)-tile range of K and
// accumulates into its own f32 partials slice; linear_arm.cu's combine pass
// sums the slices in split order, transposes and applies the epilogue.
// Kernel-only: linear_arm.cu owns the staging, launch, workspace and combine.
#define GK 6144

__global__ void __choreo_device_f16_gemm_6144_split4_f16p(f16 * w, f16 * act, f16 * output, unsigned K, unsigned M, unsigned N) {
  [[maybe_unused]] auto __choreo_device_f16_gemm_6144_split4_f16p__ring__ = nullptr;
  { // parallel-by: f16_gemm_6144_split4_f16p.co:18.12
  __shared__ alignas(1024) unsigned char anon_2[24576];
  f16* w_s = (f16*)(anon_2 + 16384);
  f16* rhs_s = (f16*)(anon_2 + 0);
  [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
  float acc[64];
  float __frag_init_val0 = 0.000000f;
  for (int idx = 0; idx < 64; ++idx)
    acc[idx] = __frag_init_val0;
  // with-in: f16_gemm_6144_split4_f16p.co:23.7
  {
    int __iv_iv_k = 0;
    // foreach: f16_gemm_6144_split4_f16p.co:23.7
    warpgroup_fence_operand(acc);
    warpgroup_arrive();
    for (int __iv_iv_k = 0; __iv_iv_k < ((K + 63) / 64); ++__iv_iv_k) {
      // if-else: f16_gemm_6144_split4_f16p.co:24.9
      if ((__iv_iv_k >= ((K + 63) / 64 + 3) / 4 * blockIdx.z && __iv_iv_k < ((K + 63) / 64 + 3) / 4 * (blockIdx.z + 1))) {
        auto __shape1_w = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
        auto __stride1_w = cute::make_stride(cute::Int<6144>{}, cute::Int<1>{});
        auto __layout1_w = cute::make_layout(__shape1_w, __stride1_w);
        auto __tensor1_w = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)w + (blockIdx.x * 393216 + __iv_iv_k * 64)), __layout1_w);
        auto __shape2_w_s = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
        auto __layout2_w_s = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape2_w_s);
        auto __tensor2_w_s = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)w_s + 0), __layout2_w_s);
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor1_w, __tensor2_w_s, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (6144 - __iv_iv_k * 64 < 64 ? cute::Int<6144>{} - __iv_iv_k * cute::Int<64>{} : cute::Int<64>{}))); });
        cute::cp_async_fence();
        cute::cp_async_wait<0>();
        __syncthreads();
        auto __shape3_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
        auto __stride3_act = cute::make_stride(K, cute::Int<1>{});
        auto __layout3_act = cute::make_layout(__shape3_act, __stride3_act);
        auto __tensor3_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (N / ((N + 127) / 128) * (K * blockIdx.y) + K / ((K + 63) / 64) * __iv_iv_k)), __layout3_act);
        auto __shape4_rhs_s = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
        auto __layout4_rhs_s = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape4_rhs_s);
        auto __tensor4_rhs_s = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s + 0), __layout4_rhs_s);
        if (K % 8 == 0 && (K / ((K + 63) / 64)) % 8 == 0) {
          choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, true>(__tensor3_act, __tensor4_rhs_s, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N / ((N + cute::Int<127>{}) / cute::Int<128>{})), (K / ((K + cute::Int<63>{}) / cute::Int<64>{})))); });
          cute::cp_async_fence();
          cute::cp_async_wait<0>();
        } else {
          choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, true>(__tensor3_act, __tensor4_rhs_s, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N / ((N + cute::Int<127>{}) / cute::Int<128>{})), (K / ((K + cute::Int<63>{}) / cute::Int<64>{})))); });
        }
        __syncthreads();
        warpgroup_fence_operand(acc);
        for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
          auto* __choreo_wgmma_ptr_0_iter = (f16*)((f16*)(w_s) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 4096));
          uint64_t __choreo_wgmma_desc_0_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_0_iter);
          auto* __choreo_wgmma_ptr_1_iter = (f16*)((f16*)(rhs_s) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
          uint64_t __choreo_wgmma_desc_1_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_1_iter);
          cute::SM90::GMMA::MMA_64x128x16_F32F16F16_SS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(__choreo_wgmma_desc_0_iter, __choreo_wgmma_desc_1_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc);
      } // end if-else: f16_gemm_6144_split4_f16p.co:24.9
    } // __iv_iv_k
  }
  f16* output_s = (f16*)(anon_2 + 0);
  auto __shape5_output_s = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride5_output_s = cute::make_stride(cute::Int<128>{}, cute::Int<1>{});
  auto __layout5_output_s = cute::make_layout(__shape5_output_s, __stride5_output_s);
  auto __tensor5_output_s = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)output_s + 0), __layout5_output_s);
  store_fragment_d_stmatrix_f32_f16<CUTE_WGMMA_M64K16, 128>(__tensor5_output_s, reinterpret_cast<float*>(acc));
  __syncthreads();
  auto __shape6_output_s = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride6_output_s = cute::make_stride(cute::Int<128>{}, cute::Int<1>{});
  auto __layout6_output_s = cute::make_layout(__shape6_output_s, __stride6_output_s);
  auto __tensor6_output_s = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)output_s + 0), __layout6_output_s);
  auto __shape7_output = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride7_output = cute::make_stride(cute::Int<128>{}, cute::Int<1>{});
  auto __layout7_output = cute::make_layout(__shape7_output, __stride7_output);
  auto __tensor7_output = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)output + (M * N * blockIdx.z + M / ((M + 63) / 64) * (N * blockIdx.x) + N / ((N + 127) / 128) * blockIdx.y)), __layout7_output);
  choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, f16>, 8, 16, 1, 8, false, false, false>(__tensor6_output_s, __tensor7_output, [](const auto&) { return true; });
  __syncthreads();
  } // end parallel-by
}

void f16_gemm_6144_split4_f16p(const choreo::spanned_view<choreo::f16, 2> & w, const choreo::spanned_view<choreo::f16, 2> & act, const choreo::spanned_view<choreo::f16, 3> & output) {
  __choreo_check_cuda_environment__();
  auto &K = act.shape()[1];
  auto &M = w.shape()[0];
  auto &N = act.shape()[0];
  choreo::runtime_check(w.shape()[1] == 6144, "shape inconsistent on the 1st parameter ('w', dim: 1): expect: 6144, but got " + std::to_string(w.shape()[1]) + ".");
  choreo::runtime_check(output.shape()[0] == 4, "shape inconsistent on the 3rd parameter ('output', dim: 0): expect: 4, but got " + std::to_string(output.shape()[0]) + ".");
  choreo::runtime_check(w.shape()[0] == output.shape()[1], "The shapes of the 1st parameter (dim: 0) and the 3rd parameter (dim: 1) are inconsistent.");
  choreo::runtime_check(act.shape()[0] == output.shape()[2], "The shapes of the 2nd parameter (dim: 0) and the 3rd parameter (dim: 2) are inconsistent.");

  choreo::runtime_check(((static_cast<long long>(M) + 63LL) / 64LL > 0LL), "The 1st bound item of parallelby is invalid: should be greater than 0, f16_gemm_6144_split4_f16p.co:18.13");
  choreo::runtime_check(((static_cast<long long>(N) + 127LL) / 128LL > 0LL), "The 2nd bound item of parallelby is invalid: should be greater than 0, f16_gemm_6144_split4_f16p.co:18.22");
  choreo::runtime_check(((static_cast<long long>(K) + 63LL) / 64LL != 0LL), "zero is detected for the 1st dim of the mdspan inside the with-in statement, f16_gemm_6144_split4_f16p.co:23.25");
  choreo::runtime_check((static_cast<long long>(N) / ((static_cast<long long>(N) + 127LL) / 128LL) >= 0LL), "1st DMA source dimension must be nonnegative ((::f16_gemm_6144_split4_f16p::N / ((::f16_gemm_6144_split4_f16p::N + 127) / 128)) < 0), f16_gemm_6144_split4_f16p.co:26.11");
  choreo::runtime_check((static_cast<long long>(N) / ((static_cast<long long>(N) + 127LL) / 128LL) <= 128LL), "1st DMA source dimension exceeds the destination ((::f16_gemm_6144_split4_f16p::N / ((::f16_gemm_6144_split4_f16p::N + 127) / 128)) > 128), f16_gemm_6144_split4_f16p.co:26.11");
  choreo::runtime_check((static_cast<long long>(N) / ((static_cast<long long>(N) + 127LL) / 128LL) < 16777216LL), "On SM_90A, must satisfy: the 1st dim (::f16_gemm_6144_split4_f16p::N / ((::f16_gemm_6144_split4_f16p::N + 127) / 128)) < 16777216., f16_gemm_6144_split4_f16p.co:26.30");
  dim3 __f16_gemm_6144_split4_f16p_gdims0(((M + 63) / 64), ((N + 127) / 128), 4);
  dim3 __f16_gemm_6144_split4_f16p_bdims0(128, 1, 1);
  __choreo_device_f16_gemm_6144_split4_f16p<<<__f16_gemm_6144_split4_f16p_gdims0, __f16_gemm_6144_split4_f16p_bdims0>>>(w.data(), act.data(), output.data(), K, M, N);
  choreo::abend_true(cudaDeviceSynchronize());
}




