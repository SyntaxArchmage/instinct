// Generated artifact by CroqTile (choreo 1.0.8.pre-beta) -- do not edit.
// CroqTile: Apache-2.0 with CHOREO exceptions; CUTLASS: BSD-3-Clause.
// Source: f16_gemm_6144_split4_f16p_pipe.co (sha256 fbe88b1f4b52ddae093c60e6a0f348aad5ac5205142d44c8e2bcd425112dae2b)
// Command: choreo -es -t cute -arch=sm_90a f16_gemm_6144_split4_f16p_pipe.co -o generated/f16_gemm_6144_split4_f16p_pipe.cu
// Post-generation repairs: the 48 KB of two-stage weight/activation tiles plus
// the runtime scratch exceed the default 48 KB static limit, so choreo places
// the stage arena in dynamic shared memory and emits a 128-byte-aligned base.
// The swizzled (swiz<128>) operand tensors need 1024-byte alignment, so the
// emitted aligned_up_ptr is widened to 1024 bytes and the pool overhead to
// 1024 - 1; the future_ring<6> sits after the 49152-byte arena and is sized
// and initialized for one 32-thread group (threadIdx.x <= 1, one 8-byte slot).
// The repair initializes one slot per warp of the 128-thread block
// (threadIdx.x <= blockDim.x / 32 - 1) and requests
// 49152 + 4 * sizeof(future_ring<6>) + (1024 - 1) = 50207 dynamic bytes.
// The kernel keeps choreo's __launch_bounds__(128, 1): it needs 161 registers
// and the 50207-byte pool admits three blocks per SM, so the 320-block launch
// fits one wave (3 * 132) without a tighter bound. The f16 partials need no
// store repair: choreo lowers `mma.store` into the shared f16 tile with its
// f32->f16 stmatrix form (store_fragment_d_stmatrix_f32_f16). Reapply after
// regeneration.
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
// f16 partials (27B GDN ssm_out after the Q5_K weights are staged to f16),
// pipelined: two 64-K
// stages each of the swizzled f16 weight and activation tiles are copied
// asynchronously, so the next tile's copies overlap the current WGMMA. Each
// block_k owns exactly cdiv(cdiv(K, TILE_K), SPLIT) K tiles, i.e. 12 whole
// 64-K pairs, and iterates only that range through an explicit
// act.subspan(WARP_N, TILE_K).at(block_n, tile) index; a narrowed chunk bound
// would change the 64-element activation stride. The first and last pairs are
// peeled so the steady-state loop only prefetches in-range tiles.
// Kernel-only: linear_arm.cu owns the staging, launch, workspace and combine.
// Regenerate with choreo (see generated/f16_gemm_6144_split4_pipe.cu's
// provenance header, which also records the post-generation repairs this
// source requires).
#define GK 6144

__global__ __launch_bounds__(128, 1) void __choreo_device_f16_gemm_6144_split4_f16p_pipe(f16 * w, f16 * act, f16 * output, unsigned K, unsigned M, unsigned N) {
  extern __shared__ char __choreo_device_f16_gemm_6144_split4_f16p_pipe__runtime_shared_buffer__raw[];
  auto __choreo_device_f16_gemm_6144_split4_f16p_pipe__runtime_shared_buffer__ = reinterpret_cast<char*>(aligned_up_ptr<1024 * 8>(__choreo_device_f16_gemm_6144_split4_f16p_pipe__runtime_shared_buffer__raw));
  auto __choreo_device_f16_gemm_6144_split4_f16p_pipe__ring__ = reinterpret_cast<choreo::future_ring<6>*>(__choreo_device_f16_gemm_6144_split4_f16p_pipe__runtime_shared_buffer__ + 49152);
  if (threadIdx.x <= blockDim.x / 32 - 1 && threadIdx.y == 0 && threadIdx.z == 0)    __choreo_device_f16_gemm_6144_split4_f16p_pipe__ring__[threadIdx.x].init();
  __syncthreads();  // must sync
  { // parallel-by: f16_gemm_6144_split4_f16p_pipe.co:28.12
  auto anon_14 = (unsigned char*)__choreo_device_f16_gemm_6144_split4_f16p_pipe__runtime_shared_buffer__;
  f16* w_s0 = (f16*)(anon_14 + 32768);
  f16* w_s1 = (f16*)(anon_14 + 40960);
  f16* rhs_s0 = (f16*)(anon_14 + 0);
  f16* rhs_s1 = (f16*)(anon_14 + 16384);
  float acc[64];
  float __frag_init_val0 = 0.000000f;
  for (int idx = 0; idx < 64; ++idx)
    acc[idx] = __frag_init_val0;
  // with-in: f16_gemm_6144_split4_f16p_pipe.co:32.5
  {
    int __iv_iv_p = 0;
    int lo = blockIdx.z * ((K + 63) / 512);
    [[maybe_unused]] auto anon_5 = (((K + 63) / 512 * blockIdx.z + __iv_iv_p) * 2);
    future w_even("w_even", 34, 16, w_s0);
    cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16> choreo_copy_atom_d_0{};
    w_even.set_atom(&choreo_copy_atom_d_0);
    w_even.set_ring(__choreo_device_f16_gemm_6144_split4_f16p_pipe__ring__);
    w_even.id = 1;
    auto __shape1_w = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
    auto __stride1_w = cute::make_stride(cute::Int<6144>{}, cute::Int<1>{});
    auto __layout1_w = cute::make_layout(__shape1_w, __stride1_w);
    auto __tensor1_w = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)w + (blockIdx.x * 393216 + anon_5 * 64)), __layout1_w);
    auto __shape2_w_s0 = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
    auto __layout2_w_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape2_w_s0);
    auto __tensor2_w_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)w_s0 + 0), __layout2_w_s0);
    choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor1_w, __tensor2_w_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (6144 - anon_5 * 64 < 64 ? cute::Int<6144>{} - anon_5 * cute::Int<64>{} : cute::Int<64>{}))); });
    cute::cp_async_fence();
    w_even.trigger();
    [[maybe_unused]] auto anon_6 = (((K + 63) / 512 * blockIdx.z + __iv_iv_p) * 2 + 1);
    future w_odd("w_odd", 35, 15, w_s1);
    cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16> choreo_copy_atom_d_1{};
    w_odd.set_atom(&choreo_copy_atom_d_1);
    w_odd.set_ring(__choreo_device_f16_gemm_6144_split4_f16p_pipe__ring__);
    w_odd.id = 2;
    auto __shape3_w = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
    auto __stride3_w = cute::make_stride(cute::Int<6144>{}, cute::Int<1>{});
    auto __layout3_w = cute::make_layout(__shape3_w, __stride3_w);
    auto __tensor3_w = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)w + (blockIdx.x * 393216 + anon_6 * 64)), __layout3_w);
    auto __shape4_w_s1 = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
    auto __layout4_w_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape4_w_s1);
    auto __tensor4_w_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)w_s1 + 0), __layout4_w_s1);
    choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor3_w, __tensor4_w_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (6144 - anon_6 * 64 < 64 ? cute::Int<6144>{} - anon_6 * cute::Int<64>{} : cute::Int<64>{}))); });
    cute::cp_async_fence();
    w_odd.trigger();
    [[maybe_unused]] auto anon_7 = (((K + 63) / 512 * blockIdx.z + __iv_iv_p) * 2);
    future a_even("a_even", 36, 16, rhs_s0);
    cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16> choreo_copy_atom_d_2{};
    a_even.set_atom(&choreo_copy_atom_d_2);
    a_even.set_ring(__choreo_device_f16_gemm_6144_split4_f16p_pipe__ring__);
    a_even.id = 3;
    auto __shape5_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride5_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout5_act = cute::make_layout(__shape5_act, __stride5_act);
    auto __tensor5_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + anon_7 * 64)), __layout5_act);
    auto __shape6_rhs_s0 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout6_rhs_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape6_rhs_s0);
    auto __tensor6_rhs_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s0 + 0), __layout6_rhs_s0);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor5_act, __tensor6_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - anon_7 * 64 < 64 ? K - anon_7 * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_even.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor5_act, __tensor6_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - anon_7 * 64 < 64 ? K - anon_7 * cute::Int<64>{} : cute::Int<64>{}))); });
      a_even.trigger();
    }
    [[maybe_unused]] auto anon_8 = (((K + 63) / 512 * blockIdx.z + __iv_iv_p) * 2 + 1);
    future a_odd("a_odd", 37, 15, rhs_s1);
    cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16> choreo_copy_atom_d_3{};
    a_odd.set_atom(&choreo_copy_atom_d_3);
    a_odd.set_ring(__choreo_device_f16_gemm_6144_split4_f16p_pipe__ring__);
    a_odd.id = 4;
    auto __shape7_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride7_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout7_act = cute::make_layout(__shape7_act, __stride7_act);
    auto __tensor7_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + anon_8 * 64)), __layout7_act);
    auto __shape8_rhs_s1 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout8_rhs_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape8_rhs_s1);
    auto __tensor8_rhs_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s1 + 0), __layout8_rhs_s1);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor7_act, __tensor8_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - anon_8 * 64 < 64 ? K - anon_8 * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_odd.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor7_act, __tensor8_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - anon_8 * 64 < 64 ? K - anon_8 * cute::Int<64>{} : cute::Int<64>{}))); });
      a_odd.trigger();
    }
    [[maybe_unused]] auto anon_9 = 1;
    // foreach: f16_gemm_6144_split4_f16p_pipe.co:38.7
    for (int __iv_iv_p = 1; __iv_iv_p < ((K + 63) / 512); ++__iv_iv_p) {
      w_even.wait();
      __syncthreads();
      a_even.wait();
      __syncthreads();
      { // inner parallel-by: f16_gemm_6144_split4_f16p_pipe.co:40.18
        [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
        warpgroup_fence_operand(acc);
        warpgroup_arrive();
        for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
          auto* __choreo_wgmma_ptr_0_iter = (f16*)((f16*)(w_s0) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 4096));
          uint64_t __choreo_wgmma_desc_0_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_0_iter);
          auto* __choreo_wgmma_ptr_1_iter = (f16*)((f16*)(rhs_s0) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
          uint64_t __choreo_wgmma_desc_1_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_1_iter);
          cute::SM90::GMMA::MMA_64x128x16_F32F16F16_SS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(__choreo_wgmma_desc_0_iter, __choreo_wgmma_desc_1_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc);
      } // end inner parallel-by
      [[maybe_unused]] auto anon_10 = (((K + 63) / 512 * blockIdx.z + __iv_iv_p) * 2);
      auto __shape9_w = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
      auto __stride9_w = cute::make_stride(cute::Int<6144>{}, cute::Int<1>{});
      auto __layout9_w = cute::make_layout(__shape9_w, __stride9_w);
      auto __tensor9_w = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)w + (blockIdx.x * 393216 + anon_10 * 64)), __layout9_w);
      auto __shape10_w_s0 = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
      auto __layout10_w_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape10_w_s0);
      auto __tensor10_w_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)w_s0 + 0), __layout10_w_s0);
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor9_w, __tensor10_w_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (6144 - anon_10 * 64 < 64 ? cute::Int<6144>{} - anon_10 * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      w_even.trigger();
      [[maybe_unused]] auto anon_11 = (((K + 63) / 512 * blockIdx.z + __iv_iv_p) * 2);
      auto __shape11_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __stride11_act = cute::make_stride(K, cute::Int<1>{});
      auto __layout11_act = cute::make_layout(__shape11_act, __stride11_act);
      auto __tensor11_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + anon_11 * 64)), __layout11_act);
      auto __shape12_rhs_s0 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __layout12_rhs_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape12_rhs_s0);
      auto __tensor12_rhs_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s0 + 0), __layout12_rhs_s0);
      if (K % 8 == 0) {
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor11_act, __tensor12_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - anon_11 * 64 < 64 ? K - anon_11 * cute::Int<64>{} : cute::Int<64>{}))); });
        cute::cp_async_fence();
        a_even.trigger();
      } else {
        choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor11_act, __tensor12_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - anon_11 * 64 < 64 ? K - anon_11 * cute::Int<64>{} : cute::Int<64>{}))); });
        a_even.trigger();
      }
      w_odd.wait();
      __syncthreads();
      a_odd.wait();
      __syncthreads();
      { // inner parallel-by: f16_gemm_6144_split4_f16p_pipe.co:46.18
        [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
        warpgroup_fence_operand(acc);
        warpgroup_arrive();
        for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
          auto* __choreo_wgmma_ptr_2_iter = (f16*)((f16*)(w_s1) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 4096));
          uint64_t __choreo_wgmma_desc_2_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_2_iter);
          auto* __choreo_wgmma_ptr_3_iter = (f16*)((f16*)(rhs_s1) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
          uint64_t __choreo_wgmma_desc_3_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_3_iter);
          cute::SM90::GMMA::MMA_64x128x16_F32F16F16_SS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(__choreo_wgmma_desc_2_iter, __choreo_wgmma_desc_3_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc);
      } // end inner parallel-by
      [[maybe_unused]] auto anon_12 = (((K + 63) / 512 * blockIdx.z + __iv_iv_p) * 2 + 1);
      auto __shape13_w = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
      auto __stride13_w = cute::make_stride(cute::Int<6144>{}, cute::Int<1>{});
      auto __layout13_w = cute::make_layout(__shape13_w, __stride13_w);
      auto __tensor13_w = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)w + (blockIdx.x * 393216 + anon_12 * 64)), __layout13_w);
      auto __shape14_w_s1 = cute::make_shape(cute::Int<64>{}, cute::Int<64>{});
      auto __layout14_w_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape14_w_s1);
      auto __tensor14_w_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)w_s1 + 0), __layout14_w_s1);
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor13_w, __tensor14_w_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (6144 - anon_12 * 64 < 64 ? cute::Int<6144>{} - anon_12 * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      w_odd.trigger();
      [[maybe_unused]] auto anon_13 = (((K + 63) / 512 * blockIdx.z + __iv_iv_p) * 2 + 1);
      auto __shape15_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __stride15_act = cute::make_stride(K, cute::Int<1>{});
      auto __layout15_act = cute::make_layout(__shape15_act, __stride15_act);
      auto __tensor15_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + anon_13 * 64)), __layout15_act);
      auto __shape16_rhs_s1 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __layout16_rhs_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape16_rhs_s1);
      auto __tensor16_rhs_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s1 + 0), __layout16_rhs_s1);
      if (K % 8 == 0) {
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor15_act, __tensor16_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - anon_13 * 64 < 64 ? K - anon_13 * cute::Int<64>{} : cute::Int<64>{}))); });
        cute::cp_async_fence();
        a_odd.trigger();
      } else {
        choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor15_act, __tensor16_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - anon_13 * 64 < 64 ? K - anon_13 * cute::Int<64>{} : cute::Int<64>{}))); });
        a_odd.trigger();
      }
    } // __iv_iv_p
    w_even.wait();
    __syncthreads();
    a_even.wait();
    __syncthreads();
    { // inner parallel-by: f16_gemm_6144_split4_f16p_pipe.co:53.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
        auto* __choreo_wgmma_ptr_4_iter = (f16*)((f16*)(w_s0) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 4096));
        uint64_t __choreo_wgmma_desc_4_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_4_iter);
        auto* __choreo_wgmma_ptr_5_iter = (f16*)((f16*)(rhs_s0) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
        uint64_t __choreo_wgmma_desc_5_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_5_iter);
        cute::SM90::GMMA::MMA_64x128x16_F32F16F16_SS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(__choreo_wgmma_desc_4_iter, __choreo_wgmma_desc_5_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    } // end inner parallel-by
    w_odd.wait();
    __syncthreads();
    a_odd.wait();
    __syncthreads();
    { // inner parallel-by: f16_gemm_6144_split4_f16p_pipe.co:57.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
        auto* __choreo_wgmma_ptr_6_iter = (f16*)((f16*)(w_s1) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 4096));
        uint64_t __choreo_wgmma_desc_6_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_6_iter);
        auto* __choreo_wgmma_ptr_7_iter = (f16*)((f16*)(rhs_s1) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
        uint64_t __choreo_wgmma_desc_7_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_7_iter);
        cute::SM90::GMMA::MMA_64x128x16_F32F16F16_SS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(__choreo_wgmma_desc_6_iter, __choreo_wgmma_desc_7_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    } // end inner parallel-by
  }
  f16* output_s = (f16*)(anon_14 + 0);
  auto __shape17_output_s = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride17_output_s = cute::make_stride(cute::Int<128>{}, cute::Int<1>{});
  auto __layout17_output_s = cute::make_layout(__shape17_output_s, __stride17_output_s);
  auto __tensor17_output_s = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)output_s + 0), __layout17_output_s);
  store_fragment_d_stmatrix_f32_f16<CUTE_WGMMA_M64K16, 128>(__tensor17_output_s, reinterpret_cast<float*>(acc));
  __syncthreads();
  auto __shape18_output_s = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride18_output_s = cute::make_stride(cute::Int<128>{}, cute::Int<1>{});
  auto __layout18_output_s = cute::make_layout(__shape18_output_s, __stride18_output_s);
  auto __tensor18_output_s = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)output_s + 0), __layout18_output_s);
  auto __shape19_output = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride19_output = cute::make_stride(cute::Int<128>{}, cute::Int<1>{});
  auto __layout19_output = cute::make_layout(__shape19_output, __stride19_output);
  auto __tensor19_output = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)output + (M * N * blockIdx.z + M / ((M + 63) / 64) * (N * blockIdx.x) + N / ((N + 127) / 128) * blockIdx.y)), __layout19_output);
  choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, f16>, 8, 16, 1, 8, false, false, false>(__tensor18_output_s, __tensor19_output, [](const auto&) { return true; });
  __syncthreads();
  } // end parallel-by
}

void f16_gemm_6144_split4_f16p_pipe(const choreo::spanned_view<choreo::f16, 2> & w, const choreo::spanned_view<choreo::f16, 2> & act, const choreo::spanned_view<choreo::f16, 3> & output) {
  __choreo_check_cuda_environment__();
  auto &K = act.shape()[1];
  auto &M = w.shape()[0];
  auto &N = act.shape()[0];
  choreo::runtime_check(w.shape()[1] == 6144, "shape inconsistent on the 1st parameter ('w', dim: 1): expect: 6144, but got " + std::to_string(w.shape()[1]) + ".");
  choreo::runtime_check(output.shape()[0] == 4, "shape inconsistent on the 3rd parameter ('output', dim: 0): expect: 4, but got " + std::to_string(output.shape()[0]) + ".");
  choreo::runtime_check(w.shape()[0] == output.shape()[1], "The shapes of the 1st parameter (dim: 0) and the 3rd parameter (dim: 1) are inconsistent.");
  choreo::runtime_check(act.shape()[0] == output.shape()[2], "The shapes of the 2nd parameter (dim: 0) and the 3rd parameter (dim: 2) are inconsistent.");

  choreo::runtime_check(((static_cast<long long>(M) + 63LL) / 64LL > 0LL), "The 1st bound item of parallelby is invalid: should be greater than 0, f16_gemm_6144_split4_f16p_pipe.co:28.13");
  choreo::runtime_check(((static_cast<long long>(N) + 127LL) / 128LL > 0LL), "The 2nd bound item of parallelby is invalid: should be greater than 0, f16_gemm_6144_split4_f16p_pipe.co:28.22");
  choreo::runtime_check(((static_cast<long long>(K) + 63LL) / 512LL != 0LL), "zero is detected for the 1st dim of the mdspan inside the with-in statement, f16_gemm_6144_split4_f16p_pipe.co:32.20");
  dim3 __f16_gemm_6144_split4_f16p_pipe_gdims0(((M + 63) / 64), ((N + 127) / 128), 4);
  dim3 __f16_gemm_6144_split4_f16p_pipe_bdims0(128, 1, 1);
  cudaFuncSetAttribute(__choreo_device_f16_gemm_6144_split4_f16p_pipe, cudaFuncAttributeMaxDynamicSharedMemorySize, 49184 + (1024 - 1));
  __choreo_device_f16_gemm_6144_split4_f16p_pipe<<<__f16_gemm_6144_split4_f16p_pipe_gdims0, __f16_gemm_6144_split4_f16p_pipe_bdims0, 49184 + (1024 - 1)>>>(w.data(), act.data(), output.data(), K, M, N);
  choreo::abend_true(cudaDeviceSynchronize());
}




