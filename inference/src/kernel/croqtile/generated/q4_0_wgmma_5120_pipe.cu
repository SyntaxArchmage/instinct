// Generated artifact by CroqTile (choreo 1.0.8.pre-beta) -- do not edit.
// CroqTile: Apache-2.0 with CHOREO exceptions; CUTLASS: BSD-3-Clause.
// Source: q4_0_wgmma_5120_pipe.co (sha256 cdd579fd826d45024ca601888d2c41d2091c43d1a56a2c6d2728e896031de6b3)
// Command: choreo -es -t cute -arch=sm_90a q4_0_wgmma_5120_pipe.co -o generated/q4_0_wgmma_5120_pipe.cu
// Post-generation repair: choreo 1.0.8.pre-beta emits future_ring<6> sized and
// initialized for one 32-thread group (threadIdx.x <= 1, 8+127 dynamic shared
// bytes), but the 128-thread block indexes the ring by __CHOREO_GROUP_ID__ =
// threadIdx.x / 32, so warps 2-3 would use uninitialized slots. The emitted
// file is repaired to initialize one slot per warp (threadIdx.x <= blockDim.x /
// 32 - 1) and to launch with blockDim.x / 32 * sizeof(future_ring<6>) + 127
// dynamic shared bytes (32 + 127 for four warps). The kernel also carries
// __launch_bounds__(128, 3): the peeled pipeline emits 193 registers without it,
// which caps the kernel at two blocks per SM; at 17408 output rows (272 blocks)
// that costs a second wave and makes the widest row slower than the serial
// kernel. The bound caps it at 168 registers and three blocks per SM, measured
// at 0.191 vs 0.238 ms on the 17408x5120x128 row with parity unchanged.
// Post-generation repair (stage-sourced scale): the emitted dequant reads each
// 32-value block's f16 scale from the global wd view (six sites, one per
// fragment apply). The same 18-byte block is already copied into wq_s by the
// cp.async stage (2 B scale + 16 B qs), so the repair reads the scale at the
// head of the staged block the qs byte next to it uses: stage*4608 + i*72 +
// (j/32)*18, +36 for the second half. Same bits and same multiply order, so
// the row's outputs stay bitwise. Reapply these edits after regeneration.
// Post-generation repair (folded transposed store): the emitted epilogue copies
// the staged accumulator tile to the caller's [out_dim, tokens] buffer, and the
// arm then runs transpose_epilogue_float4_kernel over it. For the wq row
// (12288x5120, the 128-token tile, Epilogue::None) the arm passes fold = true
// and the kernel writes the tile transposed into the caller's [tokens, out_dim]
// output itself: the transpose pass, its launch and its 12.6 MB round trip are
// gone. The staged tile keeps a 129-float row stride (the pad keeps the
// column-wise reads bank-conflict free), which widens it by 256 B into the head
// of wq_s, so the repair also adds the block-wide sync the last dequant applies
// need before the tile is written. The values are the same f32 words in the
// same order, so the row stays bitwise; every other epilogue kind and shape
// keeps the emitted store plus the arm's transpose. Reapply after regeneration.
// Post-generation repair (magic-bias pair decode): each apply site walks its
// 32 values in pairs (j even, so j and j + 1 sit in the same 32-value block
// and the same nibble half, and read adjacent bytes of one aligned 16-bit
// word). The pair's two nibbles are masked into the low bits of two halves,
// OR-ed with the f16 exponent 0x6400 (= 1024 + nibble, exact), then __hsub2 of
// 1032 gives nibble - 8 exactly; one __hmul2 by the block scale replaces the
// per-value int select, int-to-float and f16 multiply. Each product is the
// same single f16 rounding of an exact product, so the partials stay bitwise.
// Reapply after regeneration.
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

// Q4_0 linear, WGMMA arm specialized to in_dim = 5120 (27B MLP gate/up),
// pipelined: two 128-K stages of qs bytes and activations are copied
// asynchronously, so the next stage overlaps the current dequant + WGMMA. The
// first and last stages are peeled so the steady-state loop can swap the two
// future handles without clamping an out-of-range prefetch.
// Reads the engine's packed Q4_0 layout through two typed views of the same
// buffer (f16 scales at every 9th word, qs bytes from byte 2 of each 18-byte
// block), stages qs bytes in shared, dequantizes into a register fragment, and
// writes f32 output in [out_dim, tokens] order. Kernel-only: linear_arm.cu owns
// the launch, workspace and transpose. Regenerate with choreo (see
// generated/q4_0_wgmma_5120_pipe.cu's provenance header, which also records the
// post-generation repairs this source requires).
#define GK 5120
#define BK 32
#define KH (GK * 18 / BK)
#define S9 (GK * 9 / BK)
#define STAGE_K (2 * 64)
#define STAGE_BYTES (18 * STAGE_K / BK)

__global__ void __launch_bounds__(128, 3) __choreo_device_q4_0_wgmma_5120_pipe(unsigned char * wq, f16 * wd, f16 * act, float * output, unsigned K, unsigned M, unsigned N, bool fold = false) {
  extern __shared__ char __choreo_device_q4_0_wgmma_5120_pipe__runtime_shared_buffer__raw[];
  auto __choreo_device_q4_0_wgmma_5120_pipe__runtime_shared_buffer__ = reinterpret_cast<char*>(aligned_up_ptr<128 * 8>(__choreo_device_q4_0_wgmma_5120_pipe__runtime_shared_buffer__raw));
  auto __choreo_device_q4_0_wgmma_5120_pipe__ring__ = reinterpret_cast<choreo::future_ring<6>*>(__choreo_device_q4_0_wgmma_5120_pipe__runtime_shared_buffer__ + 0);
  if (threadIdx.x <= blockDim.x / 32 - 1 && threadIdx.y == 0 && threadIdx.z == 0)    __choreo_device_q4_0_wgmma_5120_pipe__ring__[threadIdx.x].init();
  __syncthreads();  // must sync
  { // parallel-by: q4_0_wgmma_5120_pipe.co:28.12
  __shared__ alignas(1024) unsigned char anon_17[41984];
  unsigned char* wq_s = (unsigned char*)(anon_17 + 32768);
  f16* rhs_s0 = (f16*)(anon_17 + 0);
  f16* rhs_s1 = (f16*)(anon_17 + 16384);
  float acc[64];
  float __frag_init_val0 = 0.000000f;
  for (int idx = 0; idx < 64; ++idx)
    acc[idx] = __frag_init_val0;
  // with-in: q4_0_wgmma_5120_pipe.co:32.5
  {
    int __iv_iv_r = 0;
    future wq_cur("wq_cur", 33, 16, (unsigned char*)wq_s + (0)*(4608));
    cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint32_t>, unsigned char> choreo_copy_atom_d_0{};
    wq_cur.set_atom(&choreo_copy_atom_d_0);
    wq_cur.set_ring(__choreo_device_q4_0_wgmma_5120_pipe__ring__);
    wq_cur.id = 1;
    auto __shape1_wq = cute::make_shape(cute::Int<64>{}, cute::Int<72>{});
    auto __stride1_wq = cute::make_stride(cute::Int<2880>{}, cute::Int<1>{});
    auto __layout1_wq = cute::make_layout(__shape1_wq, __stride1_wq);
    auto __tensor1_wq = cute::make_tensor(cute::make_gmem_ptr<unsigned char>((unsigned char*)wq + (blockIdx.x * 184320 + __iv_iv_r * 72)), __layout1_wq);
    auto __shape2_wq_s = cute::make_shape(cute::Int<64>{}, cute::Int<72>{});
    auto __stride2_wq_s = cute::make_stride(cute::Int<72>{}, cute::Int<1>{});
    auto __layout2_wq_s = cute::make_layout(__shape2_wq_s, __stride2_wq_s);
    auto __tensor2_wq_s = cute::make_tensor(cute::make_smem_ptr<unsigned char>((unsigned char*)(unsigned char*)wq_s + (0)*(4608) + 0), __layout2_wq_s);
    choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint32_t>, unsigned char>, 64, 2, 1, 36, false, true, false>(__tensor1_wq, __tensor2_wq_s, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (2880 - __iv_iv_r * 72 < 72 ? cute::Int<2880>{} - __iv_iv_r * cute::Int<72>{} : cute::Int<72>{}))); });
    cute::cp_async_fence();
    wq_cur.trigger();
    [[maybe_unused]] auto anon_7 = __iv_iv_r + 1;
    future wq_next("wq_next", 34, 17, (unsigned char*)wq_s + (1)*(4608));
    cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint32_t>, unsigned char> choreo_copy_atom_d_1{};
    wq_next.set_atom(&choreo_copy_atom_d_1);
    wq_next.set_ring(__choreo_device_q4_0_wgmma_5120_pipe__ring__);
    wq_next.id = 2;
    auto __shape3_wq = cute::make_shape(cute::Int<64>{}, cute::Int<72>{});
    auto __stride3_wq = cute::make_stride(cute::Int<2880>{}, cute::Int<1>{});
    auto __layout3_wq = cute::make_layout(__shape3_wq, __stride3_wq);
    auto __tensor3_wq = cute::make_tensor(cute::make_gmem_ptr<unsigned char>((unsigned char*)wq + (blockIdx.x * 184320 + (__iv_iv_r + 1) * 72)), __layout3_wq);
    auto __shape4_wq_s = cute::make_shape(cute::Int<64>{}, cute::Int<72>{});
    auto __stride4_wq_s = cute::make_stride(cute::Int<72>{}, cute::Int<1>{});
    auto __layout4_wq_s = cute::make_layout(__shape4_wq_s, __stride4_wq_s);
    auto __tensor4_wq_s = cute::make_tensor(cute::make_smem_ptr<unsigned char>((unsigned char*)(unsigned char*)wq_s + (1)*(4608) + 0), __layout4_wq_s);
    choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint32_t>, unsigned char>, 64, 2, 1, 36, false, true, false>(__tensor3_wq, __tensor4_wq_s, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (2880 - (__iv_iv_r + 1) * 72 < 72 ? cute::Int<2880>{} - (__iv_iv_r + cute::Int<1>{}) * cute::Int<72>{} : cute::Int<72>{}))); });
    cute::cp_async_fence();
    wq_next.trigger();
    [[maybe_unused]] auto anon_8 = __iv_iv_r * 2;
    future a_cur("a_cur", 35, 15, rhs_s0);
    cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16> choreo_copy_atom_d_2{};
    a_cur.set_atom(&choreo_copy_atom_d_2);
    a_cur.set_ring(__choreo_device_q4_0_wgmma_5120_pipe__ring__);
    a_cur.id = 3;
    auto __shape5_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride5_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout5_act = cute::make_layout(__shape5_act, __stride5_act);
    auto __tensor5_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + __iv_iv_r * 128)), __layout5_act);
    auto __shape6_rhs_s0 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout6_rhs_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape6_rhs_s0);
    auto __tensor6_rhs_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s0 + 0), __layout6_rhs_s0);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor5_act, __tensor6_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - __iv_iv_r * 128 < 64 ? K - __iv_iv_r * cute::Int<128>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_cur.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor5_act, __tensor6_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - __iv_iv_r * 128 < 64 ? K - __iv_iv_r * cute::Int<128>{} : cute::Int<64>{}))); });
      a_cur.trigger();
    }
    [[maybe_unused]] auto anon_9 = __iv_iv_r * 2 + 1;
    future a_next("a_next", 36, 16, rhs_s1);
    cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16> choreo_copy_atom_d_3{};
    a_next.set_atom(&choreo_copy_atom_d_3);
    a_next.set_ring(__choreo_device_q4_0_wgmma_5120_pipe__ring__);
    a_next.id = 4;
    auto __shape7_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride7_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout7_act = cute::make_layout(__shape7_act, __stride7_act);
    auto __tensor7_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + (__iv_iv_r * 2 + 1) * 64)), __layout7_act);
    auto __shape8_rhs_s1 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout8_rhs_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape8_rhs_s1);
    auto __tensor8_rhs_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s1 + 0), __layout8_rhs_s1);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor7_act, __tensor8_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - (__iv_iv_r * 2 + 1) * 64 < 64 ? K - (__iv_iv_r * cute::Int<2>{} + cute::Int<1>{}) * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_next.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor7_act, __tensor8_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - (__iv_iv_r * 2 + 1) * 64 < 64 ? K - (__iv_iv_r * cute::Int<2>{} + cute::Int<1>{}) * cute::Int<64>{} : cute::Int<64>{}))); });
      a_next.trigger();
    }
    [[maybe_unused]] auto anon_10 = 1;
    [[maybe_unused]] auto anon_11 = -1;
    // foreach: q4_0_wgmma_5120_pipe.co:37.7
    for (int __iv_iv_r = 1; __iv_iv_r < ((K + 127) / 128 - 1); ++__iv_iv_r) {
      int stage = __iv_iv_r % 2;
      int wcur = 1 - stage;
      wq_cur.wait();
      __syncthreads();
      a_cur.wait();
      __syncthreads();
      { // inner parallel-by: q4_0_wgmma_5120_pipe.co:41.18
        [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
        f16 lhs_f0[32];
        { // apply lhs_f0
          int __frag_iv_i = 0;
          int __frag_iv_j = 0;
          #pragma unroll
          for (int __r = 0; __r < 32; __r += 2) {
            __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
            __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
            const unsigned __qs = (unsigned)*((const unsigned short*)(wq_s + (wcur) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + (__frag_iv_j % 32 % 16 & ~1))));
            const unsigned __v = ((__frag_iv_j % 32 < 16) ? __qs : (__qs >> 4)) & 0x0F0Fu;
            const __half2 __p = __halves2half2(__ushort_as_half((unsigned short)((__v & 0xFu) | 0x6400u)), __ushort_as_half((unsigned short)(((__v >> 8) & 0xFu) | 0x6400u)));
            const __half2 __bias = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));
            const f16 __s = *((f16*)(wq_s + (wcur) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18)));
            const __half2 __w = __hmul2(__hsub2(__p, __bias), __halves2half2(__s, __s));
            lhs_f0[__r] = __low2half(__w);
            lhs_f0[__r + 1] = __high2half(__w);
          }
        } // apply lhs_f0
        warpgroup_fence_operand(acc);
        warpgroup_arrive();
        warpgroup_fence_operand(lhs_f0);
        for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
          auto* __choreo_wgmma_ptr_0_iter = (f16*)((f16*)(rhs_s0) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
          uint64_t __choreo_wgmma_desc_0_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_0_iter);
          cute::SM90::GMMA::MMA_64x128x16_F32F16F16_RS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(reinterpret_cast<const uint32_t*>(lhs_f0 + (__choreo_wgmma_k_iter) * 8)[0], reinterpret_cast<const uint32_t*>(lhs_f0 + (__choreo_wgmma_k_iter) * 8)[1], reinterpret_cast<const uint32_t*>(lhs_f0 + (__choreo_wgmma_k_iter) * 8)[2], reinterpret_cast<const uint32_t*>(lhs_f0 + (__choreo_wgmma_k_iter) * 8)[3], __choreo_wgmma_desc_0_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc);
      } // end inner parallel-by
      [[maybe_unused]] auto anon_12 = __iv_iv_r * 2;
      auto __shape9_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __stride9_act = cute::make_stride(K, cute::Int<1>{});
      auto __layout9_act = cute::make_layout(__shape9_act, __stride9_act);
      auto __tensor9_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + __iv_iv_r * 128)), __layout9_act);
      auto __shape10_rhs_s0 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __layout10_rhs_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape10_rhs_s0);
      auto __tensor10_rhs_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s0 + 0), __layout10_rhs_s0);
      if (K % 8 == 0) {
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor9_act, __tensor10_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - __iv_iv_r * 128 < 64 ? K - __iv_iv_r * cute::Int<128>{} : cute::Int<64>{}))); });
        cute::cp_async_fence();
        a_cur.trigger();
      } else {
        choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor9_act, __tensor10_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - __iv_iv_r * 128 < 64 ? K - __iv_iv_r * cute::Int<128>{} : cute::Int<64>{}))); });
        a_cur.trigger();
      }
      a_next.wait();
      __syncthreads();
      { // inner parallel-by: q4_0_wgmma_5120_pipe.co:50.18
        [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
        f16 lhs_f1[32];
        { // apply lhs_f1
          int __frag_iv_i = 0;
          int __frag_iv_j = 0;
          #pragma unroll
          for (int __r = 0; __r < 32; __r += 2) {
            __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
            __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
            const unsigned __qs = (unsigned)*((const unsigned short*)(wq_s + (wcur) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + (__frag_iv_j % 32 % 16 & ~1))));
            const unsigned __v = ((__frag_iv_j % 32 < 16) ? __qs : (__qs >> 4)) & 0x0F0Fu;
            const __half2 __p = __halves2half2(__ushort_as_half((unsigned short)((__v & 0xFu) | 0x6400u)), __ushort_as_half((unsigned short)(((__v >> 8) & 0xFu) | 0x6400u)));
            const __half2 __bias = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));
            const f16 __s = *((f16*)(wq_s + (wcur) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18)));
            const __half2 __w = __hmul2(__hsub2(__p, __bias), __halves2half2(__s, __s));
            lhs_f1[__r] = __low2half(__w);
            lhs_f1[__r + 1] = __high2half(__w);
          }
        } // apply lhs_f1
        warpgroup_fence_operand(acc);
        warpgroup_arrive();
        warpgroup_fence_operand(lhs_f1);
        for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
          auto* __choreo_wgmma_ptr_1_iter = (f16*)((f16*)(rhs_s1) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
          uint64_t __choreo_wgmma_desc_1_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_1_iter);
          cute::SM90::GMMA::MMA_64x128x16_F32F16F16_RS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(reinterpret_cast<const uint32_t*>(lhs_f1 + (__choreo_wgmma_k_iter) * 8)[0], reinterpret_cast<const uint32_t*>(lhs_f1 + (__choreo_wgmma_k_iter) * 8)[1], reinterpret_cast<const uint32_t*>(lhs_f1 + (__choreo_wgmma_k_iter) * 8)[2], reinterpret_cast<const uint32_t*>(lhs_f1 + (__choreo_wgmma_k_iter) * 8)[3], __choreo_wgmma_desc_1_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(acc);
      } // end inner parallel-by
      [[maybe_unused]] auto anon_13 = __iv_iv_r * 2 + 1;
      auto __shape11_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __stride11_act = cute::make_stride(K, cute::Int<1>{});
      auto __layout11_act = cute::make_layout(__shape11_act, __stride11_act);
      auto __tensor11_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + (__iv_iv_r * 2 + 1) * 64)), __layout11_act);
      auto __shape12_rhs_s1 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __layout12_rhs_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape12_rhs_s1);
      auto __tensor12_rhs_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s1 + 0), __layout12_rhs_s1);
      if (K % 8 == 0) {
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor11_act, __tensor12_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - (__iv_iv_r * 2 + 1) * 64 < 64 ? K - (__iv_iv_r * cute::Int<2>{} + cute::Int<1>{}) * cute::Int<64>{} : cute::Int<64>{}))); });
        cute::cp_async_fence();
        a_next.trigger();
      } else {
        choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor11_act, __tensor12_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - (__iv_iv_r * 2 + 1) * 64 < 64 ? K - (__iv_iv_r * cute::Int<2>{} + cute::Int<1>{}) * cute::Int<64>{} : cute::Int<64>{}))); });
        a_next.trigger();
      }
      [[maybe_unused]] auto anon_14 = __iv_iv_r + 1;
      auto __shape13_wq = cute::make_shape(cute::Int<64>{}, cute::Int<72>{});
      auto __stride13_wq = cute::make_stride(cute::Int<2880>{}, cute::Int<1>{});
      auto __layout13_wq = cute::make_layout(__shape13_wq, __stride13_wq);
      auto __tensor13_wq = cute::make_tensor(cute::make_gmem_ptr<unsigned char>((unsigned char*)wq + (blockIdx.x * 184320 + (__iv_iv_r + 1) * 72)), __layout13_wq);
      auto __shape14_wq_s = cute::make_shape(cute::Int<64>{}, cute::Int<72>{});
      auto __stride14_wq_s = cute::make_stride(cute::Int<72>{}, cute::Int<1>{});
      auto __layout14_wq_s = cute::make_layout(__shape14_wq_s, __stride14_wq_s);
      auto __tensor14_wq_s = cute::make_tensor(cute::make_smem_ptr<unsigned char>((unsigned char*)(unsigned char*)wq_s + (wcur)*(4608) + 0), __layout14_wq_s);
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint32_t>, unsigned char>, 64, 2, 1, 36, false, true, false>(__tensor13_wq, __tensor14_wq_s, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (2880 - (__iv_iv_r + 1) * 72 < 72 ? cute::Int<2880>{} - (__iv_iv_r + cute::Int<1>{}) * cute::Int<72>{} : cute::Int<72>{}))); });
      cute::cp_async_fence();
      wq_cur.trigger();
      choreo::rotate(wq_cur, wq_next);
    } // __iv_iv_r
    auto last = ((K + 127) / 128 - 1);
    auto lcur = (1 - (last) % 2);
    wq_cur.wait();
    __syncthreads();
    a_cur.wait();
    __syncthreads();
    { // inner parallel-by: q4_0_wgmma_5120_pipe.co:64.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      f16 lhs_f2[32];
      { // apply lhs_f2
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; __r += 2) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          const unsigned __qs = (unsigned)*((const unsigned short*)(wq_s + (lcur) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + (__frag_iv_j % 32 % 16 & ~1))));
          const unsigned __v = ((__frag_iv_j % 32 < 16) ? __qs : (__qs >> 4)) & 0x0F0Fu;
          const __half2 __p = __halves2half2(__ushort_as_half((unsigned short)((__v & 0xFu) | 0x6400u)), __ushort_as_half((unsigned short)(((__v >> 8) & 0xFu) | 0x6400u)));
          const __half2 __bias = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));
          const f16 __s = *((f16*)(wq_s + (lcur) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18)));
          const __half2 __w = __hmul2(__hsub2(__p, __bias), __halves2half2(__s, __s));
          lhs_f2[__r] = __low2half(__w);
          lhs_f2[__r + 1] = __high2half(__w);
        }
      } // apply lhs_f2
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      warpgroup_fence_operand(lhs_f2);
      for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
        auto* __choreo_wgmma_ptr_2_iter = (f16*)((f16*)(rhs_s0) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
        uint64_t __choreo_wgmma_desc_2_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_2_iter);
        cute::SM90::GMMA::MMA_64x128x16_F32F16F16_RS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(reinterpret_cast<const uint32_t*>(lhs_f2 + (__choreo_wgmma_k_iter) * 8)[0], reinterpret_cast<const uint32_t*>(lhs_f2 + (__choreo_wgmma_k_iter) * 8)[1], reinterpret_cast<const uint32_t*>(lhs_f2 + (__choreo_wgmma_k_iter) * 8)[2], reinterpret_cast<const uint32_t*>(lhs_f2 + (__choreo_wgmma_k_iter) * 8)[3], __choreo_wgmma_desc_2_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    } // end inner parallel-by
    [[maybe_unused]] auto anon_15 = ((last) * 2);
    auto __shape15_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride15_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout15_act = cute::make_layout(__shape15_act, __stride15_act);
    auto __tensor15_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + ((last) * 128 + K * blockIdx.y * 128)), __layout15_act);
    auto __shape16_rhs_s0 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout16_rhs_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape16_rhs_s0);
    auto __tensor16_rhs_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s0 + 0), __layout16_rhs_s0);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor15_act, __tensor16_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - ((K + 127) / 128 - 1) * 128 < 64 ? K - ((K + cute::Int<127>{}) / cute::Int<128>{} - 1) * cute::Int<128>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_cur.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor15_act, __tensor16_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - ((K + 127) / 128 - 1) * 128 < 64 ? K - ((K + cute::Int<127>{}) / cute::Int<128>{} - 1) * cute::Int<128>{} : cute::Int<64>{}))); });
      a_cur.trigger();
    }
    a_next.wait();
    __syncthreads();
    { // inner parallel-by: q4_0_wgmma_5120_pipe.co:73.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      f16 lhs_f3[32];
      { // apply lhs_f3
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; __r += 2) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          const unsigned __qs = (unsigned)*((const unsigned short*)(wq_s + (lcur) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + (__frag_iv_j % 32 % 16 & ~1))));
          const unsigned __v = ((__frag_iv_j % 32 < 16) ? __qs : (__qs >> 4)) & 0x0F0Fu;
          const __half2 __p = __halves2half2(__ushort_as_half((unsigned short)((__v & 0xFu) | 0x6400u)), __ushort_as_half((unsigned short)(((__v >> 8) & 0xFu) | 0x6400u)));
          const __half2 __bias = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));
          const f16 __s = *((f16*)(wq_s + (lcur) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18)));
          const __half2 __w = __hmul2(__hsub2(__p, __bias), __halves2half2(__s, __s));
          lhs_f3[__r] = __low2half(__w);
          lhs_f3[__r + 1] = __high2half(__w);
        }
      } // apply lhs_f3
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      warpgroup_fence_operand(lhs_f3);
      for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
        auto* __choreo_wgmma_ptr_3_iter = (f16*)((f16*)(rhs_s1) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
        uint64_t __choreo_wgmma_desc_3_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_3_iter);
        cute::SM90::GMMA::MMA_64x128x16_F32F16F16_RS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(reinterpret_cast<const uint32_t*>(lhs_f3 + (__choreo_wgmma_k_iter) * 8)[0], reinterpret_cast<const uint32_t*>(lhs_f3 + (__choreo_wgmma_k_iter) * 8)[1], reinterpret_cast<const uint32_t*>(lhs_f3 + (__choreo_wgmma_k_iter) * 8)[2], reinterpret_cast<const uint32_t*>(lhs_f3 + (__choreo_wgmma_k_iter) * 8)[3], __choreo_wgmma_desc_3_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    } // end inner parallel-by
    [[maybe_unused]] auto anon_16 = ((last) * 2 + 1);
    auto __shape17_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride17_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout17_act = cute::make_layout(__shape17_act, __stride17_act);
    auto __tensor17_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (((last) * 2 + 1) * 64 + K * blockIdx.y * 128)), __layout17_act);
    auto __shape18_rhs_s1 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout18_rhs_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape18_rhs_s1);
    auto __tensor18_rhs_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s1 + 0), __layout18_rhs_s1);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor17_act, __tensor18_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - (((K + 127) / 128 - 1) * 2 + 1) * 64 < 64 ? K - (((K + cute::Int<127>{}) / cute::Int<128>{} - 1) * cute::Int<2>{} + cute::Int<1>{}) * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_next.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor17_act, __tensor18_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - (((K + 127) / 128 - 1) * 2 + 1) * 64 < 64 ? K - (((K + cute::Int<127>{}) / cute::Int<128>{} - 1) * cute::Int<2>{} + cute::Int<1>{}) * cute::Int<64>{} : cute::Int<64>{}))); });
      a_next.trigger();
    }
    choreo::rotate(wq_cur, wq_next);
    auto last_stage = ((last) % 2);
    wq_cur.wait();
    __syncthreads();
    a_cur.wait();
    __syncthreads();
    { // inner parallel-by: q4_0_wgmma_5120_pipe.co:84.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      f16 lhs_f4[32];
      { // apply lhs_f4
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; __r += 2) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          const unsigned __qs = (unsigned)*((const unsigned short*)(wq_s + (last_stage) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + (__frag_iv_j % 32 % 16 & ~1))));
          const unsigned __v = ((__frag_iv_j % 32 < 16) ? __qs : (__qs >> 4)) & 0x0F0Fu;
          const __half2 __p = __halves2half2(__ushort_as_half((unsigned short)((__v & 0xFu) | 0x6400u)), __ushort_as_half((unsigned short)(((__v >> 8) & 0xFu) | 0x6400u)));
          const __half2 __bias = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));
          const f16 __s = *((f16*)(wq_s + (last_stage) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18)));
          const __half2 __w = __hmul2(__hsub2(__p, __bias), __halves2half2(__s, __s));
          lhs_f4[__r] = __low2half(__w);
          lhs_f4[__r + 1] = __high2half(__w);
        }
      } // apply lhs_f4
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      warpgroup_fence_operand(lhs_f4);
      for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
        auto* __choreo_wgmma_ptr_4_iter = (f16*)((f16*)(rhs_s0) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
        uint64_t __choreo_wgmma_desc_4_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_4_iter);
        cute::SM90::GMMA::MMA_64x128x16_F32F16F16_RS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(reinterpret_cast<const uint32_t*>(lhs_f4 + (__choreo_wgmma_k_iter) * 8)[0], reinterpret_cast<const uint32_t*>(lhs_f4 + (__choreo_wgmma_k_iter) * 8)[1], reinterpret_cast<const uint32_t*>(lhs_f4 + (__choreo_wgmma_k_iter) * 8)[2], reinterpret_cast<const uint32_t*>(lhs_f4 + (__choreo_wgmma_k_iter) * 8)[3], __choreo_wgmma_desc_4_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    } // end inner parallel-by
    a_next.wait();
    __syncthreads();
    { // inner parallel-by: q4_0_wgmma_5120_pipe.co:92.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      f16 lhs_f5[32];
      { // apply lhs_f5
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; __r += 2) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          const unsigned __qs = (unsigned)*((const unsigned short*)(wq_s + (last_stage) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + (__frag_iv_j % 32 % 16 & ~1))));
          const unsigned __v = ((__frag_iv_j % 32 < 16) ? __qs : (__qs >> 4)) & 0x0F0Fu;
          const __half2 __p = __halves2half2(__ushort_as_half((unsigned short)((__v & 0xFu) | 0x6400u)), __ushort_as_half((unsigned short)(((__v >> 8) & 0xFu) | 0x6400u)));
          const __half2 __bias = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));
          const f16 __s = *((f16*)(wq_s + (last_stage) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18)));
          const __half2 __w = __hmul2(__hsub2(__p, __bias), __halves2half2(__s, __s));
          lhs_f5[__r] = __low2half(__w);
          lhs_f5[__r + 1] = __high2half(__w);
        }
      } // apply lhs_f5
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      warpgroup_fence_operand(lhs_f5);
      for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
        auto* __choreo_wgmma_ptr_5_iter = (f16*)((f16*)(rhs_s1) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
        uint64_t __choreo_wgmma_desc_5_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_5_iter);
        cute::SM90::GMMA::MMA_64x128x16_F32F16F16_RS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(reinterpret_cast<const uint32_t*>(lhs_f5 + (__choreo_wgmma_k_iter) * 8)[0], reinterpret_cast<const uint32_t*>(lhs_f5 + (__choreo_wgmma_k_iter) * 8)[1], reinterpret_cast<const uint32_t*>(lhs_f5 + (__choreo_wgmma_k_iter) * 8)[2], reinterpret_cast<const uint32_t*>(lhs_f5 + (__choreo_wgmma_k_iter) * 8)[3], __choreo_wgmma_desc_5_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    } // end inner parallel-by
  }
  float* output_s = (float*)(anon_17 + 0);
  // Post-generation repair (folded transposed store): 129-float rows, so the
  // padded 33024 B tile reaches 256 B into wq_s. The barrier orders the last
  // dequant applies' staged reads before the tile's writes.
  __syncthreads();
  auto __shape19_output_s = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride19_output_s = cute::make_stride(cute::Int<129>{}, cute::Int<1>{});
  auto __layout19_output_s = cute::make_layout(__shape19_output_s, __stride19_output_s);
  auto __tensor19_output_s = cute::make_tensor(cute::make_smem_ptr<float>((float*)output_s + 0), __layout19_output_s);
  store_fragment_d<CUTE_WGMMA_M64K16, 128>(__tensor19_output_s, reinterpret_cast<float*>(acc));
  __syncthreads();
  if (fold) {
    // Post-generation repair (folded transposed store): one token's 64 output
    // rows are 16 float4s, so a warp stores two contiguous 256 B runs. The arm
    // only passes fold for the 12288x5120 row at the 128-token tile (M % 64 ==
    // 0, N == 128), so the tile covers every row without a predicate.
    const int fold_out = (threadIdx.x % 16) * 4;
    const int fold_token = threadIdx.x / 16;
    #pragma unroll
    for (int fold_t = 0; fold_t < 128; fold_t += 8) {
      const int token = fold_t + fold_token;
      const float4 value = make_float4(output_s[(fold_out + 0) * 129 + token],
                                       output_s[(fold_out + 1) * 129 + token],
                                       output_s[(fold_out + 2) * 129 + token],
                                       output_s[(fold_out + 3) * 129 + token]);
      *reinterpret_cast<float4*>(
          output +
          (static_cast<long>(blockIdx.y) * 128 + token) * M +
          blockIdx.x * 64 + fold_out) = value;
    }
  } else {
  auto __shape20_output_s = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride20_output_s = cute::make_stride(cute::Int<129>{}, cute::Int<1>{});
  auto __layout20_output_s = cute::make_layout(__shape20_output_s, __stride20_output_s);
  auto __tensor20_output_s = cute::make_tensor(cute::make_smem_ptr<float>((float*)output_s + 0), __layout20_output_s);
  auto __shape21_output = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride21_output = cute::make_stride(N, cute::Int<1>{});
  auto __layout21_output = cute::make_layout(__shape21_output, __stride21_output);
  auto __tensor21_output = cute::make_tensor(cute::make_gmem_ptr<float>((float*)output + (N * blockIdx.x * 64 + blockIdx.y * 128)), __layout21_output);
  choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<32>, float>, 1, 128, 4, 1, false, true, false>(__tensor20_output_s, __tensor21_output, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}))); });
  }
  __syncthreads();
  } // end parallel-by
}

void q4_0_wgmma_5120_pipe(const choreo::spanned_view<choreo::u8, 2> & wq, const choreo::spanned_view<choreo::f16, 2> & wd, const choreo::spanned_view<choreo::f16, 2> & act, const choreo::spanned_view<choreo::f32, 2> & output) {
  __choreo_check_cuda_environment__();
  auto &K = act.shape()[1];
  auto &M = wq.shape()[0];
  auto &N = act.shape()[0];
  choreo::runtime_check(wq.shape()[1] == 2880, "shape inconsistent on the 1st parameter ('wq', dim: 1): expect: 2880, but got " + std::to_string(wq.shape()[1]) + ".");
  choreo::runtime_check(wd.shape()[1] == 1440, "shape inconsistent on the 2nd parameter ('wd', dim: 1): expect: 1440, but got " + std::to_string(wd.shape()[1]) + ".");
  choreo::runtime_check(wq.shape()[0] == wd.shape()[0], "The shapes of the 1st parameter (dim: 0) and the 2nd parameter (dim: 0) are inconsistent.");
  choreo::runtime_check(wd.shape()[0] == output.shape()[0], "The shapes of the 2nd parameter (dim: 0) and the 4th parameter (dim: 0) are inconsistent.");
  choreo::runtime_check(act.shape()[0] == output.shape()[1], "The shapes of the 3rd parameter (dim: 0) and the 4th parameter (dim: 1) are inconsistent.");

  choreo::runtime_check(((static_cast<long long>(M) + 63LL) / 64LL > 0LL), "The 1st bound item of parallelby is invalid: should be greater than 0, q4_0_wgmma_5120_pipe.co:28.13");
  choreo::runtime_check(((static_cast<long long>(N) + 127LL) / 128LL > 0LL), "The 2nd bound item of parallelby is invalid: should be greater than 0, q4_0_wgmma_5120_pipe.co:28.22");
  choreo::runtime_check(((static_cast<long long>(K) + 127LL) / 128LL != 0LL), "zero is detected for the 1st dim of the mdspan inside the with-in statement, q4_0_wgmma_5120_pipe.co:32.20");
  dim3 __q4_0_wgmma_5120_pipe_gdims0(((M + 63) / 64), ((N + 127) / 128), 1);
  dim3 __q4_0_wgmma_5120_pipe_bdims0(128, 1, 1);
  __choreo_device_q4_0_wgmma_5120_pipe<<<__q4_0_wgmma_5120_pipe_gdims0, __q4_0_wgmma_5120_pipe_bdims0, __q4_0_wgmma_5120_pipe_bdims0.x / 32 * (int)sizeof(choreo::future_ring<6>) + (128 - 1)>>>(wq.data(), wd.data(), act.data(), output.data(), K, M, N);
  choreo::abend_true(cudaDeviceSynchronize());
}




