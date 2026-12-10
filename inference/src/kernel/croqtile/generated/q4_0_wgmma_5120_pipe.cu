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
// Post-generation repair (three-slot prefetch): the pipelined body is rewritten
// by hand, as in the 17408 f16-partials siblings. Chunk c (16 KB activation)
// lives in slot c % 3 and the wq stage s (4608 B of 72-byte rows) in slot
// s % 3, with the copies issued two chunks ahead and one cp.async group per
// step, so choreo futures and the future_ring init are dropped for this
// artifact. Static smem is 62976 B, three (16384 + 4608) B slots; the dequant,
// the split range, the folded transposed store and the rest of the epilogue are
// unchanged, so the emitted values stay bitwise. Reapply after regeneration.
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
  { // parallel-by: q4_0_wgmma_5120_pipe.co:28.12
  // Post-generation repair (three-slot prefetch): chunk c (one 64-K activation
  // tile, 16 KB) lives in slot c % 3 and the wq stage s (two chunks, 4608 B of
  // 72-byte rows) in slot s % 3, with the copies issued two chunks ahead and one
  // cp.async group per step, so the emitted future_ring<6> handshake and its
  // init repair are gone for this artifact (see the header entry). 3 x (16384 +
  // 4608) B.
  __shared__ alignas(1024) unsigned char anon_17[62976];
  unsigned char* wq_s = (unsigned char*)(anon_17 + 49152);
  float acc[64];
  float __frag_init_val0 = 0.000000f;
  for (int idx = 0; idx < 64; ++idx)
    acc[idx] = __frag_init_val0;
  // stage s: 64 rows x 72 packed bytes into wq slot s % 3; rows past M are
  // zero-filled (M is a runtime argument on this arm)
  auto load_wq = [&](int s) {
    auto __shape_wq = cute::make_shape(cute::Int<64>{}, cute::Int<72>{});
    auto __tensor_wq = cute::make_tensor(cute::make_gmem_ptr<unsigned char>((unsigned char*)wq + (blockIdx.x * 184320 + s * 72)), cute::make_layout(__shape_wq, cute::make_stride(cute::Int<2880>{}, cute::Int<1>{})));
    auto __tensor_wq_s = cute::make_tensor(cute::make_smem_ptr<unsigned char>((unsigned char*)wq_s + (s % 3) * 4608), cute::make_layout(__shape_wq, cute::make_stride(cute::Int<72>{}, cute::Int<1>{})));
    choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint32_t>, unsigned char>, 64, 2, 1, 36, false, true, false>(__tensor_wq, __tensor_wq_s, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((M - blockIdx.x * 64 < 64 ? M - blockIdx.x * cute::Int<64>{} : cute::Int<64>{}), (2880 - s * 72 < 72 ? cute::Int<2880>{} - s * cute::Int<72>{} : cute::Int<72>{}))); });
  };
  {
    const int kStages = (K + 127) / 128;
    const int kChunks = 2 * kStages;
    auto rhs_slot = [&](int c) -> f16* { return (f16*)(anon_17 + (c % 3) * 16384); };
    // chunk c: 128 tokens x 64 K of activation into slot c % 3; the bounds are
    // the emitted ones, so a short N or K tail still zero-fills as before
    auto load_act = [&](int c) {
      auto __tensor_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + c * 64)), cute::make_layout(cute::make_shape(cute::Int<128>{}, cute::Int<64>{}), cute::make_stride(K, cute::Int<1>{})));
      auto __tensor_rhs = cute::make_tensor(cute::make_smem_ptr<f16>(rhs_slot(c) + 0), cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, cute::make_shape(cute::Int<128>{}, cute::Int<64>{})));
      if (K % 8 == 0) {
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor_act, __tensor_rhs, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - c * 64 < 64 ? K - c * cute::Int<64>{} : cute::Int<64>{}))); });
      } else {
        choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor_act, __tensor_rhs, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - blockIdx.y * 128 < 128 ? N - blockIdx.y * cute::Int<128>{} : cute::Int<128>{}), (K - c * 64 < 64 ? K - c * cute::Int<64>{} : cute::Int<64>{}))); });
      }
    };
    // dequant chunk c's half (byte offset 0 or 36) of wq stage c / 2 and run its
    // wgmma; the 18-byte block carries its scale at +0 and its 16 qs bytes at +2
    auto compute = [&](int c) {
      const int st = c / 2;
      const int off = (c % 2) * 36;
      f16* rhs = rhs_slot(c);
      f16 lhs[32];
      { // apply lhs
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; __r += 2) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          const unsigned __qs = (unsigned)*((const unsigned short*)(wq_s + (st % 3) * 4608 + (__frag_iv_i * 72) + (off + __frag_iv_j / 32 * 18 + 2 + (__frag_iv_j % 32 % 16 & ~1))));
          const unsigned __v = ((__frag_iv_j % 32 < 16) ? __qs : (__qs >> 4)) & 0x0F0Fu;
          const __half2 __p = __halves2half2(__ushort_as_half((unsigned short)((__v & 0xFu) | 0x6400u)), __ushort_as_half((unsigned short)(((__v >> 8) & 0xFu) | 0x6400u)));
          const __half2 __bias = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));
          const f16 __s = *((f16*)(wq_s + (st % 3) * 4608 + (__frag_iv_i * 72) + (off + __frag_iv_j / 32 * 18)));
          const __half2 __w = __hmul2(__hsub2(__p, __bias), __halves2half2(__s, __s));
          lhs[__r] = __low2half(__w);
          lhs[__r + 1] = __high2half(__w);
        }
      } // apply lhs
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      warpgroup_fence_operand(lhs);
      for (int __choreo_wgmma_k_iter = 0; __choreo_wgmma_k_iter < 4; ++__choreo_wgmma_k_iter) {
        auto* __choreo_wgmma_ptr_iter = (f16*)((f16*)(rhs) + (((__choreo_wgmma_k_iter) * 16 & 63) + ((__choreo_wgmma_k_iter) * 16 / 64) * 8192));
        uint64_t __choreo_wgmma_desc_iter = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_iter);
        cute::SM90::GMMA::MMA_64x128x16_F32F16F16_RS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(reinterpret_cast<const uint32_t*>(lhs + (__choreo_wgmma_k_iter) * 8)[0], reinterpret_cast<const uint32_t*>(lhs + (__choreo_wgmma_k_iter) * 8)[1], reinterpret_cast<const uint32_t*>(lhs + (__choreo_wgmma_k_iter) * 8)[2], reinterpret_cast<const uint32_t*>(lhs + (__choreo_wgmma_k_iter) * 8)[3], __choreo_wgmma_desc_iter, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    };
    // Prologue: groups for steps -4..-1, so each step waits on the group two
    // steps back. Empty groups keep the wait count fixed at the tail.
    load_wq(0);
    cute::cp_async_fence();
    cute::cp_async_fence();
    load_act(0);
    load_wq(1);
    cute::cp_async_fence();
    load_act(1);
    cute::cp_async_fence();
    for (int c = 0; c < kChunks; ++c) {
      // slot (c + 2) % 3 was last read by chunk c - 1, finished before the
      // barrier closing step c - 1; wq stage c / 2 + 2 reuses the slot of
      // stage c / 2 - 1, which the same argument covers.
      if (c + 2 < kChunks) load_act(c + 2);
      if (c % 2 == 0 && c / 2 + 2 < kStages) load_wq(c / 2 + 2);
      cute::cp_async_fence();
      cute::cp_async_wait<2>();
      __syncthreads();
      compute(c);
      __syncthreads();
    }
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




