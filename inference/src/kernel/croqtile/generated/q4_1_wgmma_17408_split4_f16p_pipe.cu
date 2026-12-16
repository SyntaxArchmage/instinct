// Generated artifact by CroqTile (choreo 1.0.8.pre-beta) -- do not edit.
// CroqTile: Apache-2.0 with CHOREO exceptions; CUTLASS: BSD-3-Clause.
// Source: q4_1_wgmma_17408_split4_f16p_pipe.co (sha256 4f6e7a5713d74cba35104745cf829b0fcfce6f627ad93d609a47c445154e30cf)
// Command: choreo -es -t cute -arch=sm_90a q4_1_wgmma_17408_split4_f16p_pipe.co -o generated/q4_1_wgmma_17408_split4_f16p_pipe.cu
// Post-generation repair: choreo 1.0.8.pre-beta emits future_ring<6> sized and
// initialized for one 32-thread group (threadIdx.x <= 1, 8+127 dynamic shared
// bytes), but the 128-thread block indexes the ring by __CHOREO_GROUP_ID__ =
// threadIdx.x / 32, so warps 2-3 would use uninitialized slots. The emitted
// file is repaired to initialize one slot per warp (threadIdx.x <= blockDim.x /
// 32 - 1) and to launch with blockDim.x / 32 * sizeof(future_ring<6>) + 127
// dynamic shared bytes (32 + 127 for four warps). The kernel also carries a
// three-block launch bound: the natural register count allows two blocks per
// SM, so the 320-block split4 launch pays two waves; at 168 registers the
// bound puts it in one wave. The f16 output tile uses a 136-f16 (272 B) row
// stride through the local store_fragment_d_stmatrix_f32_f16_strided_q4_1_17408 helper so the stmatrix epilogue loses
// its 8-way bank conflict (17,408 B at anon_18 + 0, reusing the activation
// arena), and the shared->global tiled copy reads the same logical [64, 128]
// layout from the 136-stride tile. Global layout, arithmetic and partials are
// unchanged. Reapply after regeneration.
// Post-generation repair (shape pin): the arm's 4-way f16-partials route only
// reaches this artifact at in_dim 17408 and the 128-token tile (seq ==
// kSplitSeq, the activation is padded), and the Q4_1 arm requires
// out_dim % 64 == 0, so K and N are compile-time constants here. The kernel
// keeps the three shape parameter slots so the arm's launch is unchanged, but
// K and N are unnamed and the pinned constants shadow them: ptxas then folds
// the split pair bound (K+127)/512, the [N, K] activation stride and copy
// coordinates, the token-block store term, the K % 8 == 0 predicate and the
// dead AutoVectorizingCopyWithAssumedAlignment fallback. M stays a runtime
// argument because the arm passes other out_dims through this branch. The
// dequant, the split range and the store layout are untouched, so the f16
// partials stay bitwise. Reapply after regeneration.
// Post-generation repair (stage-sourced scales): the emitted dequant reads
// each 32-value block's two f16 words from the global wd/wm views (six sites,
// one per fragment apply). The same 20-byte block (2 B scale + 2 B min + 16 B
// qs) is already copied into wq_s by the cp.async stage, so the repair reads
// the scale and the min at the head of the staged block the qs byte next to it
// uses: stage*5120 + i*80 + (j/32)*20, +40 for the second half, min at +2.
// Same bits and same multiply order, so the f16 partials stay bitwise.
// Reapply after regeneration.
// Post-generation repair (coalesced wq stage copy): the emitted copy took two
// threads per strided row through tiled_copy's threadIdx slice (geometry
// 64,2,1,40), so a warp instruction touched 16 rows 10880 bytes apart and every
// lane landed in its own 32-byte sector -- ncu read 19.81 load sectors per
// request against a 3-sector ideal for an 80-byte row. The stage is rewritten
// as a cooperative mapping over the tile's 640 atom slots (ten 8-byte atoms per
// row; slot = pass * 128 + threadIdx.x, row = slot / 10, atom = slot % 10, five
// passes), so ten consecutive lanes cover one row and a warp covers three whole
// rows in nine sectors instead of 32. This is the repair the 17408 Q4_0 down
// sibling already carries, applied at all three sites; the future/ring
// bookkeeping and the cp_async_fence()/trigger() pair stay outside the copy
// itself. Atoms stay 8 bytes, the shared layout, the 20-byte block decode and
// the staged bytes are unchanged, and every row start stays 8-byte aligned
// (gmem row stride 10880, block offset 80, gmem block base 696320, shared stage
// stride 5120 and row 80), so the f16 partials stay bitwise. Two bounds are
// provably constant and were dropped: the column predicate 10880 - anon * 80 is
// 80 for every reachable anon (max 135, so 10880 - 10800 = 80), and the rows
// bound is predicated per atom instead of through elem_less, which is the same
// ZFILL zero-byte-copy semantics as before (out_dim is a multiple of 64, so the
// rows bound is the full 64 on every launch). Reapply after regeneration.
// Post-generation repair (three-slot prefetch): the pipelined body is rewritten
// by hand, as in the 17408 Q4_0 down sibling. Chunk c (16 KB activation) lives
// in slot c % 3 and the wq stage s (5120 B) in slot s % 3, with the copies
// issued two chunks ahead and one cp.async group per step, so choreo futures and
// the future_ring init are dropped for this artifact. Static smem is 64512 B,
// three (16384 + 5120) B slots; the dequant, the split range and the store
// layout are unchanged, so the f16 partials stay bitwise. Reapply after
// regeneration.
// Post-generation repair (programmatic dependent launch): chain_wait() is
// inserted before the kernel's first global access and chain_trigger() after
// its last partial store, so the arm can launch this row through
// cuda::launch_chain and have it start into the combined output's drain while
// the successor starts into this grid's. Both are no-ops on an unchained
// launch, so the plain launch sites keep their exact behaviour. Reapply after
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

// Q4_1 linear, WGMMA arm specialized to in_dim = 17408 with a 4-way split-K
// and f16 partials (27B MLP down on the 8 Q4_1 blocks), pipelined: two 128-K
// stages of qs bytes
// and activations are copied asynchronously, so the next stage overlaps the
// current dequant + WGMMA. The Q4_1 block is the Q4_0 layout plus a per-block
// min (20 bytes: d, m, 16 nibble bytes), so the dequant stays in the fragment
// as d * q + m: qs and the two f16 scales ride the same packed buffer, wm is
// one word after wd, and the qs bytes start at byte 4 of each block.
// Each block_k owns exactly cdiv(cdiv(K, TILE_K), SPLIT) K tiles, i.e. whole
// 128-K pairs, and iterates only that pair range; the activation copy uses the
// full [N, K] stride through an explicit tile index rather than a narrowed
// chunk bound, which would change the 64-element activation stride. The first
// and last stages are peeled so the steady-state loop can swap the two future
// handles without clamping an out-of-range prefetch.
// Writes f16 partials in [split, out_dim, tokens] order (the f32 accumulator
// tile is converted once on the store). Kernel-only:
// linear_arm.cu owns the launch, workspace and combine. Regenerate with choreo
// (see generated/q4_1_wgmma_17408_split4_f16p_pipe.cu's provenance header,
// which
// also records the post-generation repairs this source requires).
#define GK 17408
#define BK 32
#define KH (GK * 20 / BK)
#define S10 (GK * 10 / BK)
#define STAGE_K (2 * 64)
#define STAGE_BYTES (20 * STAGE_K / BK)

// Local f32->f16 stmatrix store with an explicit shared row stride: the output
// tile is padded to 136 f16 per row so the eight 16-row stmatrix fragments land
// on disjoint banks. The conversion and register packing match choreo's
// store_fragment_d_stmatrix_f32_f16; only the row stride changes.
template <class MMA, int N, int Stride>
__device__ static inline void store_fragment_d_stmatrix_f32_f16_strided_q4_1_17408(
    f16* d_base_ptr, float* const d) {
  static_assert(N % 16 == 0,
                "strided stmatrix store requires N divisible by 16");
  static_assert(Stride >= N, "padded stride must cover the logical columns");
  int tid = threadIdx.x % 128;
  int lane = tid % 32;
  int warp = tid / 32;
  uint32_t d_base_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(d_base_ptr));
  constexpr int w_iters = N / 16;
  constexpr uint32_t kStepBytes = static_cast<uint32_t>(16 * sizeof(f16));
  uint32_t lane_offset =
      static_cast<uint32_t>((lane % 8) * Stride + (lane / 16) * Stride * 8 +
                            (lane & 8));
  uint32_t addr = d_base_addr +
                  static_cast<uint32_t>((warp * 16 * Stride) * sizeof(f16)) +
                  lane_offset * sizeof(f16);
#pragma unroll
  for (int w = 0; w < w_iters; ++w) {
    int base = w * 8;
    f16 v0 = utils::from_f32<f16>(d[base + 0]);
    f16 v1 = utils::from_f32<f16>(d[base + 1]);
    f16 v2 = utils::from_f32<f16>(d[base + 2]);
    f16 v3 = utils::from_f32<f16>(d[base + 3]);
    f16 v4 = utils::from_f32<f16>(d[base + 4]);
    f16 v5 = utils::from_f32<f16>(d[base + 5]);
    f16 v6 = utils::from_f32<f16>(d[base + 6]);
    f16 v7 = utils::from_f32<f16>(d[base + 7]);
    uint32_t r0 = static_cast<uint32_t>(bitcast_uint(v0)) |
                  (static_cast<uint32_t>(bitcast_uint(v1)) << 16);
    uint32_t r1 = static_cast<uint32_t>(bitcast_uint(v4)) |
                  (static_cast<uint32_t>(bitcast_uint(v5)) << 16);
    uint32_t r2 = static_cast<uint32_t>(bitcast_uint(v2)) |
                  (static_cast<uint32_t>(bitcast_uint(v3)) << 16);
    uint32_t r3 = static_cast<uint32_t>(bitcast_uint(v6)) |
                  (static_cast<uint32_t>(bitcast_uint(v7)) << 16);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], "
                 "{%1, %2, %3, %4};\n"
                 :
                 : "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3));
    addr += kStepBytes;
  }
}

__global__ void __launch_bounds__(128, 3) __choreo_device_q4_1_wgmma_17408_split4_f16p_pipe(unsigned char * wq, f16 * wd, f16 * wm, f16 * act, f16 * output, unsigned /*K*/, unsigned M, unsigned /*N*/) {
  instinct::kernel::cuda::chain_wait();
  // Post-generation repair (shape pin): the 4-way f16-partials route only
  // reaches this artifact through `splits == 4 && in_dim == 17408` at the
  // 128-token tile, so the K and N parameter slots are unnamed above and these
  // constants carry the shape from here on. M stays a runtime argument because
  // the arm passes other out_dims through this branch.
  constexpr unsigned K = 17408;
  constexpr unsigned N = 128;
  // This block's K-split range: kStages stage rows of 512 K each, and every
  // stage is two 64-K chunks, so the chunk base is twice the stage base.
  constexpr int kStages = (K + 127) / 512;
  const int base = blockIdx.z * kStages;
  { // parallel-by: q4_1_wgmma_17408_split4_f16p_pipe.co:39.12
  // Post-generation repair (three-slot prefetch): chunk c (one 64-K activation
  // tile, 16 KB) lives in slot c % 3 and the wq stage s (two chunks, 5120 B) in
  // slot s % 3, with the copies issued two chunks ahead and one cp.async group
  // per step, so the emitted future_ring<6> handshake and its init are gone for
  // this artifact (see the header entry). 3 x (16384 + 5120) B.
  __shared__ alignas(1024) unsigned char anon_18[64512];
  unsigned char* wq_s = (unsigned char*)(anon_18 + 49152);
  float acc[64];
  float __frag_init_val0 = 0.000000f;
  for (int idx = 0; idx < 64; ++idx)
    acc[idx] = __frag_init_val0;
  // Post-generation repair (coalesced wq stage copy): see the header entry.
  // Consecutive lanes cover consecutive 8-byte atom slots, so a warp instruction
  // spans three whole rows in nine sectors instead of one lane per row in 32.
  auto load_wq = [&](int s) {
    const unsigned rows = M - blockIdx.x * 64 < 64 ? M - blockIdx.x * 64 : 64;
    const unsigned char* gsrc =
        (unsigned char*)wq + (blockIdx.x * 696320 + (base + s) * 80);
    unsigned char* sdst = wq_s + (s % 3) * 5120;
    for (int pass = 0; pass < 5; ++pass) {
      const int slot = pass * 128 + static_cast<int>(threadIdx.x);
      const int row = slot / 10;
      const int atom = slot - row * 10;
      cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint64_t, cute::uint64_t>::copy(
          *reinterpret_cast<const cute::uint64_t*>(gsrc + row * 10880 + atom * 8),
          *reinterpret_cast<cute::uint64_t*>(sdst + row * 80 + atom * 8),
          row < static_cast<int>(rows));
    }
  };
  {
    constexpr int kChunks = 2 * kStages;
    auto rhs_slot = [&](int c) -> f16* { return (f16*)(anon_18 + (c % 3) * 16384); };
    // chunk c: 128 tokens x 64 K of activation into slot c % 3; N is pinned to
    // the 128-token tile and K to 17408, so every copy bound is full
    auto load_act = [&](int c) {
      auto __tensor_g = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * blockIdx.y * 128 + (2 * base + c) * 64)), cute::make_layout(cute::make_shape(cute::Int<128>{}, cute::Int<64>{}), cute::make_stride(K, cute::Int<1>{})));
      auto __tensor_s = cute::make_tensor(cute::make_smem_ptr<f16>(rhs_slot(c) + 0), cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, cute::make_shape(cute::Int<128>{}, cute::Int<64>{})));
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor_g, __tensor_s, [](const auto&) { return true; });
    };
    // dequant chunk c's half (byte offset 0 or 40) of wq stage c / 2 and run its
    // wgmma; the 20-byte block carries its scale at +0, its min at +2 and its 16
    // qs bytes at +4, and the staged copy moved all of them.
    auto compute = [&](int c) {
      const int st = c / 2;
      const int off = (c % 2) * 40;
      f16* rhs = rhs_slot(c);
      f16 lhs[32];
      { // apply lhs
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; ++__r) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          lhs[__r] = *((f16*)(wq_s + (st % 3) * 5120 + (__frag_iv_i * 80) + (off + __frag_iv_j / 32 * 20))) * choreo::f32_to_f16(static_cast<float>(__frag_iv_j % 32 < 16 ? static_cast<int>(*((unsigned char*)wq_s + (st % 3)*(5120) + (__frag_iv_i * 80) + (off + __frag_iv_j / 32 * 20 + 4 + __frag_iv_j % 32 % 16))) % 16 : static_cast<int>(*((unsigned char*)wq_s + (st % 3)*(5120) + (__frag_iv_i * 80) + (off + __frag_iv_j / 32 * 20 + 4 + __frag_iv_j % 32 % 16))) / 16)) + *((f16*)(wq_s + (st % 3) * 5120 + (__frag_iv_i * 80) + (off + __frag_iv_j / 32 * 20 + 2)));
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
  f16* output_s = (f16*)(anon_18 + 0);
  store_fragment_d_stmatrix_f32_f16_strided_q4_1_17408<CUTE_WGMMA_M64K16, 128, 136>(
      output_s, reinterpret_cast<float*>(acc));
  __syncthreads();
  auto __shape20_output_s = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride20_output_s = cute::make_stride(cute::Int<136>{}, cute::Int<1>{});
  auto __layout20_output_s = cute::make_layout(__shape20_output_s, __stride20_output_s);
  auto __tensor20_output_s = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)output_s + 0), __layout20_output_s);
  auto __shape21_output = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride21_output = cute::make_stride(cute::Int<128>{}, cute::Int<1>{});
  auto __layout21_output = cute::make_layout(__shape21_output, __stride21_output);
  auto __tensor21_output = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)output + (M * N * blockIdx.z + M / ((M + 63) / 64) * (N * blockIdx.x) + N / ((N + 127) / 128) * blockIdx.y)), __layout21_output);
  choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, f16>, 8, 16, 1, 8, false, false, false>(__tensor20_output_s, __tensor21_output, [](const auto&) { return true; });
  __syncthreads();
  // The last partial store is issued; let the next chained kernel start while
  // this grid drains. No-op on an unchained launch.
  instinct::kernel::cuda::chain_trigger();
  } // end parallel-by
}

void q4_1_wgmma_17408_split4_f16p_pipe(const choreo::spanned_view<choreo::u8, 2> & wq, const choreo::spanned_view<choreo::f16, 2> & wd, const choreo::spanned_view<choreo::f16, 2> & wm, const choreo::spanned_view<choreo::f16, 2> & act, const choreo::spanned_view<choreo::f16, 3> & output) {
  __choreo_check_cuda_environment__();
  auto &K = act.shape()[1];
  auto &M = wq.shape()[0];
  auto &N = act.shape()[0];
  choreo::runtime_check(wq.shape()[1] == 10880, "shape inconsistent on the 1st parameter ('wq', dim: 1): expect: 10880, but got " + std::to_string(wq.shape()[1]) + ".");
  choreo::runtime_check(wd.shape()[1] == 5440, "shape inconsistent on the 2nd parameter ('wd', dim: 1): expect: 5440, but got " + std::to_string(wd.shape()[1]) + ".");
  choreo::runtime_check(wm.shape()[1] == 5440, "shape inconsistent on the 3rd parameter ('wm', dim: 1): expect: 5440, but got " + std::to_string(wm.shape()[1]) + ".");
  choreo::runtime_check(output.shape()[0] == 4, "shape inconsistent on the 5th parameter ('output', dim: 0): expect: 4, but got " + std::to_string(output.shape()[0]) + ".");
  choreo::runtime_check(wq.shape()[0] == wd.shape()[0], "The shapes of the 1st parameter (dim: 0) and the 2nd parameter (dim: 0) are inconsistent.");
  choreo::runtime_check(wd.shape()[0] == wm.shape()[0], "The shapes of the 2nd parameter (dim: 0) and the 3rd parameter (dim: 0) are inconsistent.");
  choreo::runtime_check(wm.shape()[0] == output.shape()[1], "The shapes of the 3rd parameter (dim: 0) and the 5th parameter (dim: 1) are inconsistent.");
  choreo::runtime_check(act.shape()[0] == output.shape()[2], "The shapes of the 4th parameter (dim: 0) and the 5th parameter (dim: 2) are inconsistent.");

  choreo::runtime_check(((static_cast<long long>(M) + 63LL) / 64LL > 0LL), "The 1st bound item of parallelby is invalid: should be greater than 0, q4_1_wgmma_17408_split4_f16p_pipe.co:39.13");
  choreo::runtime_check(((static_cast<long long>(N) + 127LL) / 128LL > 0LL), "The 2nd bound item of parallelby is invalid: should be greater than 0, q4_1_wgmma_17408_split4_f16p_pipe.co:39.22");
  choreo::runtime_check(((static_cast<long long>(K) + 127LL) / 512LL != 0LL), "zero is detected for the 1st dim of the mdspan inside the with-in statement, q4_1_wgmma_17408_split4_f16p_pipe.co:43.20");
  dim3 __q4_1_wgmma_17408_split4_f16p_pipe_gdims0(((M + 63) / 64), ((N + 127) / 128), 4);
  dim3 __q4_1_wgmma_17408_split4_f16p_pipe_bdims0(128, 1, 1);
  __choreo_device_q4_1_wgmma_17408_split4_f16p_pipe<<<__q4_1_wgmma_17408_split4_f16p_pipe_gdims0, __q4_1_wgmma_17408_split4_f16p_pipe_bdims0, __q4_1_wgmma_17408_split4_f16p_pipe_bdims0.x / 32 * (int)sizeof(choreo::future_ring<6>) + (128 - 1)>>>(wq.data(), wd.data(), wm.data(), act.data(), output.data(), K, M, N);
  choreo::abend_true(cudaDeviceSynchronize());
}




