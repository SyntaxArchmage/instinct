// Generated artifact by CroqTile (choreo 1.0.8.pre-beta) -- do not edit.
// CroqTile: Apache-2.0 with CHOREO exceptions; CUTLASS: BSD-3-Clause.
// Source: q4_0_wgmma_5120_split2_b3_f16p_pipe.co (sha256 56050c63c8889bcbdb4a89371e90039df4eeeb288a38851b9eec36f7c7cc0faa)
// Command: choreo -es -t cute -arch=sm_90a q4_0_wgmma_5120_split2_b3_f16p_pipe.co -o generated/q4_0_wgmma_5120_split2_b3_f16p_pipe.cu
// Post-generation repair: choreo 1.0.8.pre-beta emits future_ring<6> sized and
// initialized for one 32-thread group (threadIdx.x <= 1, 8+127 dynamic shared
// bytes), but the 128-thread block indexes the ring by __CHOREO_GROUP_ID__ =
// threadIdx.x / 32, so warps 2-3 would use uninitialized slots. The emitted
// file is repaired to initialize one slot per warp (threadIdx.x <= blockDim.x /
// 32 - 1) and to launch with blockDim.x / 32 * sizeof(future_ring<6>) + 127
// dynamic shared bytes (32 + 127 for four warps). The kernel also carries a
// three-block launch bound: the natural 185-register form allows two blocks per
// SM, so the 272 output blocks x 2 splits = 544-block gate/up launch pays two
// waves; at 168 registers the bound puts it in one wave. The f16 store keeps
// choreo's f32->f16 stmatrix lowering, with a local row-padded variant below.
// Reapply after regeneration.
// Post-generation repair (shape pin): the arm's 2-way f16-partials route only
// reaches this artifact through `splits == 2 && in_dim == 5120` at the
// 128-token tile (`seq == kSplitSeq`, the activation is padded), so K and N are
// compile-time constants here. The kernel keeps the three shape parameter
// slots so the arm's launch is unchanged, but K and N are unnamed and the
// pinned constants shadow them: ptxas then folds the split pair bound
// (K+127)/256, the [N, K] activation stride and copy coordinates, the
// token-block store term, the K % 8 == 0 predicate and the dead
// AutoVectorizingCopyWithAssumedAlignment fallback. M stays a runtime argument
// because the rows differ (6144/10240/17408). The dequant, the split range and
// the store layout are untouched, so the f16 partials stay bitwise. Reapply
// after regeneration.
// Post-generation repair (matrix select): this artifact is launched only at
// the plan's 128-token tile, so the repair folds the emitted 128-token block
// index to 0; that frees the registers the matrix select needs (the emitted
// form sits at 168 with no headroom). The gate/up pair then packs both
// matrices into one launch (grid.y = 2): the artifact takes the second
// matrix's weight view and partials as optional parameters and selects them on
// blockIdx.y != 0. A single-matrix launch passes neither, keeps grid.y = 1 and
// its partials are bitwise unchanged. Reapply after regeneration.
// Post-generation repair (stage-sourced scale): the emitted dequant reads each
// 32-value block's f16 scale from the global wd view (six sites, one per
// fragment apply). The same 18-byte block is already copied into wq_s by the
// cp.async stage (2 B scale + 16 B qs), so the repair reads the scale at the
// head of the staged block the qs byte next to it uses: stage*5120 + i*80 +
// (j/32)*18, +36 for the second half. Same bits and same multiply order, so
// the f16 partials stay bitwise. Reapply after regeneration.
// Post-generation repair (constant-true copies): the arm launches this artifact
// only where out_dim % 64 == 0 (linear_arm counts splits only for such rows;
// linear_gate_up pins 17408 and linear_pair_varying pins 10240/6144), only at
// the padded 128-token tile (N is 128 here and block_n is folded to 0) and only
// at in_dim 5120 with the 2-way split (K is pinned, so each block_k owns 20
// 128-K pairs: the last weight chunk ends exactly at 2880 and the last
// activation chunk exactly at 5120). Every emitted copy bound therefore
// compresses to its maximum - min(M - 64 * blockIdx.x, 64) = 64, min(2880 -
// chunk * 72, 72) = 72, and the activation shape is the full (128, 64) - so the
// 15 copies pass a constant-true predicate instead of the emitted
// `elem_less(...)` chain. The bytes copied are identical; only the zero-fill
// decision and its address math go (the SASS body loses the copy predicate
// machinery: ISETP 568 -> 121, SEL 272 -> 0). This repair carries the round's
// measured gain. A plain regeneration restores the predicates. Reapply after
// regeneration.
// Post-generation repair (paired qs loads): the emitted dequant loads each
// staged qs byte on its own, 16 per thread per apply, and those 16 bytes are 8
// adjacent 16-bit pairs: the byte is `j % 32 % 16` of the block, so the two j
// that differ only in `j % 2` read byte 2m and byte 2m + 1. The checked-in
// loads fetch that aligned little-endian word once and mask the emitted byte
// out of it (`>> ((byte & 1) * 8)) & 0xff`), then apply the same `% 16` / `/ 16`
// nibble select, the same `- 8` and the same f16 scale multiply, so the f16
// partials stay bitwise. Static LDS.U8 96 -> 0 and LDS.U16 24 -> 96 (the 24
// staged scale loads stay; the 16 per-apply byte loads become 8 pair addresses,
// 12 SASS word loads after ptxas rematerializes four of them into a second
// address form), and on the deployed rows the pair loads measure neutral on
// their own - the copy predicates are what pays. Reapply after regeneration.
// Post-generation repair (magic-bias pair decode): each apply site walks its
// 32 values in pairs (j even, so j and j + 1 sit in the same 32-value block
// and the same nibble half, and read adjacent bytes of one aligned 16-bit
// word). The pair's two nibbles are masked into the low bits of two halves,
// OR-ed with the f16 exponent 0x6400 (= 1024 + nibble, exact), then __hsub2 of
// 1032 gives nibble - 8 exactly; one __hmul2 by the block scale replaces the
// per-value int select, int-to-float and f16 multiply. Each product is the
// same single f16 rounding of an exact product, so the partials stay bitwise.
// Reapply after regeneration.
// Post-generation repair (two-slot activation prefetch): the pipelined body is
// rewritten by hand. Chunk c (16 KB activation) lives in activation slot c % 2
// and stage s (5120 B padded wq) in wq slot s % 3, with one cp.async group per
// step and one chunk of activation lookahead, so choreo futures and the
// future_ring init are dropped for this artifact. Static smem is 48128 B (two
// 16 KB activation slots plus three padded wq slots) and the dequant and WGMMA
// arithmetic are unchanged, so the f16 partials stay bitwise. Reapply after
// regeneration.
// Post-generation repair (programmatic dependent launch): chain_wait() is
// inserted before the first global access and chain_trigger() after the last
// global write, so the default-stream gate/up launch can be chained and let its
// successor start while this grid drains a partial final wave. Both are no-ops
// on an unchained launch, so the three plain launch sites are unaffected.
// Reapply after regeneration.
// Post-generation repair (coalesced wq stage copy): the emitted copy gave one
// thread a whole 72-byte row as nine 8-byte atoms through tiled_copy's
// threadIdx % 64 slice, so a warp instruction touched 32 rows 2880 bytes apart
// and every lane landed in its own sector. The stage is rewritten as a
// cooperative mapping over the tile's 576 atom slots (slot = pass * 128 +
// threadIdx.x, row = slot / 9, atom = slot % 9, five passes), so nine
// consecutive lanes cover one row and a warp covers three rows in nine sectors
// instead of 32. Atoms stay 8 bytes, and every row start stays 8-byte aligned
// (gmem row stride 2880 and stage offset 72, shared slot stride 5120 and padded
// row 80), so the f16 partials stay bitwise. Reapply after regeneration.
// Post-generation repair (bank-conflict row padding): the wq stage rows are
// padded from 72 to 80 bytes (slots 4608 -> 5120 B) so the dequant's 16-bit qs
// loads and the 8-byte cp.async stage copies spread across disjoint shared
// banks, and the f16 output tile uses a 136-f16 (272 B) row stride so the
// stmatrix epilogue loses its 32-way bank conflict (17,408 B at anon_18 + 0,
// reusing the activation arena). The local store_fragment_d_stmatrix_f32_f16_
// strided helper matches choreo's f32->f16 stmatrix math with the padded stride,
// and the shared->global tiled copy reads the same logical [64, 128] layout
// from the 136-stride tile to the unchanged global [split, row, 128] layout.
// Global layout, dequant values and arithmetic are untouched, so the f16
// partials stay bitwise. Reapply after regeneration.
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

// Q4_0 linear, WGMMA arm specialized to in_dim = 5120 with a 2-way split-K,
// f16 partials and a three-block launch bound, used for the 27B MLP gate/up
// rows at the full 128-token tile (272 output blocks x 2 = 544). The per-split
// sum is stored into a shared f16 tile (choreo lowers `mma.store` to its
// f32->f16 stmatrix form), so the global partials are half the f32 kernel's
// bytes; the bound keeps the 544-block launch in one wave at 168 registers.
// A second matrix may be passed to pack the gate/up pair into one grid: grid.y
// selects the matrix, and because every launch is the plan's 128-token tile the
// emitted token block folds to 0, so one 1088-block launch replaces the two
// 544-block launches.
// Pipelined: qs bytes and activations are copied asynchronously through three
// slots, and each chunk's loads are issued two chunks ahead, so the copies
// overlap the dequant + WGMMA of the two chunks in between.
// Each block_k owns exactly cdiv(cdiv(K, TILE_K), SPLIT) K tiles, i.e. whole
// 128-K pairs, and iterates only that pair range; the activation copy uses the
// full [N, K] stride through an explicit tile index rather than a narrowed
// chunk bound, which would change the 64-element activation stride.
// Reads the engine's packed Q4_0 layout through two typed views of the same
// buffer (f16 scales at every 9th word, qs bytes from byte 2 of each 18-byte
// block), stages qs bytes in shared, dequantizes into a register fragment, and
// writes f32 partials in [split, out_dim, tokens] order. Kernel-only:
// linear_arm.cu owns the launch, workspace and combine. Regenerate with choreo
// (see generated/q4_0_wgmma_5120_split2_b3_f16p_pipe.cu's provenance header,
// which
// also records the post-generation repairs this source requires).
#define GK 5120
#define BK 32
#define KH (GK * 18 / BK)
#define S9 (GK * 9 / BK)
#define STAGE_K (2 * 64)
#define STAGE_BYTES (18 * STAGE_K / BK)

// Local f32->f16 stmatrix store with an explicit shared row stride: the output
// tile is padded to 136 f16 per row so the eight 16-row stmatrix fragments land
// on disjoint banks. The conversion and register packing match choreo's
// store_fragment_d_stmatrix_f32_f16; only the row stride changes.
template <class MMA, int N, int Stride>
__device__ static inline void store_fragment_d_stmatrix_f32_f16_strided(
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

__global__ void __launch_bounds__(128, 3) __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe(unsigned char * wq, f16 * wd, f16 * act, f16 * output, unsigned /*K*/, unsigned M, unsigned /*N*/, unsigned char * wq2 = nullptr, f16 * output2 = nullptr) {
  // Post-generation repair (shape pin): K and N are the route's only values
  // (in_dim 5120 at the 128-token tile); the parameter slots stay so the arm's
  // launch is unchanged, but they are unnamed above and these constants carry
  // the shape from here on.
  constexpr unsigned K = 5120;
  constexpr unsigned N = 128;
  // Post-generation repair (matrix select): the emitted 128-token block index
  // is always 0, which frees the registers the matrix select needs (the
  // emitted form sits at 168 registers with no headroom). A packed gate/up
  // launch makes grid.y the matrix index and passes the second matrix's weight
  // view and partials; a single-matrix launch passes neither.
  constexpr int block_n = 0;
  // Programmatic dependent launch: this grid waits on its prerequisite grids
  // before its first global access and lets the next chained kernel start once
  // its own global writes are issued. Both are no-ops on an unchained launch, so
  // the artifact stays usable from the plain launch sites.
  instinct::kernel::cuda::chain_wait();
  if (blockIdx.y != 0 && wq2 != nullptr) {
    wq = wq2;
    output = output2;
  }
  { // parallel-by: q4_0_wgmma_5120_split2_b3_f16p_pipe.co:42.12
  // Chunk c (one 64-K activation tile, 16 KB) lives in slot c % 2 and stage s
  // (two chunks, one 5120 B padded wq slot) in slot s % 3: 2 x 16384 + 3 x 5120 B.
  __shared__ alignas(1024) unsigned char anon_18[48128];
  unsigned char* wq_s = (unsigned char*)(anon_18 + 32768);
  float acc[64];
  float __frag_init_val0 = 0.000000f;
  for (int idx = 0; idx < 64; ++idx)
    acc[idx] = __frag_init_val0;
  {
    constexpr int kStages = (K + 127) / 256;
    constexpr int kChunks = 2 * kStages;
    const int base = blockIdx.z * kStages;
    auto rhs_slot = [&](int c) -> f16* { return (f16*)(anon_18 + (c % 2) * 16384); };
    // stage s: 64 rows x 72 packed bytes into wq slot s % 3.
    // Post-generation repair (coalesced wq stage copy): consecutive lanes map
    // onto consecutive atom slots instead of one lane per row, so a warp covers
    // three whole rows. Only whole rows exist here (the 5120 route pins out_dim
    // to a multiple of 64), so no atom is ever partial. See the header entry.
    auto load_wq = [&](int s) {
      constexpr int kAtomsPerRow = 72 / 8;   // nine 8-byte atoms fill one row
      constexpr int kSlots = 64 * kAtomsPerRow;
      constexpr int kThreads = 128;          // this block's fixed width
      constexpr int kPasses = (kSlots + kThreads - 1) / kThreads;
      const unsigned char* gsrc = (unsigned char*)wq + (blockIdx.x * 184320 + (base + s) * 72);
      unsigned char* sdst = wq_s + (s % 3) * 5120;
      for (int pass = 0; pass < kPasses; ++pass) {
        const int slot = pass * kThreads + static_cast<int>(threadIdx.x);
        if (slot < kSlots) {
          const int row = slot / kAtomsPerRow;
          const int atom = slot - row * kAtomsPerRow;
          cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint64_t, cute::uint64_t>::copy(
              *reinterpret_cast<const cute::uint64_t*>(gsrc + row * 2880 + atom * 8),
              *reinterpret_cast<cute::uint64_t*>(sdst + row * 80 + atom * 8),
              true);
        }
      }
    };
    // chunk c: 128 tokens x 64 K of activation into slot c % 2
    auto load_act = [&](int c) {
      auto __tensor_g = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * block_n * 128 + (2 * base + c) * 64)), cute::make_layout(cute::make_shape(cute::Int<128>{}, cute::Int<64>{}), cute::make_stride(K, cute::Int<1>{})));
      auto __tensor_s = cute::make_tensor(cute::make_smem_ptr<f16>(rhs_slot(c) + 0), cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, cute::make_shape(cute::Int<128>{}, cute::Int<64>{})));
      if (K % 8 == 0) {
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor_g, __tensor_s, [](const auto&) { return true; });
      } else {
        choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor_g, __tensor_s, [](const auto&) { return true; });
      }
    };
    // dequant chunk c's half of stage c / 2 (byte offset 0 or 36) and run its wgmma
    auto compute = [&](int c) {
      const int s = c / 2;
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
          const unsigned __qs = (unsigned)*((const unsigned short*)(wq_s + (s % 3) * 5120 + (__frag_iv_i * 80) + (off + __frag_iv_j / 32 * 18 + 2 + (__frag_iv_j % 32 % 16 & ~1))));
          const unsigned __v = ((__frag_iv_j % 32 < 16) ? __qs : (__qs >> 4)) & 0x0F0Fu;
          const __half2 __p = __halves2half2(__ushort_as_half((unsigned short)((__v & 0xFu) | 0x6400u)), __ushort_as_half((unsigned short)(((__v >> 8) & 0xFu) | 0x6400u)));
          const __half2 __bias = __halves2half2(__ushort_as_half((unsigned short)0x6408u), __ushort_as_half((unsigned short)0x6408u));
          const f16 __s = *((f16*)(wq_s + (s % 3) * 5120 + (__frag_iv_i * 80) + (off + __frag_iv_j / 32 * 18)));
          const __half2 __w = __hmul2(__hsub2(__p, __bias), __halves2half2(__s, __s));
          lhs[__r] = __low2half(__w);
          lhs[__r + 1] = __high2half(__w);
        }
      } // apply lhs
      warpgroup_fence_operand(acc);
      warpgroup_arrive();
      warpgroup_fence_operand(lhs);
      for (int k = 0; k < 4; ++k) {
        auto* __choreo_wgmma_ptr_iter = (f16*)((f16*)(rhs) + (((k) * 16 & 63) + ((k) * 16 / 64) * 8192));
        uint64_t desc = wgmma_make_smem_desc<WGMMA_MajorOrder::K_MAJOR, WGMMA_Swizzle::B128>(__choreo_wgmma_ptr_iter);
          cute::SM90::GMMA::MMA_64x128x16_F32F16F16_RS<static_cast<cute::SM90::GMMA::Major>(0), static_cast<cute::SM90::GMMA::Major>(0)>::fma(reinterpret_cast<const uint32_t*>(lhs + (k) * 8)[0], reinterpret_cast<const uint32_t*>(lhs + (k) * 8)[1], reinterpret_cast<const uint32_t*>(lhs + (k) * 8)[2], reinterpret_cast<const uint32_t*>(lhs + (k) * 8)[3], desc, acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18], acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25], acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32], acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39], acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46], acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53], acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60], acc[61], acc[62], acc[63]);
      }
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(acc);
    };
    // Prologue: two cp.async groups: wq stage 0; activation 0 + wq stage 1.
    // Each step waits with one group in flight, so chunk c's activation and
    // wq stage are complete before compute(c).
    load_wq(0);
    cute::cp_async_fence();
    load_act(0);
    load_wq(1);
    cute::cp_async_fence();
    for (int c = 0; c < kChunks; ++c) {
      // activation slot (c + 1) % 2 was last read by chunk c - 1, finished
      // before the barrier closing step c - 1; wq stage c / 2 + 2 reuses the
      // slot of stage c / 2 - 1, which the same argument covers.
      if (c + 1 < kChunks) load_act(c + 1);
      if (c % 2 == 0 && c / 2 + 2 < kStages) load_wq(c / 2 + 2);
      cute::cp_async_fence();
      cute::cp_async_wait<1>();
      __syncthreads();
      compute(c);
      __syncthreads();
    }
  }
  f16* output_s = (f16*)(anon_18 + 0);
  store_fragment_d_stmatrix_f32_f16_strided<CUTE_WGMMA_M64K16, 128, 136>(
      output_s, reinterpret_cast<float*>(acc));
  __syncthreads();
  auto __shape20_output_s = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride20_output_s = cute::make_stride(cute::Int<136>{}, cute::Int<1>{});
  auto __layout20_output_s = cute::make_layout(__shape20_output_s, __stride20_output_s);
  auto __tensor20_output_s = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)output_s + 0), __layout20_output_s);
  auto __shape21_output = cute::make_shape(cute::Int<64>{}, cute::Int<128>{});
  auto __stride21_output = cute::make_stride(cute::Int<128>{}, cute::Int<1>{});
  auto __layout21_output = cute::make_layout(__shape21_output, __stride21_output);
  auto __tensor21_output = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)output + (M * N * blockIdx.z + M / ((M + 63) / 64) * (N * blockIdx.x) + N / ((N + 127) / 128) * block_n)), __layout21_output);
  choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>, f16>, 8, 16, 1, 8, false, false, false>(__tensor20_output_s, __tensor21_output, [](const auto&) { return true; });
  // Last global write is issued; let the next chained kernel start while this
  // grid drains its final wave. No-op on an unchained launch.
  instinct::kernel::cuda::chain_trigger();
  __syncthreads();
  } // end parallel-by
}

void q4_0_wgmma_5120_split2_b3_f16p_pipe(const choreo::spanned_view<choreo::u8, 2> & wq, const choreo::spanned_view<choreo::f16, 2> & wd, const choreo::spanned_view<choreo::f16, 2> & act, const choreo::spanned_view<choreo::f16, 3> & output) {
  __choreo_check_cuda_environment__();
  auto &K = act.shape()[1];
  auto &M = wq.shape()[0];
  auto &N = act.shape()[0];
  choreo::runtime_check(wq.shape()[1] == 2880, "shape inconsistent on the 1st parameter ('wq', dim: 1): expect: 2880, but got " + std::to_string(wq.shape()[1]) + ".");
  choreo::runtime_check(wd.shape()[1] == 1440, "shape inconsistent on the 2nd parameter ('wd', dim: 1): expect: 1440, but got " + std::to_string(wd.shape()[1]) + ".");
  choreo::runtime_check(output.shape()[0] == 2, "shape inconsistent on the 4th parameter ('output', dim: 0): expect: 2, but got " + std::to_string(output.shape()[0]) + ".");
  choreo::runtime_check(wq.shape()[0] == wd.shape()[0], "The shapes of the 1st parameter (dim: 0) and the 2nd parameter (dim: 0) are inconsistent.");
  choreo::runtime_check(wd.shape()[0] == output.shape()[1], "The shapes of the 2nd parameter (dim: 0) and the 4th parameter (dim: 1) are inconsistent.");
  choreo::runtime_check(act.shape()[0] == output.shape()[2], "The shapes of the 3rd parameter (dim: 0) and the 4th parameter (dim: 2) are inconsistent.");

  choreo::runtime_check(((static_cast<long long>(M) + 63LL) / 64LL > 0LL), "The 1st bound item of parallelby is invalid: should be greater than 0, q4_0_wgmma_5120_split2_b3_f16p_pipe.co:42.13");
  choreo::runtime_check(((static_cast<long long>(N) + 127LL) / 128LL > 0LL), "The 2nd bound item of parallelby is invalid: should be greater than 0, q4_0_wgmma_5120_split2_b3_f16p_pipe.co:42.22");
  choreo::runtime_check(((static_cast<long long>(K) + 127LL) / 256LL != 0LL), "zero is detected for the 1st dim of the mdspan inside the with-in statement, q4_0_wgmma_5120_split2_b3_f16p_pipe.co:46.20");
  dim3 __q4_0_wgmma_5120_split2_b3_f16p_pipe_gdims0(((M + 63) / 64), ((N + 127) / 128), 2);
  dim3 __q4_0_wgmma_5120_split2_b3_f16p_pipe_bdims0(128, 1, 1);
  __choreo_device_q4_0_wgmma_5120_split2_b3_f16p_pipe<<<__q4_0_wgmma_5120_split2_b3_f16p_pipe_gdims0, __q4_0_wgmma_5120_split2_b3_f16p_pipe_bdims0, __q4_0_wgmma_5120_split2_b3_f16p_pipe_bdims0.x / 32 * (int)sizeof(choreo::future_ring<6>) + (128 - 1)>>>(wq.data(), wd.data(), act.data(), output.data(), K, M, N);
  choreo::abend_true(cudaDeviceSynchronize());
}




