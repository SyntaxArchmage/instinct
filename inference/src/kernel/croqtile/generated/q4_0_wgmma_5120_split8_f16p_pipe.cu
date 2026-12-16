// Generated artifact by CroqTile (choreo 1.0.8.pre-beta) -- do not edit.
// CroqTile: Apache-2.0 with CHOREO exceptions; CUTLASS: BSD-3-Clause.
// Source: q4_0_wgmma_5120_split8_f16p_pipe.co (sha256 464fe91ba411bec19f151b5cefae70bbf9a59d6d53cce5bfa6027a59c3f38dfd)
// Command: choreo -es -t cute -arch=sm_90a q4_0_wgmma_5120_split8_f16p_pipe.co -o generated/q4_0_wgmma_5120_split8_f16p_pipe.cu
// Post-generation repair: choreo 1.0.8.pre-beta emits future_ring<6> sized and
// initialized for one 32-thread group (threadIdx.x <= 1, 8+127 dynamic shared
// bytes), but the 128-thread block indexes the ring by __CHOREO_GROUP_ID__ =
// threadIdx.x / 32, so warps 2-3 would use uninitialized slots. The emitted
// file is repaired to initialize one slot per warp (threadIdx.x <= blockDim.x /
// 32 - 1) and to launch with blockDim.x / 32 * sizeof(future_ring<6>) + 127
// dynamic shared bytes (32 + 127 for four warps). The kernel also carries a
// three-block launch bound: the natural 190-register form allows two blocks per
// SM, so a pair block cannot co-reside with the attention wq kernel's third
// block (192 + 128 blocks against 114 x 2 slots). The f16 output tile uses a
// 136-f16 (272 B) row stride through the local store_fragment_d_stmatrix_f32_f16_strided_q4_0_5120s8
// helper so the stmatrix epilogue loses its 8-way bank conflict (17,408 B at
// anon_18 + 0, reusing the activation arena), and the shared->global tiled
// copy reads the same logical [64, 128] layout from the 136-stride tile.
// Global layout, arithmetic and partials are unchanged. Reapply after
// regeneration.
// Post-generation repair (matrix select): this artifact is launched only at
// the plan's 128-token tile (the arm's f16-partials route requires seq=128 and
// pads the activation), so the repair pins N to the tile and folds the emitted
// 128-token block index to 0; that frees the registers the matrix select needs
// (the emitted form sits at 190 with no headroom). The wk/wv pair then packs
// both matrices into one launch (grid.y = 2): the artifact takes the second
// matrix's weight view and partials as optional parameters and selects them on
// blockIdx.y != 0. A single-matrix launch passes neither, keeps grid.y = 1 and
// its partials are bitwise unchanged. Reapply after regeneration.
// Post-generation repair (shape pin): the arm's 8-way f16-partials route only
// reaches this artifact through `splits == 8 && in_dim == 5120` at the
// 128-token tile (`seq == kSplitSeq`, the activation is padded), so K is a
// compile-time constant here. The kernel keeps the shape parameter slot so the
// arm's launch is unchanged, but K is unnamed and the pinned constant shadows
// it: ptxas then folds the split pair bound (K+127)/1024, the [N, K]
// activation stride and copy coordinates, and the K % 8 == 0 predicate and the
// dead AutoVectorizingCopyWithAssumedAlignment fallback. M stays a runtime
// argument because the rows differ. The dequant, the split range and the store
// layout are untouched, so the f16 partials stay bitwise. Reapply after
// regeneration.
// Post-generation repair (stage-sourced scale): the emitted dequant reads each
// 32-value block's f16 scale from the global wd view (six sites, one per
// fragment apply). The same 18-byte block is already copied into wq_s by the
// cp.async stage (2 B scale + 16 B qs), so the repair reads the scale at the
// head of the staged block the qs byte next to it uses: stage*4608 + i*72 +
// (j/32)*18, +36 for the second half. Same bits and same multiply order, so
// the f16 partials stay bitwise. The matrix select no longer needs the second
// matrix's f16 view, so its dead assignment goes with this repair. Reapply
// after regeneration.
// Post-generation repair (programmatic dependent launch): chain_wait() is
// inserted before the kernel's first global access and chain_trigger() after
// the last global write, so the wk/wv launches can be chained and let their
// successor start while this grid drains a partial final wave. Both are no-ops
// on an unchained launch, so the unit-test launch sites are unaffected.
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

// Q4_0 linear, WGMMA arm specialized to in_dim = 5120 with an 8-way split-K
// and f16 partials (27B attention wk/wv pair), pipelined: two 128-K stages
// of qs
// bytes and activations are copied asynchronously, so the next stage overlaps
// the current dequant + WGMMA. The three-block bound keeps a pair block next to
// the attention wq kernel, and a second matrix may be passed to pack the wk/wv
// pair into one grid: grid.y selects the matrix, and because every launch is
// the plan's 128-token tile the emitted token block folds to 0, so one
// 256-block launch replaces the two 128-block launches.
// Each block_k owns exactly cdiv(cdiv(K, TILE_K), SPLIT) K tiles, i.e. whole
// 128-K pairs, and iterates only that pair range; the activation copy uses the
// full [N, K] stride through an explicit tile index rather than a narrowed
// chunk bound, which would change the 64-element activation stride. The first
// and last stages are peeled so the steady-state loop can swap the two future
// handles without clamping an out-of-range prefetch.
// Reads the engine's packed Q4_0 layout through two typed views of the same
// buffer (f16 scales at every 9th word, qs bytes from byte 2 of each 18-byte
// block), stages qs bytes in shared, dequantizes into a register fragment, and
// writes f32 partials in [split, out_dim, tokens] order. Kernel-only:
// linear_arm.cu owns the launch, workspace and combine. Regenerate with choreo
// (see generated/q4_0_wgmma_5120_split8_f16p_pipe.cu's provenance header,
// which
// also records the post-generation repairs this source requires).
// Post-generation repair (coalesced wq stage copy): the emitted copy took two
// lanes per strided 72-byte row as nine 4-byte atoms through tiled_copy's
// threadIdx slice (geometry 64,2,1,36), so a warp instruction touched 16 rows
// 2880 bytes apart and every lane landed in its own sector -- ncu read 21.76
// load sectors per request against a 3-sector ideal for a 72-byte row. The
// stage is rewritten as a cooperative mapping over the tile's 576 atom slots
// (slot = pass * 128 + threadIdx.x, row = slot / 9, atom = slot % 9, five
// passes), so nine consecutive lanes cover one complete row and a warp covers
// three whole rows in nine sectors instead of 32. The fifth of the five
// 128-thread passes runs past slot 576 and is guarded. Widening the atom to 8
// bytes also drops the request count, since one atom now moves a row's worth of
// channels. This is the repair the 17408 down, gate/up and 6144 ssm_out
// siblings already carry, applied at all three sites through one helper; the
// future/ring bookkeeping and the cp_async_fence()/trigger() pair stay outside
// the copy. Because blockIdx.y selects the second packed matrix before this
// point, the same helper serves both the wk and wv halves of the pair launch.
// The shared layout, the 18-byte block decode and the staged bytes are
// unchanged, and every row start stays 8-byte aligned (gmem row stride 2880,
// stage offset 72, block base 184320, shared stage stride 4608 and row 72), so
// the f16 partials stay bitwise. Two bounds are provably constant and were
// dropped: the column predicate min(2880 - anon * 72, 72) is 72 for every
// reachable anon, since anon tops out at 19 (5 * 3 + 3 + 1) while the predicate
// only drops below 72 above anon 39, and the rows bound is predicated per atom
// with the same ZFILL zero-byte-copy semantics. Registers fall 159 -> 143, which
// leaves the three-block launch bound satisfied (blocks_per_sm=3 measured), so
// occupancy is unchanged. Reapply after regeneration.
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
__device__ static inline void store_fragment_d_stmatrix_f32_f16_strided_q4_0_5120s8(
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

__global__ void __launch_bounds__(128, 3) __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe(unsigned char * wq, f16 * wd, f16 * act, f16 * output, unsigned /*K*/, unsigned M, unsigned N, unsigned char * wq2 = nullptr, f16 * output2 = nullptr) {
  extern __shared__ char __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__runtime_shared_buffer__raw[];
  auto __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__runtime_shared_buffer__ = reinterpret_cast<char*>(aligned_up_ptr<128 * 8>(__choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__runtime_shared_buffer__raw));
  auto __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__ring__ = reinterpret_cast<choreo::future_ring<6>*>(__choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__runtime_shared_buffer__ + 0);
  if (threadIdx.x <= blockDim.x / 32 - 1 && threadIdx.y == 0 && threadIdx.z == 0)    __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__ring__[threadIdx.x].init();
  __syncthreads();  // must sync
  // Programmatic dependent launch: wait for the prerequisite grids before the
  // kernel's first global access; no-op on an unchained launch.
  instinct::kernel::cuda::chain_wait();
  // Post-generation repair (shape pin): K is the route's only value (in_dim
  // 5120); the parameter slot stays so the arm's launch is unchanged, but it is
  // unnamed above and this constant carries the shape from here on.
  constexpr unsigned K = 5120;
  // Post-generation repair (matrix select): every launch of this artifact is
  // the plan's 128-token tile -- the arm's f16-partials route requires
  // seq == kSplitSeq and pads the activation -- so N is the tile and the
  // emitted 128-token block index is always 0. Pinning both folds the
  // token-block machinery and frees the registers the matrix select needs (the
  // emitted form sits at 190 registers with no headroom). A packed wk/wv launch
  // then makes grid.y the matrix index and passes the second matrix's weight
  // view and partials; a single-matrix launch passes neither.
  N = 128;
  constexpr int block_n = 0;
  if (blockIdx.y != 0 && wq2 != nullptr) {
    wq = wq2;
    output = output2;
  }
  { // parallel-by: q4_0_wgmma_5120_split8_f16p_pipe.co:38.12
  __shared__ alignas(1024) unsigned char anon_18[41984];
  unsigned char* wq_s = (unsigned char*)(anon_18 + 32768);
  f16* rhs_s0 = (f16*)(anon_18 + 0);
  f16* rhs_s1 = (f16*)(anon_18 + 16384);
  float acc[64];
  float __frag_init_val0 = 0.000000f;
  for (int idx = 0; idx < 64; ++idx)
    acc[idx] = __frag_init_val0;
  // Post-generation repair (coalesced wq stage copy): see the header entry.
  // Consecutive lanes cover consecutive 8-byte atom slots, so a warp instruction
  // spans three whole 72-byte rows in nine sectors instead of two lanes per
  // strided row in 32 sectors. The tile has 576 atom slots (64 rows x 9), so
  // the fifth of five 128-thread passes is partly out of range and is guarded.
  auto load_wq = [&](int anon, int stage) {
    constexpr int kAtomsPerRow = 72 / 8;   // nine 8-byte atoms fill one row
    constexpr int kSlots = 64 * kAtomsPerRow;
    constexpr int kThreads = 128;          // this block's fixed width
    constexpr int kPasses = (kSlots + kThreads - 1) / kThreads;
    const unsigned rows = M - blockIdx.x * 64 < 64 ? M - blockIdx.x * 64 : 64;
    const unsigned char* gsrc =
        (unsigned char*)wq + (blockIdx.x * 184320 + anon * 72);
    unsigned char* sdst = wq_s + stage * 4608;
    for (int pass = 0; pass < kPasses; ++pass) {
      const int slot = pass * kThreads + static_cast<int>(threadIdx.x);
      if (slot < kSlots) {
        const int row = slot / kAtomsPerRow;
        const int atom = slot - row * kAtomsPerRow;
        cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint64_t, cute::uint64_t>::copy(
            *reinterpret_cast<const cute::uint64_t*>(gsrc + row * 2880 + atom * 8),
            *reinterpret_cast<cute::uint64_t*>(sdst + row * 72 + atom * 8),
            row < static_cast<int>(rows));
      }
    }
  };
  // with-in: q4_0_wgmma_5120_split8_f16p_pipe.co:42.5
  {
    int __iv_iv_p = 0;
    int lo = blockIdx.z * ((K + 127) / 1024);
    [[maybe_unused]] auto anon_7 = ((K + 127) / 1024 * blockIdx.z + __iv_iv_p);
    future wq_cur("wq_cur", 44, 16, (unsigned char*)wq_s + (0)*(4608));
    cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint32_t>, unsigned char> choreo_copy_atom_d_0{};
    wq_cur.set_atom(&choreo_copy_atom_d_0);
    wq_cur.set_ring(__choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__ring__);
    wq_cur.id = 1;
    load_wq(anon_7, 0);
    cute::cp_async_fence();
    wq_cur.trigger();
    [[maybe_unused]] auto anon_8 = ((K + 127) / 1024 * blockIdx.z + __iv_iv_p + 1 < (K + 127) / 1024 + (K + 127) / 1024 * blockIdx.z ? (K + 127) / 1024 * blockIdx.z + __iv_iv_p + 1 : (K + 127) / 1024 + (K + 127) / 1024 * blockIdx.z - 1);
    future wq_next("wq_next", 45, 17, (unsigned char*)wq_s + (1)*(4608));
    cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint32_t>, unsigned char> choreo_copy_atom_d_1{};
    wq_next.set_atom(&choreo_copy_atom_d_1);
    wq_next.set_ring(__choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__ring__);
    wq_next.id = 2;
    load_wq(anon_8, 1);
    cute::cp_async_fence();
    wq_next.trigger();
    [[maybe_unused]] auto anon_9 = (((K + 127) / 1024 * blockIdx.z + __iv_iv_p) * 2);
    future a_cur("a_cur", 46, 15, rhs_s0);
    cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16> choreo_copy_atom_d_2{};
    a_cur.set_atom(&choreo_copy_atom_d_2);
    a_cur.set_ring(__choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__ring__);
    a_cur.id = 3;
    auto __shape5_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride5_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout5_act = cute::make_layout(__shape5_act, __stride5_act);
    auto __tensor5_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * block_n * 128 + anon_9 * 64)), __layout5_act);
    auto __shape6_rhs_s0 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout6_rhs_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape6_rhs_s0);
    auto __tensor6_rhs_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s0 + 0), __layout6_rhs_s0);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor5_act, __tensor6_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - anon_9 * 64 < 64 ? K - anon_9 * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_cur.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor5_act, __tensor6_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - anon_9 * 64 < 64 ? K - anon_9 * cute::Int<64>{} : cute::Int<64>{}))); });
      a_cur.trigger();
    }
    [[maybe_unused]] auto anon_10 = (((K + 127) / 1024 * blockIdx.z + __iv_iv_p) * 2 + 1);
    future a_next("a_next", 47, 16, rhs_s1);
    cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16> choreo_copy_atom_d_3{};
    a_next.set_atom(&choreo_copy_atom_d_3);
    a_next.set_ring(__choreo_device_q4_0_wgmma_5120_split8_f16p_pipe__ring__);
    a_next.id = 4;
    auto __shape7_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride7_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout7_act = cute::make_layout(__shape7_act, __stride7_act);
    auto __tensor7_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * block_n * 128 + anon_10 * 64)), __layout7_act);
    auto __shape8_rhs_s1 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout8_rhs_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape8_rhs_s1);
    auto __tensor8_rhs_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s1 + 0), __layout8_rhs_s1);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor7_act, __tensor8_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - anon_10 * 64 < 64 ? K - anon_10 * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_next.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor7_act, __tensor8_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - anon_10 * 64 < 64 ? K - anon_10 * cute::Int<64>{} : cute::Int<64>{}))); });
      a_next.trigger();
    }
    [[maybe_unused]] auto anon_11 = 1;
    [[maybe_unused]] auto anon_12 = -1;
    // foreach: q4_0_wgmma_5120_split8_f16p_pipe.co:48.7
    for (int __iv_iv_p = 1; __iv_iv_p < ((K + 127) / 1024 - 1); ++__iv_iv_p) {
      int stage = __iv_iv_p % 2;
      int wcur = 1 - stage;
      wq_cur.wait();
      __syncthreads();
      a_cur.wait();
      __syncthreads();
      { // inner parallel-by: q4_0_wgmma_5120_split8_f16p_pipe.co:52.18
        [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
        f16 lhs_f0[32];
        { // apply lhs_f0
          int __frag_iv_i = 0;
          int __frag_iv_j = 0;
          #pragma unroll
          for (int __r = 0; __r < 32; ++__r) {
            __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
            __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
            lhs_f0[__r] = *((f16*)(wq_s + (wcur) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18))) * choreo::f32_to_f16(static_cast<float>((__frag_iv_j % 32 < 16 ? static_cast<int>(*((unsigned char*)wq_s + (wcur)*(4608) + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) % 16 : static_cast<int>(*((unsigned char*)wq_s + (wcur)*(4608) + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) / 16) - 8));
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
      [[maybe_unused]] auto anon_13 = (((K + 127) / 1024 * blockIdx.z + __iv_iv_p) * 2);
      auto __shape9_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __stride9_act = cute::make_stride(K, cute::Int<1>{});
      auto __layout9_act = cute::make_layout(__shape9_act, __stride9_act);
      auto __tensor9_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * block_n * 128 + anon_13 * 64)), __layout9_act);
      auto __shape10_rhs_s0 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __layout10_rhs_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape10_rhs_s0);
      auto __tensor10_rhs_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s0 + 0), __layout10_rhs_s0);
      if (K % 8 == 0) {
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor9_act, __tensor10_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - anon_13 * 64 < 64 ? K - anon_13 * cute::Int<64>{} : cute::Int<64>{}))); });
        cute::cp_async_fence();
        a_cur.trigger();
      } else {
        choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor9_act, __tensor10_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - anon_13 * 64 < 64 ? K - anon_13 * cute::Int<64>{} : cute::Int<64>{}))); });
        a_cur.trigger();
      }
      a_next.wait();
      __syncthreads();
      { // inner parallel-by: q4_0_wgmma_5120_split8_f16p_pipe.co:61.18
        [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
        f16 lhs_f1[32];
        { // apply lhs_f1
          int __frag_iv_i = 0;
          int __frag_iv_j = 0;
          #pragma unroll
          for (int __r = 0; __r < 32; ++__r) {
            __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
            __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
            lhs_f1[__r] = *((f16*)(wq_s + (wcur) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18))) * choreo::f32_to_f16(static_cast<float>((__frag_iv_j % 32 < 16 ? static_cast<int>(*((unsigned char*)wq_s + (wcur)*(4608) + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) % 16 : static_cast<int>(*((unsigned char*)wq_s + (wcur)*(4608) + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) / 16) - 8));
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
      [[maybe_unused]] auto anon_14 = (((K + 127) / 1024 * blockIdx.z + __iv_iv_p) * 2 + 1);
      auto __shape11_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __stride11_act = cute::make_stride(K, cute::Int<1>{});
      auto __layout11_act = cute::make_layout(__shape11_act, __stride11_act);
      auto __tensor11_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (K * block_n * 128 + anon_14 * 64)), __layout11_act);
      auto __shape12_rhs_s1 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
      auto __layout12_rhs_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape12_rhs_s1);
      auto __tensor12_rhs_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s1 + 0), __layout12_rhs_s1);
      if (K % 8 == 0) {
        choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor11_act, __tensor12_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - anon_14 * 64 < 64 ? K - anon_14 * cute::Int<64>{} : cute::Int<64>{}))); });
        cute::cp_async_fence();
        a_next.trigger();
      } else {
        choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor11_act, __tensor12_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - anon_14 * 64 < 64 ? K - anon_14 * cute::Int<64>{} : cute::Int<64>{}))); });
        a_next.trigger();
      }
      [[maybe_unused]] auto anon_15 = ((K + 127) / 1024 * blockIdx.z + __iv_iv_p + 1);
      load_wq(anon_15, wcur);
      cute::cp_async_fence();
      wq_cur.trigger();
      choreo::rotate(wq_cur, wq_next);
    } // __iv_iv_p
    auto last = ((K + 127) / 1024 - 1);
    auto lcur = (1 - (last) % 2);
    wq_cur.wait();
    __syncthreads();
    a_cur.wait();
    __syncthreads();
    { // inner parallel-by: q4_0_wgmma_5120_split8_f16p_pipe.co:75.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      f16 lhs_f2[32];
      { // apply lhs_f2
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; ++__r) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          lhs_f2[__r] = *((f16*)(wq_s + (lcur) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18))) * choreo::f32_to_f16(static_cast<float>((__frag_iv_j % 32 < 16 ? static_cast<int>(*((unsigned char*)wq_s + (lcur)*(4608) + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) % 16 : static_cast<int>(*((unsigned char*)wq_s + (lcur)*(4608) + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) / 16) - 8));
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
    [[maybe_unused]] auto anon_16 = (lo + last) * 2;
    auto __shape15_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride15_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout15_act = cute::make_layout(__shape15_act, __stride15_act);
    auto __tensor15_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + ((last + (K + 127) / 1024 * blockIdx.z) * 128 + K * block_n * 128)), __layout15_act);
    auto __shape16_rhs_s0 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout16_rhs_s0 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape16_rhs_s0);
    auto __tensor16_rhs_s0 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s0 + 0), __layout16_rhs_s0);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor15_act, __tensor16_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - ((K + 127) / 1024 - 1 + (K + 127) / 1024 * blockIdx.z) * 128 < 64 ? K - ((K + cute::Int<127>{}) / cute::Int<1024>{} - 1 + (K + cute::Int<127>{}) / cute::Int<1024>{} * blockIdx.z) * cute::Int<128>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_cur.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor15_act, __tensor16_rhs_s0, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - ((K + 127) / 1024 - 1 + (K + 127) / 1024 * blockIdx.z) * 128 < 64 ? K - ((K + cute::Int<127>{}) / cute::Int<1024>{} - 1 + (K + cute::Int<127>{}) / cute::Int<1024>{} * blockIdx.z) * cute::Int<128>{} : cute::Int<64>{}))); });
      a_cur.trigger();
    }
    a_next.wait();
    __syncthreads();
    { // inner parallel-by: q4_0_wgmma_5120_split8_f16p_pipe.co:84.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      f16 lhs_f3[32];
      { // apply lhs_f3
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; ++__r) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          lhs_f3[__r] = *((f16*)(wq_s + (lcur) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18))) * choreo::f32_to_f16(static_cast<float>((__frag_iv_j % 32 < 16 ? static_cast<int>(*((unsigned char*)wq_s + (lcur)*(4608) + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) % 16 : static_cast<int>(*((unsigned char*)wq_s + (lcur)*(4608) + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) / 16) - 8));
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
    [[maybe_unused]] auto anon_17 = (lo + last) * 2 + 1;
    auto __shape17_act = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __stride17_act = cute::make_stride(K, cute::Int<1>{});
    auto __layout17_act = cute::make_layout(__shape17_act, __stride17_act);
    auto __tensor17_act = cute::make_tensor(cute::make_gmem_ptr<f16>((f16*)act + (((last + (K + 127) / 1024 * blockIdx.z) * 2 + 1) * 64 + K * block_n * 128)), __layout17_act);
    auto __shape18_rhs_s1 = cute::make_shape(cute::Int<128>{}, cute::Int<64>{});
    auto __layout18_rhs_s1 = cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{}, __shape18_rhs_s1);
    auto __tensor18_rhs_s1 = cute::make_tensor(cute::make_smem_ptr<f16>((f16*)rhs_s1 + 0), __layout18_rhs_s1);
    if (K % 8 == 0) {
      choreo::tiled_copy<cute::Copy_Atom<cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>, f16>, 16, 8, 1, 8, true, true, false>(__tensor17_act, __tensor18_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - (((K + 127) / 1024 - 1 + (K + 127) / 1024 * blockIdx.z) * 2 + 1) * 64 < 64 ? K - (((K + cute::Int<127>{}) / cute::Int<1024>{} - 1 + (K + cute::Int<127>{}) / cute::Int<1024>{} * blockIdx.z) * cute::Int<2>{} + cute::Int<1>{}) * cute::Int<64>{} : cute::Int<64>{}))); });
      cute::cp_async_fence();
      a_next.trigger();
    } else {
      choreo::tiled_copy<cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<16>, f16>, 16, 8, 8, 8, true, true, false>(__tensor17_act, __tensor18_rhs_s1, [&](const auto& __coord) { return cute::elem_less(__coord, cute::make_shape((N - block_n * 128 < 128 ? N - block_n * cute::Int<128>{} : cute::Int<128>{}), (K - (((K + 127) / 1024 - 1 + (K + 127) / 1024 * blockIdx.z) * 2 + 1) * 64 < 64 ? K - (((K + cute::Int<127>{}) / cute::Int<1024>{} - 1 + (K + cute::Int<127>{}) / cute::Int<1024>{} * blockIdx.z) * cute::Int<2>{} + cute::Int<1>{}) * cute::Int<64>{} : cute::Int<64>{}))); });
      a_next.trigger();
    }
    choreo::rotate(wq_cur, wq_next);
    auto last_stage = ((last) % 2);
    wq_cur.wait();
    __syncthreads();
    a_cur.wait();
    __syncthreads();
    { // inner parallel-by: q4_0_wgmma_5120_split8_f16p_pipe.co:95.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      f16 lhs_f4[32];
      { // apply lhs_f4
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; ++__r) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          lhs_f4[__r] = *((f16*)(wq_s + (last_stage) * 4608 + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18))) * choreo::f32_to_f16(static_cast<float>((__frag_iv_j % 32 < 16 ? static_cast<int>(*((unsigned char*)wq_s + (last_stage)*(4608) + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) % 16 : static_cast<int>(*((unsigned char*)wq_s + (last_stage)*(4608) + (__frag_iv_i * 72) + (__frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) / 16) - 8));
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
    { // inner parallel-by: q4_0_wgmma_5120_split8_f16p_pipe.co:103.16
      [[maybe_unused]] auto __choreo_vg4id_x = threadIdx.x / 128;
      f16 lhs_f5[32];
      { // apply lhs_f5
        int __frag_iv_i = 0;
        int __frag_iv_j = 0;
        #pragma unroll
        for (int __r = 0; __r < 32; ++__r) {
          __frag_iv_i = ((threadIdx.x % 128) / 32 * 16 + ((__r) % 4) / 2 * 8 + (threadIdx.x % 128) % 32 / 4);
          __frag_iv_j = ((__r) / 4 * 8 + (threadIdx.x % 128) % 32 % 4 * 2 + (__r) % 2);
          lhs_f5[__r] = *((f16*)(wq_s + (last_stage) * 4608 + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18))) * choreo::f32_to_f16(static_cast<float>((__frag_iv_j % 32 < 16 ? static_cast<int>(*((unsigned char*)wq_s + (last_stage)*(4608) + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) % 16 : static_cast<int>(*((unsigned char*)wq_s + (last_stage)*(4608) + (__frag_iv_i * 72) + (36 + __frag_iv_j / 32 * 18 + 2 + __frag_iv_j % 32 % 16))) / 16) - 8));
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
  f16* output_s = (f16*)(anon_18 + 0);
  store_fragment_d_stmatrix_f32_f16_strided_q4_0_5120s8<CUTE_WGMMA_M64K16, 128, 136>(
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

void q4_0_wgmma_5120_split8_f16p_pipe(const choreo::spanned_view<choreo::u8, 2> & wq, const choreo::spanned_view<choreo::f16, 2> & wd, const choreo::spanned_view<choreo::f16, 2> & act, const choreo::spanned_view<choreo::f16, 3> & output) {
  __choreo_check_cuda_environment__();
  auto &K = act.shape()[1];
  auto &M = wq.shape()[0];
  auto &N = act.shape()[0];
  choreo::runtime_check(wq.shape()[1] == 2880, "shape inconsistent on the 1st parameter ('wq', dim: 1): expect: 2880, but got " + std::to_string(wq.shape()[1]) + ".");
  choreo::runtime_check(wd.shape()[1] == 1440, "shape inconsistent on the 2nd parameter ('wd', dim: 1): expect: 1440, but got " + std::to_string(wd.shape()[1]) + ".");
  choreo::runtime_check(output.shape()[0] == 8, "shape inconsistent on the 4th parameter ('output', dim: 0): expect: 8, but got " + std::to_string(output.shape()[0]) + ".");
  choreo::runtime_check(wq.shape()[0] == wd.shape()[0], "The shapes of the 1st parameter (dim: 0) and the 2nd parameter (dim: 0) are inconsistent.");
  choreo::runtime_check(wd.shape()[0] == output.shape()[1], "The shapes of the 2nd parameter (dim: 0) and the 4th parameter (dim: 1) are inconsistent.");
  choreo::runtime_check(act.shape()[0] == output.shape()[2], "The shapes of the 3rd parameter (dim: 0) and the 4th parameter (dim: 2) are inconsistent.");

  choreo::runtime_check(((static_cast<long long>(M) + 63LL) / 64LL > 0LL), "The 1st bound item of parallelby is invalid: should be greater than 0, q4_0_wgmma_5120_split8_f16p_pipe.co:38.13");
  choreo::runtime_check(((static_cast<long long>(N) + 127LL) / 128LL > 0LL), "The 2nd bound item of parallelby is invalid: should be greater than 0, q4_0_wgmma_5120_split8_f16p_pipe.co:38.22");
  choreo::runtime_check(((static_cast<long long>(K) + 127LL) / 1024LL != 0LL), "zero is detected for the 1st dim of the mdspan inside the with-in statement, q4_0_wgmma_5120_split8_f16p_pipe.co:42.20");
  dim3 __q4_0_wgmma_5120_split8_f16p_pipe_gdims0(((M + 63) / 64), ((N + 127) / 128), 8);
  dim3 __q4_0_wgmma_5120_split8_f16p_pipe_bdims0(128, 1, 1);
  __choreo_device_q4_0_wgmma_5120_split8_f16p_pipe<<<__q4_0_wgmma_5120_split8_f16p_pipe_gdims0, __q4_0_wgmma_5120_split8_f16p_pipe_bdims0, __q4_0_wgmma_5120_split8_f16p_pipe_bdims0.x / 32 * (int)sizeof(choreo::future_ring<6>) + (128 - 1)>>>(wq.data(), wd.data(), act.data(), output.data(), K, M, N);
  choreo::abend_true(cudaDeviceSynchronize());
}




