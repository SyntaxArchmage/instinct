// Hand-written kernel artifact for the Q5_K ssm_out row -- see
// f16_gemm_6144_split4_q5k.co for the intended CroqTile source. choreo
// 1.0.8.pre-beta cannot lower a fill of an mma operand from a thread loop
// (`apply` over a shared tile trips its codegen assertion, and a thread loop
// makes it pick an unswizzled descriptor for the operand), so this file is
// maintained by hand instead of regenerated. It mirrors
// generated/f16_gemm_6144_split4_f16p_pipe.cu: the same 64x128x64 WGMMA per
// output block, the same 4-way split-K partition (each block_k owns 12 whole
// 64-K pairs), the same swizzled B128 operand layouts, the same stmatrix f16
// partial store (through a local 136-f16-stride bank-conflict-free helper in
// the reused activation pool) and the same __launch_bounds__(128, 1).
//
// What differs is the weight path. Instead of copying an f16 weight tile out of
// a per-call staging buffer, the kernel copies one 64-value K tile of a row's
// packed Q5_K block -- its 32 high-bit bytes, the 32 nibble bytes of its group
// pair and the block's 16-byte header -- into shared and decodes them into the
// swizzled f16 A tile in place, deriving each group's two f32 factors from the
// staged header instead of staging 63 MB of f16 weights or a per-call factor
// plane. The per-value expression is the staged kernel's: a and b are the
// group's rounded f32 factors and the value is __fmaf_rn(a, q, -b), i.e. the
// FMUL/FMUL/FFMA/F2FP.F16 sequence q5_k_to_f16_kernel emits. The factors use
// the same d / minimum_scale / scale_min extraction and the same two f32
// multiplies that kernel performs; the staged 16-byte block header is loaded as
// one uint4 and the group's scale/min bytes are extracted from those registers
// instead of issuing narrow conflicting shared loads, so the f16 weights and
// the row's f16 partials stay bitwise. The decode folds each value's nibble
// and its group's
// high bit into one 5-bit byte at a per-thread hoisted shift, so a single byte
// permute yields q, and two adjacent values share one round-to-nearest F16x2
// conversion of the same f32 product (the bits are unchanged).
//
// Repairs this artifact carries: the 74 KB pool of three activation tiles, two
// weight tiles, the hq and ql packed stages and the f16 partial tile lives in
// dynamic shared memory with a 1024-byte-aligned base (the B128 swizzle needs
// it), so the launch opts into 75776 + 1023 bytes and the arm sets the attribute
// once; three blocks per SM still admit the 320-block launch in one wave. The
// in-shared fill writes the operand with regular stores, so it is fenced with
// fence_view_async_shared() before the WGMMA reads it; the activation side
// keeps cp.async and needs no fence. The f16 output tile uses a 136-f16
// (272 B) row stride (17,408 B at act_s0 + 0) so the stmatrix epilogue loses
// its 8-way bank conflict; the shared->global copy reads the same logical
// [64, 128] layout at stride 136 and global partials stay bitwise.
// Programmatic dependent launch: the hand-written kernel calls chain_wait()
// before its first global access and chain_trigger() after its last partial
// store, matching the Q4_0 and Q4_1 sibling arms; both are no-ops on an
// unchained launch.
// linear_arm.cu includes this file and owns the launch.

// Pool layout (all 1024-byte aligned): three 16 KB activation tiles, two 8 KB
// weight tiles, then the block-scoped hq stages (2 x 64 rows x 48 B: the
// 256-value block's 16-byte header plus its 32 qh bytes) and the per-tile ql
// stages (2 x 64 rows x 32 B: the group pair's nibbles). hq is loaded once per
// 256-value block and shared by its four group-pair tiles while ql is loaded
// per tile, so the block's header/qh bytes are not reloaded on every tile; the
// combined packed footprint stays 10,240 B. The third activation tile and the
// second hq/ql stages let the next tile's (or next block's) copies be issued
// before this tile's decode, so both overlap the decode and the WGMMA instead
// of serializing with them.
constexpr int kQ5KActStage = 3 * 128 * 64 * 2;
constexpr int kQ5KWeightStage = 2 * 64 * 64 * 2;
constexpr int kQ5KHqRow = 16 + 32;
constexpr int kQ5KQlRow = 32;
constexpr int kQ5KHqStage = 2 * 64 * kQ5KHqRow;
constexpr int kQ5KQlStage = 2 * 64 * kQ5KQlRow;
constexpr int kQ5KPoolBytes =
    kQ5KActStage + kQ5KWeightStage + kQ5KHqStage + kQ5KQlStage;
constexpr int kQ5KSharedBytes = kQ5KPoolBytes + (1024 - 1);

// One 16-byte cp.async of raw bytes (packed Q5_K bytes or an f16 element run).
__device__ __forceinline__ void q5k_cp_async_16(void* smem, const void* gmem,
                                                bool pred) {
    cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t,
                                          cute::uint128_t>::copy(
        *static_cast<const cute::uint128_t*>(gmem),
        *static_cast<cute::uint128_t*>(smem), pred);
}

// The swizzled operand tiles the WGMMA reads: a [64, 64] weight tile and the
// [128, 64] activation tile, both K-major B128, exactly as the generated
// kernel's dma.copy.swiz<128> produced them.
__device__ __forceinline__ auto q5k_weight_tile(f16* tile) {
    return cute::make_tensor(
        cute::make_smem_ptr<f16>(tile),
        cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{},
                            cute::make_shape(cute::Int<64>{}, cute::Int<64>{})));
}

__device__ __forceinline__ auto q5k_act_tile(f16* tile) {
    return cute::make_tensor(
        cute::make_smem_ptr<f16>(tile),
        cute::tile_to_shape(cute::SM90::GMMA::Layout_K_SW128_Atom<f16>{},
                            cute::make_shape(cute::Int<128>{},
                                             cute::Int<64>{})));
}

// Fold one 4-value pair of source words into four bytes whose low 5 bits are
// the values' q: bits [0, 4) take the ql nibble selected by `nibble_shift` and
// bit 4 takes the qh bit of the tile's group selected by `high_shift`. Both
// shifts are per-thread constants, so the per-value extract is one byte
// permute of the folded word.
__device__ __forceinline__ unsigned q5k_fold(unsigned ql, unsigned qh,
                                             unsigned nibble_shift,
                                             unsigned high_shift) {
    return ((ql >> nibble_shift) & 0x0F0F0F0Fu) |
           (((qh >> high_shift) & 0x01010101u) << 4);
}

// Local f32->f16 stmatrix store with an explicit shared row stride: the output
// tile is padded to 136 f16 per row so the eight 16-row stmatrix fragments land
// on disjoint banks. The conversion and register packing match choreo's
// store_fragment_d_stmatrix_f32_f16; only the row stride changes.
template <class MMA, int N, int Stride>
__device__ static inline void store_fragment_d_stmatrix_f32_f16_strided_q5k(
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

__global__ __launch_bounds__(128, 1) void
__choreo_device_f16_gemm_6144_split4_q5k(const unsigned char* packed, f16* act,
                                         f16* output, unsigned K, unsigned M,
                                         unsigned N) {
    instinct::kernel::cuda::chain_wait();
    extern __shared__ char __q5k_shared[];
    char* pool = reinterpret_cast<char*>(
        (reinterpret_cast<std::uintptr_t>(__q5k_shared) + 1023u) &
        ~static_cast<std::uintptr_t>(1023u));
    // The operand stages rotate by tile index: activation by 3, weight and
    // packed bytes by 2.
    f16* act_s0 = reinterpret_cast<f16*>(pool);
    f16* act_s1 = reinterpret_cast<f16*>(pool + 16384);
    f16* act_s2 = reinterpret_cast<f16*>(pool + 32768);
    f16* w_s0 = reinterpret_cast<f16*>(pool + 49152);
    f16* w_s1 = reinterpret_cast<f16*>(pool + 57344);
    unsigned char* hq_s0 = reinterpret_cast<unsigned char*>(pool + 65536);
    unsigned char* hq_s1 =
        reinterpret_cast<unsigned char*>(pool + 65536 + 64 * kQ5KHqRow);
    unsigned char* ql_s0 = reinterpret_cast<unsigned char*>(
        pool + 65536 + kQ5KHqStage);
    unsigned char* ql_s1 = reinterpret_cast<unsigned char*>(
        pool + 65536 + kQ5KHqStage + 64 * kQ5KQlRow);

    const int tid = threadIdx.x;
    const int row_base = static_cast<int>(blockIdx.x) * 64;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    // Each block_k owns cdiv(cdiv(K, TILE_K), SPLIT) K tiles, taken as whole
    // 64-K pairs; K is 6144 here (96 tiles, 12 pairs per split).
    const unsigned pairs = (K + 511) / 512;
    const unsigned first = blockIdx.z * pairs * 2;
    const long packed_row_bytes = static_cast<long>(K / 256) * 176;

    // The block-scoped hq stage: per row, bytes [0, 16) are the 256-value
    // block's header (d, minimum scale, 12 scale/min bytes) and [16, 48) its
    // 32 high-bit bytes qh. The three 16-byte chunks of a row are copied in
    // sorted order by consecutive lanes (192 chunks over the 128 threads).
    auto load_block = [&](unsigned tile, unsigned char* stage) {
        const unsigned block = tile >> 2;
        for (int chunk = tid; chunk < 192; chunk += 128) {
            const int row = chunk / 3;
            const int part = chunk - row * 3;
            const long src_offset =
                static_cast<long>(row_base + row) * packed_row_bytes +
                static_cast<long>(block) * 176 + part * 16;
            q5k_cp_async_16(stage + chunk * 16, packed + src_offset, true);
        }
    };

    // The per-tile ql stage: per row, the 32 nibble bytes of this group pair,
    // [48 + group_pair * 32, + 32) of the block; one 16-byte chunk per thread.
    auto load_ql = [&](unsigned tile, unsigned char* stage) {
        const unsigned block = tile >> 2;
        const unsigned group_pair = tile & 3;
        const int row = tid >> 1;
        const int part = tid & 1;
        const long src_offset =
            static_cast<long>(row_base + row) * packed_row_bytes +
            static_cast<long>(block) * 176 + 48 +
            static_cast<long>(group_pair) * 32 + part * 16;
        q5k_cp_async_16(stage + row * kQ5KQlRow + part * 16,
                        packed + src_offset, true);
    };

    // The activation tile: 128 rows x 64 K values, 16 bytes per chunk. Rows
    // past N are zero-filled exactly like the generated copy's zfill.
    auto load_act = [&](unsigned tile, f16* tile_smem) {
        auto dst = q5k_act_tile(tile_smem);
        for (int chunk = tid; chunk < 1024; chunk += 128) {
            const int row = chunk >> 3;
            const int j0 = (chunk & 7) * 8;
            const int act_row = col_base + row;
            const f16* src = act + static_cast<long>(act_row) * K +
                             static_cast<long>(tile) * 64 + j0;
            q5k_cp_async_16(&dst(row, j0), src, act_row < static_cast<int>(N));
        }
    };

    // Decode one tile: one thread owns a whole 32-value group of one row, so it
    // loads the group's four 16-byte qh words, four ql words and its block's
    // 16-byte header, derives the group's two f32 factors from the header, and
    // writes four 16-byte stores through the swizzled layout. Each 4-value
    // source word folds its nibbles and its group's high bits into one byte per
    // value (bits [0, 4) from ql, bit 4 from qh) at a per-thread hoisted shift,
    // so the per-value work is one byte permute for the whole 5-bit q, one I2F,
    // the fused multiply-add that q5_k_to_f16_kernel compiles to, and one half
    // of an F16x2 conversion.
    auto decode = [&](unsigned tile, const unsigned char* hq_stage,
                      const unsigned char* ql_stage, f16* tile_smem) {
        auto dst = q5k_weight_tile(tile_smem);
        const int row = tid >> 1;
        const int group = tid & 1;
        const int j0 = group * 32;
        const unsigned char* hq = hq_stage + row * kQ5KHqRow;
        const unsigned char* ql = ql_stage + row * kQ5KQlRow;
        const uint4 qh0 = *reinterpret_cast<const uint4*>(hq + 16);
        const uint4 qh1 = *reinterpret_cast<const uint4*>(hq + 32);
        const uint4 ql0 = *reinterpret_cast<const uint4*>(ql);
        const uint4 ql1 = *reinterpret_cast<const uint4*>(ql + 16);
        // The tile's two groups are the block's pair 2p and 2p+1, so this
        // index selects each group's qh bit and its scale/min pair.
        const int group_in_block = 2 * static_cast<int>(tile & 3u) + group;
        const unsigned nshift = group ? 4u : 0u;
        const unsigned qshift = static_cast<unsigned>(group_in_block);
        const unsigned q5[8] = {
            q5k_fold(ql0.x, qh0.x, nshift, qshift),
            q5k_fold(ql0.y, qh0.y, nshift, qshift),
            q5k_fold(ql0.z, qh0.z, nshift, qshift),
            q5k_fold(ql0.w, qh0.w, nshift, qshift),
            q5k_fold(ql1.x, qh1.x, nshift, qshift),
            q5k_fold(ql1.y, qh1.y, nshift, qshift),
            q5k_fold(ql1.z, qh1.z, nshift, qshift),
            q5k_fold(ql1.w, qh1.w, nshift, qshift)};
        const uint4 header = *reinterpret_cast<const uint4*>(hq);
        const float d = __half2float(
            __ushort_as_half(static_cast<unsigned short>(header.x)));
        const float minimum_scale = __half2float(
            __ushort_as_half(static_cast<unsigned short>(header.x >> 16)));
        int scale = 0;
        int minimum = 0;
        if (group_in_block < 4) {
            const unsigned shift = static_cast<unsigned>(group_in_block) * 8u;
            scale = static_cast<int>((header.y >> shift) & 0x3Fu);
            minimum = static_cast<int>((header.z >> shift) & 0x3Fu);
        } else {
            const unsigned shift = static_cast<unsigned>(group_in_block - 4) * 8u;
            const int low = static_cast<int>((header.y >> shift) & 0xFFu);
            const int high = static_cast<int>((header.z >> shift) & 0xFFu);
            const int top = static_cast<int>((header.w >> shift) & 0xFFu);
            scale = (top & 0x0F) | ((low >> 6) << 4);
            minimum = (top >> 4) | ((high >> 6) << 4);
        }
        const float2 factors =
            make_float2(d * static_cast<float>(scale),
                        minimum_scale * static_cast<float>(minimum));
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            alignas(16) f16 values[8];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                // Pairs 0-1 read the part's first folded word, pairs 2-3 its
                // second, two adjacent byte lanes each; the permute zero-fills
                // the other three bytes, so the lane is already the integer q.
                const unsigned word = q5[part * 2 + (pair >> 1)];
                const unsigned lane = (pair & 1) * 2;
                const float a = __fmaf_rn(factors.x,
                                          static_cast<float>(__byte_perm(
                                              word, 0u, 0x4440u | lane)),
                                          -factors.y);
                const float b = __fmaf_rn(factors.x,
                                          static_cast<float>(__byte_perm(
                                              word, 0u, 0x4440u | (lane + 1))),
                                          -factors.y);
                *reinterpret_cast<__half2*>(values + pair * 2) =
                    __floats2half2_rn(a, b);
            }
            *reinterpret_cast<cute::uint128_t*>(&dst(row, j0 + part * 8)) =
                *reinterpret_cast<const cute::uint128_t*>(values);
        }
    };

    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

    const unsigned tile_count = pairs * 2;
    load_block(first, hq_s0);
    load_ql(first, ql_s0);
    load_act(first, act_s0);
    cute::cp_async_fence();

    for (unsigned i = 0; i < tile_count; ++i) {
        const unsigned tile = first + i;
        const unsigned act_index = i % 3u;
        f16* w_cur = (i & 1u) ? w_s1 : w_s0;
        f16* rhs_cur = act_index == 0 ? act_s0
                        : act_index == 1 ? act_s1
                                         : act_s2;
        const unsigned char* hq_cur = ((i / 4u) & 1u) ? hq_s1 : hq_s0;
        const unsigned char* ql_cur = (i & 1u) ? ql_s1 : ql_s0;
        cute::cp_async_wait<0>();
        __syncthreads();
        // Issue the next tile's copies before this tile's decode. Their stages
        // are the ones the batch drained at the end of the previous iteration
        // (activation by 3, ql by 2), so the async copies overlap both the
        // decode and this tile's WGMMA instead of serializing. The 256-value
        // block's hq stage is loaded once when the next block starts, into the
        // buffer the block two back already left behind.
        if (i + 1 < tile_count) {
            const unsigned next_act = (i + 1) % 3u;
            load_ql(first + i + 1, ((i + 1) & 1u) ? ql_s1 : ql_s0);
            load_act(first + i + 1, next_act == 0 ? act_s0
                                    : next_act == 1 ? act_s1
                                                    : act_s2);
            if ((i + 1) % 4u == 0u) {
                load_block(first + i + 1,
                           (((i + 1) / 4u) & 1u) ? hq_s1 : hq_s0);
            }
            cute::cp_async_fence();
        }
        decode(tile, hq_cur, ql_cur, w_cur);
        cutlass::arch::fence_view_async_shared();
        __syncthreads();
        choreo::warpgroup_fence_operand(acc);
        choreo::warpgroup_arrive();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            f16* w_ptr = w_cur + ((k * 16) & 63) + (k * 16 / 64) * 4096;
            f16* rhs_ptr = rhs_cur + ((k * 16) & 63) + (k * 16 / 64) * 8192;
            const std::uint64_t desc_w =
                choreo::wgmma_make_smem_desc<choreo::WGMMA_MajorOrder::K_MAJOR,
                                             choreo::WGMMA_Swizzle::B128>(
                    w_ptr);
            const std::uint64_t desc_rhs =
                choreo::wgmma_make_smem_desc<choreo::WGMMA_MajorOrder::K_MAJOR,
                                             choreo::WGMMA_Swizzle::B128>(
                    rhs_ptr);
            cute::SM90::GMMA::MMA_64x128x16_F32F16F16_SS<
                static_cast<cute::SM90::GMMA::Major>(0),
                static_cast<cute::SM90::GMMA::Major>(0)>::fma(
                desc_w, desc_rhs, acc[0], acc[1], acc[2], acc[3], acc[4],
                acc[5], acc[6], acc[7], acc[8], acc[9], acc[10], acc[11],
                acc[12], acc[13], acc[14], acc[15], acc[16], acc[17], acc[18],
                acc[19], acc[20], acc[21], acc[22], acc[23], acc[24], acc[25],
                acc[26], acc[27], acc[28], acc[29], acc[30], acc[31], acc[32],
                acc[33], acc[34], acc[35], acc[36], acc[37], acc[38], acc[39],
                acc[40], acc[41], acc[42], acc[43], acc[44], acc[45], acc[46],
                acc[47], acc[48], acc[49], acc[50], acc[51], acc[52], acc[53],
                acc[54], acc[55], acc[56], acc[57], acc[58], acc[59], acc[60],
                acc[61], acc[62], acc[63]);
        }
        choreo::warpgroup_commit_batch();
        // One batch may stay in flight: it reads the other operand stages, so
        // the next iteration can decode into this one. Draining here is what
        // frees the weight and activation stages two indices back.
        choreo::warpgroup_wait<1>();
        choreo::warpgroup_fence_operand(acc);
    }
    choreo::warpgroup_wait<0>();
    choreo::warpgroup_fence_operand(acc);
    __syncthreads();

    // f16 partials: the stmatrix lowering lands the accumulator in a [64, 128]
    // shared tile, then 16-byte stores write it to output[block_k, row, col].
    f16* out_s = act_s0;
    store_fragment_d_stmatrix_f32_f16_strided_q5k<CUTE_WGMMA_M64K16, 128, 136>(
        out_s, reinterpret_cast<float*>(acc));
    __syncthreads();
    for (int chunk = tid; chunk < 1024; chunk += 128) {
        const int row = chunk >> 4;
        const int col = (chunk & 15) * 8;
        const long dst = (static_cast<long>(blockIdx.z) * M +
                          (row_base + row)) *
                             N +
                         (col_base + col);
        *reinterpret_cast<cute::uint128_t*>(output + dst) =
            *reinterpret_cast<const cute::uint128_t*>(out_s + row * 136 + col);
    }
    // Last global write is issued; let the next chained kernel start while this
    // grid drains its final wave. No-op on an unchained launch.
    instinct::kernel::cuda::chain_trigger();
}
