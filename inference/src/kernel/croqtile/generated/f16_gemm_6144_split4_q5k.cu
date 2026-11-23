// Hand-written kernel artifact for the Q5_K ssm_out row -- see
// f16_gemm_6144_split4_q5k.co for the intended CroqTile source. choreo
// 1.0.8.pre-beta cannot lower a fill of an mma operand from a thread loop
// (`apply` over a shared tile trips its codegen assertion, and a thread loop
// makes it pick an unswizzled descriptor for the operand), so this file is
// maintained by hand instead of regenerated. It mirrors
// generated/f16_gemm_6144_split4_f16p_pipe.cu: the same 64x128x64 WGMMA per
// output block, the same 4-way split-K partition (each block_k owns 12 whole
// 64-K pairs), the same swizzled B128 operand layouts, the same stmatrix f16
// partial store and the same __launch_bounds__(128, 1).
//
// What differs is the weight path. Instead of copying an f16 weight tile out of
// a per-call staging buffer, the kernel copies one 64-value K tile of a row's
// packed Q5_K block -- its 32 high-bit bytes and the 32 nibble bytes of its
// group pair -- into shared and decodes them into the swizzled f16 A tile in
// place, reading a compact per-group plane of (d*scale, minimum_scale*minimum)
// instead of 63 MB of f16 weights. The per-value expression is the staged
// kernel's: a and b are the plane's rounded f32 factors and the value is
// __fmaf_rn(a, q, -b), i.e. the FMUL/FMUL/FFMA/F2FP.F16 sequence
// q5_k_to_f16_kernel emits, so the f16 weights and the row's f16 partials stay
// bitwise.
//
// Repairs this artifact carries: the 72 KB pool of three activation tiles, two
// weight tiles, the two packed-byte stages and the f16 partial tile lives in
// dynamic shared memory with a 1024-byte-aligned base (the B128 swizzle needs
// it), so the launch opts into 73728 + 1023 bytes and the arm sets the attribute
// once; three blocks per SM still admit the 320-block launch in one wave. The
// in-shared fill writes the operand with regular stores, so it is fenced with
// fence_view_async_shared() before the WGMMA reads it; the activation side
// keeps cp.async and needs no fence.
// linear_arm.cu includes this file and owns the launch.

// Pool layout (all 1024-byte aligned): three 16 KB activation tiles, two 8 KB
// weight tiles, then two 4 KB packed-byte stages. The third activation tile and
// the second packed stage let the next tile's copies be issued before this
// tile's decode, so both overlap the decode and the WGMMA instead of
// serializing with them.
constexpr int kQ5KActStage = 3 * 128 * 64 * 2;
constexpr int kQ5KWeightStage = 2 * 64 * 64 * 2;
constexpr int kQ5KPackedStage = 2 * 64 * 64;
constexpr int kQ5KPoolBytes =
    kQ5KActStage + kQ5KWeightStage + kQ5KPackedStage;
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

__global__ __launch_bounds__(128, 1) void
__choreo_device_f16_gemm_6144_split4_q5k(const unsigned char* packed,
                                         const float* plane, f16* act,
                                         f16* output, unsigned K, unsigned M,
                                         unsigned N) {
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
    unsigned char* pq_s0 = reinterpret_cast<unsigned char*>(pool + 65536);
    unsigned char* pq_s1 = reinterpret_cast<unsigned char*>(pool + 69632);

    const int tid = threadIdx.x;
    const int row_base = static_cast<int>(blockIdx.x) * 64;
    const int col_base = static_cast<int>(blockIdx.y) * 128;
    // Each block_k owns cdiv(cdiv(K, TILE_K), SPLIT) K tiles, taken as whole
    // 64-K pairs; K is 6144 here (96 tiles, 12 pairs per split).
    const unsigned pairs = (K + 511) / 512;
    const unsigned first = blockIdx.z * pairs * 2;
    const long packed_row_bytes = static_cast<long>(K / 256) * 176;
    const long groups_per_row = static_cast<long>(K / 32);

    // The 4 KB packed stage of one tile: per row, bytes [0, 32) are the
    // 256-value block's high-bit bytes and [32, 64) its group pair's nibbles.
    auto load_packed = [&](unsigned tile, unsigned char* stage) {
        const unsigned block = tile >> 2;
        const unsigned group_pair = tile & 3;
        for (int chunk = tid; chunk < 256; chunk += 128) {
            const int row = chunk >> 2;
            const int part = chunk & 3;  // 0,1: high bits; 2,3: nibbles
            const long src_offset =
                static_cast<long>(row_base + row) * packed_row_bytes +
                static_cast<long>(block) * 176 +
                (part < 2 ? 16 + part * 16
                          : 48 + static_cast<long>(group_pair) * 32 +
                                (part - 2) * 16);
            q5k_cp_async_16(stage + row * 64 + part * 16, packed + src_offset,
                            true);
        }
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
    // loads the group's four 16-byte qh words and four ql words, its single
    // plane pair, and writes four 16-byte stores through the swizzled layout.
    // The group's nibble shift and its qh bit position are hoisted per thread
    // and the words are pre-masked, so the per-value work is a constant byte
    // extract, one bit test, one IMAD for q and the fused multiply-add that
    // q5_k_to_f16_kernel compiles to.
    auto decode = [&](unsigned tile, const unsigned char* stage,
                      f16* tile_smem) {
        auto dst = q5k_weight_tile(tile_smem);
        const int row = tid >> 1;
        const int group = tid & 1;
        const int j0 = group * 32;
        const unsigned char* base = stage + row * 64;
        const uint4 qh0 = *reinterpret_cast<const uint4*>(base);
        const uint4 qh1 = *reinterpret_cast<const uint4*>(base + 16);
        const uint4 ql0 = *reinterpret_cast<const uint4*>(base + 32);
        const uint4 ql1 = *reinterpret_cast<const uint4*>(base + 48);
        const int high_bit = 2 * static_cast<int>(tile & 3u) + group;
        const unsigned nshift = group ? 4u : 0u;
        const unsigned nibble_mask = 0x0F0F0F0Fu;
        const unsigned nib[8] = {
            (ql0.x >> nshift) & nibble_mask, (ql0.y >> nshift) & nibble_mask,
            (ql0.z >> nshift) & nibble_mask, (ql0.w >> nshift) & nibble_mask,
            (ql1.x >> nshift) & nibble_mask, (ql1.y >> nshift) & nibble_mask,
            (ql1.z >> nshift) & nibble_mask, (ql1.w >> nshift) & nibble_mask};
        const unsigned bit[8] = {qh0.x >> high_bit, qh0.y >> high_bit,
                                 qh0.z >> high_bit, qh0.w >> high_bit,
                                 qh1.x >> high_bit, qh1.y >> high_bit,
                                 qh1.z >> high_bit, qh1.w >> high_bit};
        const long gk = static_cast<long>(tile) * 2 + group;
        const float2 factors = __ldg(reinterpret_cast<const float2*>(
            plane + (static_cast<long>(row_base + row) * groups_per_row + gk) *
                        2));
#pragma unroll
        for (int part = 0; part < 4; ++part) {
            alignas(16) f16 values[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int index = part * 8 + i;
                const unsigned low =
                    (nib[index >> 2] >> (8 * (index & 3))) & 0x0Fu;
                const unsigned high =
                    (bit[index >> 2] >> (8 * (index & 3))) & 1u;
                const int q = static_cast<int>(low) + static_cast<int>(high) * 16;
                values[i] = __float2half(
                    __fmaf_rn(factors.x, static_cast<float>(q), -factors.y));
            }
            *reinterpret_cast<cute::uint128_t*>(&dst(row, j0 + part * 8)) =
                *reinterpret_cast<const cute::uint128_t*>(values);
        }
    };

    float acc[64];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i] = 0.0f;

    const unsigned tile_count = pairs * 2;
    load_packed(first, pq_s0);
    load_act(first, act_s0);
    cute::cp_async_fence();

    for (unsigned i = 0; i < tile_count; ++i) {
        const unsigned tile = first + i;
        const unsigned act_index = i % 3u;
        f16* w_cur = (i & 1u) ? w_s1 : w_s0;
        f16* rhs_cur = act_index == 0 ? act_s0
                        : act_index == 1 ? act_s1
                                         : act_s2;
        cute::cp_async_wait<0>();
        __syncthreads();
        // Issue the next tile's copies before this tile's decode. Their stages
        // are the ones the batch drained at the end of the previous iteration
        // (activation by 3, packed bytes by 2), so the async copies overlap
        // both the decode and this tile's WGMMA instead of serializing.
        if (i + 1 < tile_count) {
            const unsigned next_act = (i + 1) % 3u;
            load_packed(first + i + 1, ((i + 1) & 1u) ? pq_s1 : pq_s0);
            load_act(first + i + 1, next_act == 0 ? act_s0
                                    : next_act == 1 ? act_s1
                                                    : act_s2);
            cute::cp_async_fence();
        }
        decode(tile, (i & 1u) ? pq_s1 : pq_s0, w_cur);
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
    auto out_tile = cute::make_tensor(
        cute::make_smem_ptr<f16>(out_s),
        cute::make_layout(cute::make_shape(cute::Int<64>{}, cute::Int<128>{}),
                          cute::make_stride(cute::Int<128>{},
                                            cute::Int<1>{})));
    choreo::store_fragment_d_stmatrix_f32_f16<CUTE_WGMMA_M64K16, 128>(out_tile,
                                                                     acc);
    __syncthreads();
    for (int chunk = tid; chunk < 1024; chunk += 128) {
        const int row = chunk >> 4;
        const int col = (chunk & 15) * 8;
        const long dst = (static_cast<long>(blockIdx.z) * M +
                          (row_base + row)) *
                             N +
                         (col_base + col);
        *reinterpret_cast<cute::uint128_t*>(output + dst) =
            *reinterpret_cast<const cute::uint128_t*>(out_s + row * 128 + col);
    }
}
