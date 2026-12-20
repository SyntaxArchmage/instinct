#include "attention.h"

#include "activation.cuh"
#include "batch_limits.h"
#include "launch.cuh"
#include "q8_workspace.cuh"
#include "reduction.cuh"
#include "rope.h"

#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
namespace {
constexpr float kLog2E = 1.4426950408889634f;
// The split kernel's block shape. Each warp owns a private K/V tile and the
// warps are register-bound (96), so the block width sets how much of the
// register tail the launch reaches: three warps fit six CTAs (18 warps/SM)
// where four fit five (20). Measured on the deep row, the narrower block is
// consistently faster even with two warps fewer resident — the register
// quantizer caps three-warp blocks at six CTAs, so this is not an occupancy
// win, but less per-SM pipe contention at the same 4 KB tile per warp; see
// 08 §10 for the paired A/B and the rejected 24-warp launch-bounds
// alternative (64 B/thread spill, +9.3%).
constexpr int kSplitWarpsPerBlock = 3;
// Warps per (sequence, head) in the combine: each owns a contiguous slice of the
// split range, so the combine's serial chain is that much shorter and the
// one-block-per-head grid puts more warps on each active SM (32 warps fill the
// 1024-thread block and give each one 4 splits of the 27B's 128-split head).
constexpr int kCombineWarps = 32;
constexpr int split_block_count(int warps) {
    return (warps + kSplitWarpsPerBlock - 1) / kSplitWarpsPerBlock;
}

// Loads this lane's Values-element span at `offset` out of `base`. The default
// layout is lane-strided: element 32*i + lane. Wide is the prefill layout: one
// float4 per 128-element half of the head dim, i.e. lane L owns elements
// 4L..4L+3 of each half, so a span is Values/4 16-byte loads instead of Values
// 4-byte ones. Values must be a multiple of 4 for that, which also keeps every
// span offset a multiple of 128 floats, so the float4 accesses are aligned for
// any 16-byte-aligned base. The per-element arithmetic does not move; only which
// lane holds which element does, so a lane's dot partial is regrouped. q must use
// the same layout as K (the dot pairs their lane partials) and V the same layout
// as the output store; the prefill kernels therefore select one layout per
// instance and the decode paths stay strided.
template <int Values, bool Wide = false>
__device__ __forceinline__ void load_span(const float* base, int lane,
                                          std::size_t offset,
                                          float (&values)[Values]) {
    if constexpr (Wide) {
        static_assert(Values % 4 == 0, "the wide span layout needs whole float4s");
#pragma unroll
        for (int half = 0; half < Values / 4; ++half) {
            const float4 group = *reinterpret_cast<const float4*>(
                base + offset + 128 * half + 4 * lane);
            values[4 * half + 0] = group.x;
            values[4 * half + 1] = group.y;
            values[4 * half + 2] = group.z;
            values[4 * half + 3] = group.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            values[i] = base[offset + lane + 32 * i];
        }
    }
}

// Pointer-shaped load_span for the prefill key walk. The caller folds this
// lane's own offset into the pointer once (4*lane in the wide layout, lane in
// the strided one) and advances it by the cache span, so a key step carries no
// per-load address recomputation; the addresses it forms are byte-for-byte
// load_span's.
template <int Values, bool Wide>
__device__ __forceinline__ void load_span_ptr(const float* p,
                                              float (&values)[Values]) {
    if constexpr (Wide) {
        static_assert(Values % 4 == 0, "the wide span layout needs whole float4s");
#pragma unroll
        for (int half = 0; half < Values / 4; ++half) {
            const float4 group = *reinterpret_cast<const float4*>(p + 128 * half);
            values[4 * half + 0] = group.x;
            values[4 * half + 1] = group.y;
            values[4 * half + 2] = group.z;
            values[4 * half + 3] = group.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < Values; ++i) values[i] = p[32 * i];
    }
}

// Same load, pre-scaled: q is scaled by 1/sqrt(d)*log2(e) once on the way into
// the online softmax.
template <int Values, bool Wide = false>
__device__ __forceinline__ void load_span_scaled(const float* base, int lane,
                                                 std::size_t offset, float scale,
                                                 float (&values)[Values]) {
    load_span<Values, Wide>(base, lane, offset, values);
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        values[i] *= scale;
    }
}

// Writes this lane's span back, scaled once on the way out. Mirrors load_span,
// including the wide layout.
template <int Values, bool Wide = false>
__device__ __forceinline__ void store_span(float* base, int lane,
                                           std::size_t offset, float scale,
                                           const float (&values)[Values]) {
    if constexpr (Wide) {
        static_assert(Values % 4 == 0, "the wide span layout needs whole float4s");
#pragma unroll
        for (int half = 0; half < Values / 4; ++half) {
            *reinterpret_cast<float4*>(base + offset + 128 * half + 4 * lane) =
                make_float4(values[4 * half + 0] * scale, values[4 * half + 1] * scale,
                            values[4 * half + 2] * scale, values[4 * half + 3] * scale);
        }
    } else {
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            base[offset + lane + 32 * i] = values[i] * scale;
        }
    }
}

// Base-2 exponential that flushes results below 2^-126 to zero. The deep
// prefill split uses it to skip the denormal fix-up that exp2f's compiled
// form carries; normal-range results are the same MUFU value.
__device__ __forceinline__ float exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// One online-softmax update for a new key score; shared by the single- and
// multi-head instantiations so their per-head arithmetic is identical. Ftz
// selects exp2_ftz for the weights; the default keeps exp2f.
template <int Values, bool Ftz = false>
__device__ __forceinline__ void softmax_update(float score,
                                               const float (&value)[Values],
                                               float (&acc)[Values],
                                               float& running_max,
                                               float& running_sum) {
    if (score > running_max) {
        const float old_weight = Ftz ? exp2_ftz(running_max - score) : exp2f(running_max - score);
        running_sum *= old_weight;
#pragma unroll
        for (int i = 0; i < Values; ++i) acc[i] *= old_weight;
        running_max = score;
        running_sum += 1.0f;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            acc[i] += value[i];
        }
    } else {
        const float weight = Ftz ? exp2_ftz(score - running_max) : exp2f(score - running_max);
        running_sum += weight;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            acc[i] += weight * value[i];
        }
    }
}

// Sums two rows' per-lane partials across the warp in one butterfly, six
// shuffles instead of the two 5-step warp_sum chains' ten. Stage 1 (xor 16)
// keeps one row per 16-lane half and sends the other row to the partner half,
// so each lane holds the pair sum of its row; four xor stages inside the half
// reduce that row to its warp total, and one xor-16 exchange hands the other
// half the other row's total. Every lane ends with both totals.
__device__ __forceinline__ void warp_sum_pair(float& row0, float& row1) {
    const bool upper = (threadIdx.x & 16) != 0;
    const float keep = upper ? row1 : row0;
    const float send = upper ? row0 : row1;
    float sum = keep + __shfl_xor_sync(0xFFFFFFFFu, send, 16);
#pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
    }
    const float other = __shfl_xor_sync(0xFFFFFFFFu, sum, 16);
    row0 = upper ? other : sum;
    row1 = upper ? sum : other;
}

// One key's contribution to every head of the unit: all dots are reduced
// before any softmax update, so nvcc pipelines the independent shuffle chains
// into one block instead of serializing H dependent 5-step reductions. The
// register and the cp.async paths both call this, which keeps their per-key
// arithmetic bitwise-identical. Paired selects the one-row prefill reduction
// the tiled kernel's pair tree uses (see warp_sum_pair, with a zero partner
// row), so the rowwise prefill path stays bitwise with the tile; decode keeps
// warp_sum.
template <int Values, int HeadsPerWarp, bool Paired = false>
__device__ __forceinline__ void attend_key_update(
    const float (&q_values)[HeadsPerWarp][Values],
    const float (&current_k)[Values], const float (&current_v)[Values],
    float (&acc)[HeadsPerWarp][Values],
    float (&running_max)[HeadsPerWarp], float (&running_sum)[HeadsPerWarp]) {
    float scores[HeadsPerWarp];
#pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            dot += q_values[h][i] * current_k[i];
        }
        scores[h] = dot;
    }
    if constexpr (Paired) {
        static_assert(HeadsPerWarp == 1, "the paired reduction is one row");
        float partner = 0.0f;
        warp_sum_pair(scores[0], partner);
    } else {
#pragma unroll
        for (int h = 0; h < HeadsPerWarp; ++h) scores[h] = warp_sum(scores[h]);
    }
#pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        softmax_update<Values>(scores[h], current_v, acc[h], running_max[h],
                               running_sum[h]);
    }
}

// Online softmax over keys [begin, end) for a warp's HeadsPerWarp q-heads.
// Each lane owns Values value positions and every head of the warp reads the
// same K/V; q is pre-scaled by 1/sqrt(d)*log2(e), so scores and the running
// max live in log2 units and exp2f is a single MUFU. Each head runs the same
// per-key update sequence whether it shares the warp with other heads or not,
// so a multi-head warp is bitwise with HeadsPerWarp = 1. The next key's K/V
// are loaded before the current key's dot reduction, so the dependent shuffle
// chain hides that load latency.
template <int Values, int HeadsPerWarp, bool Wide = false, bool Paired = false>
__device__ __forceinline__ void attend_range(
    const float (&q_values)[HeadsPerWarp][Values], const float* k, const float* v,
    int kv_head, int kv_heads, int begin, int end,
    float (&acc)[HeadsPerWarp][Values],
    float (&running_max)[HeadsPerWarp], float (&running_sum)[HeadsPerWarp]) {
    const int lane = threadIdx.x & 31;
    constexpr int kHeadDim = Values * 32;
    const std::size_t span = static_cast<std::size_t>(kv_heads) * kHeadDim;
    std::size_t offset =
        static_cast<std::size_t>(begin) * span + kv_head * kHeadDim;
    if constexpr (HeadsPerWarp == 1 && !Wide && !Paired) {
        // Shallow group decode (attention_batch_kernel) is a single warp
        // running the whole key chain on 12 blocks over 114 SMs, so it is
        // latency-bound on K/V loads: one key of lookahead covers ~100-200
        // cycles of update while an L2/DRAM load takes ~300-600. Keep a
        // ring of kDecodePrefetchKeys future K/V slots in registers with
        // compile-time slot indices (the chunk loop is fully unrolled) and
        // refill each slot right after it is consumed, so the key j+s+D load
        // overlaps the j+s+1..j+s+D-1 updates. The key order, load addresses,
        // dot terms, warp_sum and softmax_update calls are the scalar loop's,
        // so results stay bitwise.
        constexpr int kDecodePrefetchKeys = 6;
        const int count = end - begin;
        if (count <= 0) return;
        float k_buf[kDecodePrefetchKeys][Values];
        float v_buf[kDecodePrefetchKeys][Values];
#pragma unroll
        for (int s = 0; s < kDecodePrefetchKeys; ++s) {
            if (s < count) {
                const std::size_t slot_offset =
                    offset + static_cast<std::size_t>(s) * span;
                load_span<Values, false>(k, lane, slot_offset, k_buf[s]);
                load_span<Values, false>(v, lane, slot_offset, v_buf[s]);
            }
        }
        for (int base = 0; base < count; base += kDecodePrefetchKeys) {
#pragma unroll
            for (int s = 0; s < kDecodePrefetchKeys; ++s) {
                const int index = base + s;
                if (index < count) {
                    attend_key_update<Values, 1, false>(
                        q_values, k_buf[s], v_buf[s], acc, running_max,
                        running_sum);
                    const int future = index + kDecodePrefetchKeys;
                    if (future < count) {
                        const std::size_t future_offset =
                            offset + static_cast<std::size_t>(future) * span;
                        load_span<Values, false>(k, lane, future_offset,
                                                 k_buf[s]);
                        load_span<Values, false>(v, lane, future_offset,
                                                 v_buf[s]);
                    }
                }
            }
        }
        return;
    }
    float current_k[Values];
    float current_v[Values];
    float next_k[Values];
    float next_v[Values];
    if (begin < end) {
        load_span<Values, Wide>(k, lane, offset, current_k);
        load_span<Values, Wide>(v, lane, offset, current_v);
    }
    for (int j = begin; j < end; ++j) {
        const bool has_next = j + 1 < end;
        if (has_next) {
            load_span<Values, Wide>(k, lane, offset + span, next_k);
            load_span<Values, Wide>(v, lane, offset + span, next_v);
        }
        attend_key_update<Values, HeadsPerWarp, Paired>(
            q_values, current_k, current_v, acc, running_max, running_sum);
        if (has_next) {
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                current_k[i] = next_k[i];
                current_v[i] = next_v[i];
            }
            offset += span;
        }
    }
}

// Copies one key's K and V rows (kHeadDim floats each) into the warp's private
// shared tile with cp.async: 16 bytes per lane, one group per key. The rows are
// staged without touching registers, which is what keeps the register footprint
// (and the occupancy floor) below the in-register prefetch. Callers guarantee
// 16-byte aligned k/v pointers, and every row offset is a multiple of head_dim
// (>= 32 floats), so all source and tile addresses are 16-byte aligned.
template <int Values>
__device__ __forceinline__ void stage_key_async(const float* k, const float* v,
                                                std::size_t offset,
                                                float* staged) {
    constexpr int kHeadDim = Values * 32;
    float* staged_k = staged;
    float* staged_v = staged + kHeadDim;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int base = lane * 4; base < kHeadDim; base += 128) {
        __pipeline_memcpy_async(staged_k + base, k + offset + base, 16);
        __pipeline_memcpy_async(staged_v + base, v + offset + base, 16);
    }
}

// attend_range over a private double-buffered shared tile: each warp stages its
// own K/V key stream with cp.async, so no register holds the next key and no
// block barrier is needed. The buffers are warp-private, so __syncwarp is
// enough: it publishes one lane's completed copies to the others, and it orders
// the refill of a slot after every lane has read it. The per-head arithmetic and
// its order are attend_range's, so the two are bitwise interchangeable.
template <int Values, int HeadsPerWarp>
__device__ __forceinline__ void attend_range_async(
    const float (&q_values)[HeadsPerWarp][Values], const float* k, const float* v,
    int kv_head, int kv_heads, int begin, int end, float* stage,
    float (&acc)[HeadsPerWarp][Values],
    float (&running_max)[HeadsPerWarp], float (&running_sum)[HeadsPerWarp]) {
    constexpr int kHeadDim = Values * 32;
    constexpr int kTile = 2 * kHeadDim;  // k then v of one key
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::size_t span = static_cast<std::size_t>(kv_heads) * kHeadDim;
    std::size_t offset =
        static_cast<std::size_t>(begin) * span + kv_head * kHeadDim;
    if (begin >= end) return;
    stage_key_async<Values>(k, v, offset, stage);
    __pipeline_commit();
    if (begin + 1 < end) {
        stage_key_async<Values>(k, v, offset + span, stage + kTile);
    }
    __pipeline_commit();
    for (int j = begin; j < end; ++j) {
        const int slot = (j - begin) & 1;
        // The newest group is the key after this one, so allowing one group in
        // flight completes exactly this key's copies.
        __pipeline_wait_prior(1);
        __syncwarp();
        const float* tile_k = stage + slot * kTile;
        const float* tile_v = tile_k + kHeadDim;
        float current_k[Values];
        float current_v[Values];
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            current_k[i] = tile_k[lane + 32 * i];
            current_v[i] = tile_v[lane + 32 * i];
        }
        // Every lane has read the slot before any lane refills it: cp.async
        // stores land without regard to the other lanes' program order, so the
        // barrier (not the issue order) is what keeps the read safe.
        __syncwarp();
        // Refill the slot just consumed with the key two ahead; the commit is
        // unconditional so every iteration adds exactly one group.
        if (j + 2 < end) {
            stage_key_async<Values>(k, v, offset + 2 * span, stage + slot * kTile);
        }
        __pipeline_commit();
        attend_key_update<Values, HeadsPerWarp>(q_values, current_k, current_v,
                                                acc, running_max, running_sum);
        offset += span;
    }
}

// One (query row, head) step; the body the single- and multi-sequence decode
// kernels and the row-at-a-time prefill kernel share. Wide selects the prefill
// span layout (see load_span); the decode kernels take the default. Paired
// selects the tile's pair reduction for the prefill row (see attend_key_update).
template <int Values, bool Wide = false, bool Paired = false>
__device__ __forceinline__ void attend_head(const float* q, const float* k,
                                            const float* v, int head, int heads,
                                            int kv_heads, int keys, float* out) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int kv_head = head / (heads / kv_heads);
    const std::size_t offset = static_cast<std::size_t>(head) * kHeadDim;
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));

    float q_values[1][Values];
    float acc[1][Values] = {};
    load_span_scaled<Values, Wide>(q, lane, offset, scale, q_values[0]);
    float running_max[1] = {-INFINITY};
    float running_sum[1] = {0.0f};
    attend_range<Values, 1, Wide, Paired>(q_values, k, v, kv_head, kv_heads, 0, keys,
                                          acc, running_max, running_sum);

    const float inv_sum = 1.0f / running_sum[0];
    store_span<Values, Wide>(out, lane, offset, inv_sum, acc[0]);
}

// One warp per (query row, head); Values = head_dim / 32 per lane.
// Prefill: one warp per (Rows consecutive query rows, head), in the wide span
// layout wherever the head dim is a multiple of 128 floats.
// Every key's K and V are loaded once and feed each row whose causal bound
// still admits it, while
// each row keeps its own online-softmax sequence in key order -- the same
// dot-then-update order the row-at-a-time path uses, so Rows > 1 is bitwise
// with Rows == 1 and the K/V traffic drops by a factor of Rows. A tile doubles
// a warp's register state (72 -> 96 at two rows), so it is only worth its
// halved occupancy while the shrunken grid still fills the device; below that
// the row-at-a-time kernel keeps the shallow rows. The tile shape and its fill
// gate live in the header, where the prefill split rung reads the same policy.
// Prefill block shape. The prefill kernels are register-bound at 96, so a
// 128-thread block puts five CTAs (20 warps/SM) on the SM against the 256-thread
// launch's two (16). Measured, that occupancy gain is worth only ~1%: the row is
// not resident-warp limited. Every prefill row and the serial q_len=1 shape
// that shares the launcher still improve slightly, so the narrower block stays.
constexpr int kPrefillWarpsPerBlock = 4;
constexpr int prefill_block_count(int warps) {
    return (warps + kPrefillWarpsPerBlock - 1) / kPrefillWarpsPerBlock;
}
// The key-split prefill kernel runs eight-warp blocks: at the 128-register
// launch bound two blocks/SM hold the same 16 resident warps and wave count as
// four four-warp blocks, while each block holds eight consecutive tiles of one
// head-pair group/kv_head at one split and halves the block count. The unsplit
// tiled and combine kernels keep the four-warp block.
constexpr int kPrefillSplitWarpsPerBlock = 8;
constexpr int prefill_split_block_count(int warps) {
    return (warps + kPrefillSplitWarpsPerBlock - 1) /
           kPrefillSplitWarpsPerBlock;
}

// One key's update for a query tile: every row whose causal bound still admits
// key j runs its own dot-then-update step. Shared by the unsplit tiled kernel
// and the key-split kernel's chunk walk, so a one-split call keeps the tile's
// exact per-row arithmetic (and a multi-split call only regroups the key
// range). Both rows' dots are reduced in one paired butterfly before any row's
// softmax update, so the two rows' shuffles issue together instead of one row's
// update branch gating the next row's reduction; a row the causal bound has not
// admitted yet still reduces this valid key, and that score is not applied.
template <int Values, int Rows>
__device__ __forceinline__ void attend_tile_key(
    const float (&q_values)[Rows][Values], const float (&current_k)[Values],
    const float (&current_v)[Values], int j, int base_keys, int rows,
    float (&acc)[Rows][Values], float (&running_max)[Rows],
    float (&running_sum)[Rows]) {
    static_assert(Rows == 2, "the tile's dots are reduced by warp_sum_pair");
    float scores[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        scores[r] = 0.0f;
        if (r < rows) {
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                scores[r] += q_values[r][i] * current_k[i];
            }
        }
    }
    warp_sum_pair(scores[0], scores[1]);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (r < rows && j <= base_keys + r) {
            softmax_update<Values>(scores[r], current_v, acc[r], running_max[r],
                                   running_sum[r]);
        }
    }
}

// The prefill key split's key step for HeadsPerWarp adjacent q-heads of one
// kv_head and the tile's rows. Every (head, row) state runs attend_tile_key's
// per-row dot and update in key order; the K and V loaded for this key feed all
// of the head group's states, so the group shares one K/V load. Each head's two
// row dots are reduced in one paired butterfly, and every head's pair is reduced
// before any update, so the heads' shuffle chains issue together.
// Interior keys (j <= base_keys in a full tile) are causal-valid for every row,
// so the Interior instantiation drops the row and causal predicates.
template <int Values, int Rows, int HeadsPerWarp, bool Interior>
__device__ __forceinline__ void attend_split_key(
    const float (&q_values)[HeadsPerWarp][Rows][Values],
    const float (&current_k)[Values], const float (&current_v)[Values], int j,
    int base_keys, int rows, float (&acc)[HeadsPerWarp][Rows][Values],
    float (&running_max)[HeadsPerWarp][Rows], float (&running_sum)[HeadsPerWarp][Rows]) {
    static_assert(Rows == 2, "the tile's dots are reduced by warp_sum_pair");
    float scores[HeadsPerWarp][Rows];
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            scores[hh][r] = 0.0f;
            if (Interior || r < rows) {
#pragma unroll
                for (int i = 0; i < Values; ++i) {
                    scores[hh][r] += q_values[hh][r][i] * current_k[i];
                }
            }
        }
    }
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
        warp_sum_pair(scores[hh][0], scores[hh][1]);
    }
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (Interior || (r < rows && j <= base_keys + r)) {
                softmax_update<Values, true>(scores[hh][r], current_v, acc[hh][r],
                                             running_max[hh][r], running_sum[hh][r]);
            }
        }
    }
}

// Row-at-a-time prefill: one warp per (query row, head), the shape the tiled
// kernel replaces where the grid can afford the tile. Wide selects the same
// prefill span layout the tiled kernel uses, so the two prefill paths stay
// bitwise; the one-row call is the decode shape and keeps the lane-strided
// layout its cells were tuned with.
template <int Values, bool Wide>
__global__ void attention_rowwise_kernel(const float* __restrict__ q,
                                         const float* __restrict__ k,
                                         const float* __restrict__ v, int q_len,
                                         int kv_len, int heads, int kv_heads,
                                         float* __restrict__ out) {
    constexpr int kHeadDim = Values * 32;
    const int warp = threadIdx.x >> 5;
    const long long warp_id =
        static_cast<long long>(blockIdx.x) * kPrefillWarpsPerBlock + warp;
    if (warp_id >= static_cast<long long>(q_len) * heads) return;
    const int t = static_cast<int>(warp_id / heads);
    const int h = static_cast<int>(warp_id % heads);
    const int keys = kv_len - q_len + t + 1;
    const std::size_t row_offset =
        static_cast<std::size_t>(t) * heads * kHeadDim;
    attend_head<Values, Wide, true>(q + row_offset, k, v, h, heads, kv_heads, keys,
                                    out + row_offset);
}

template <int Values, int Rows>
__global__ void attention_kernel(const float* __restrict__ q,
                                 const float* __restrict__ k,
                                 const float* __restrict__ v, int q_len, int kv_len,
                                 int heads, int kv_heads, float* __restrict__ out) {
    constexpr int kHeadDim = Values * 32;
    // The prefill span layout: four consecutive head-dim floats per lane per
    // 128-element half, so a K/V span is Values/4 16-byte loads and the output
    // Values/4 16-byte stores instead of Values 4-byte ones each.
    constexpr bool kWide = Values % 4 == 0;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tiles = (q_len + Rows - 1) / Rows;
    const long long warp_id =
        static_cast<long long>(blockIdx.x) * kPrefillWarpsPerBlock + warp;
    if (warp_id >= static_cast<long long>(tiles) * heads) return;
    const int tile = static_cast<int>(warp_id / heads);
    const int h = static_cast<int>(warp_id % heads);
    const int first = tile * Rows;
    const int rows = min(Rows, q_len - first);
    const int kv_head = h / (heads / kv_heads);
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));

    float q_values[Rows][Values];
    float acc[Rows][Values] = {};
    float running_max[Rows];
    float running_sum[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        running_max[r] = -INFINITY;
        running_sum[r] = 0.0f;
        if (r < rows) {
            load_span_scaled<Values, kWide>(
                q + static_cast<std::size_t>(first + r) * heads * kHeadDim, lane,
                static_cast<std::size_t>(h) * kHeadDim, scale, q_values[r]);
        }
    }
    // Row r sits at absolute position kv_len - q_len + first + r, so it attends
    // keys [0, base_keys + r + 1); the tile walks keys up to the last row's bound
    // and stops updating a row once its own bound is passed.
    const int base_keys = kv_len - q_len + first;
    const int last_keys = base_keys + rows;
    const std::size_t span = static_cast<std::size_t>(kv_heads) * kHeadDim;
    // The key walk holds both streams as lane-folded pointers advanced by span
    // and peels the last key out of the loop, so no key step re-derives the
    // addresses and the double-buffer copy is unconditional. Key order, the
    // per-row update and every load address are unchanged.
    const float* kp =
        k + static_cast<std::size_t>(kv_head) * kHeadDim +
        (kWide ? 4 * lane : lane);
    const float* vp =
        v + static_cast<std::size_t>(kv_head) * kHeadDim +
        (kWide ? 4 * lane : lane);
    float current_k[Values];
    float current_v[Values];
    float next_k[Values];
    float next_v[Values];
    if (last_keys > 0) {
        load_span_ptr<Values, kWide>(kp, current_k);
        load_span_ptr<Values, kWide>(vp, current_v);
        for (int j = 0; j + 1 < last_keys; ++j) {
            kp += span;
            vp += span;
            load_span_ptr<Values, kWide>(kp, next_k);
            load_span_ptr<Values, kWide>(vp, next_v);
            attend_tile_key<Values, Rows>(q_values, current_k, current_v, j,
                                          base_keys, rows, acc, running_max,
                                          running_sum);
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                current_k[i] = next_k[i];
                current_v[i] = next_v[i];
            }
        }
        attend_tile_key<Values, Rows>(q_values, current_k, current_v,
                                      last_keys - 1, base_keys, rows, acc,
                                      running_max, running_sum);
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (r < rows) {
            const float inv_sum = 1.0f / running_sum[r];
            float* row_out =
                out + static_cast<std::size_t>(first + r) * heads * kHeadDim +
                static_cast<std::size_t>(h) * kHeadDim;
            store_span<Values, kWide>(row_out, lane, 0, inv_sum, acc[r]);
        }
    }
}

// Prefill key split: the tiled kernel's (query tile, head) work unit widened to
// (query tile, head group, split). A head group is HeadsPerWarp adjacent q-heads
// of one kv_head, so the group's warp loads each key's K and V once for all of
// them. The tile's key range [0, last_keys) is cut into `splits` contiguous
// chunks and this warp walks its own chunk with the tile's per-row update
// (attend_split_key), so it writes one online-softmax partial per (real row,
// head). A row whose causal bound ends before the chunk, or a split past the
// tile's range, keeps the empty (max=-inf, sum=0) state; the combine drops it
// with a zero weight. The values block then the two-float stats block are both
// laid out by attention_prefill_split_scratch's row index, so the combine reads
// each row's partials contiguously.
//
// The launch bound is what keeps the deep rung on the wave count it was tuned
// for. Unpinned, the two-key walk below compiles to 135 registers, which drops
// the SM from four resident blocks to three and turns the rung's exact 8.000
// waves into 10.667; measured on the deep rows that was +25%, five times the
// gain the walk is worth. Pinning 128 registers puts both walks back at 128
// with no spill and the walk regains its ~6%. The pin is therefore part of the
// change, not a tuning aside; at the split kernel's eight-warp block,
// __launch_bounds__(256, 2) keeps the same 128-register cap and 16 warps/SM.
template <int Values, int Rows, int HeadsPerWarp, bool DeepWalk>
__launch_bounds__(256, 2)
__global__ void attention_prefill_split_kernel(const float* __restrict__ q,
                                               const float* __restrict__ k,
                                               const float* __restrict__ v,
                                               int q_len, int kv_len, int heads,
                                               int kv_heads, int splits,
                                               float* __restrict__ partials) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    constexpr bool kWide = Values % 4 == 0;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tiles = (q_len + Rows - 1) / Rows;
    const int groups = heads / HeadsPerWarp;
    const long long warp_id =
        static_cast<long long>(blockIdx.x) * kPrefillSplitWarpsPerBlock + warp;
    if (warp_id >= static_cast<long long>(tiles) * groups * splits) return;
    // Tile-minor, then group, then split-major: an eight-warp block holds eight
    // consecutive query tiles of one head group at one split, so its warps serve
    // the same kv_head and share the K/V cache lines in L1. Split is the slowest
    // index so one resident wave covers a few whole key chunks, each re-read by
    // every query tile while it stays in L2.
    const int tile = static_cast<int>(warp_id % tiles);
    const long long unit = warp_id / tiles;
    const int group = static_cast<int>(unit % groups);
    const int split = static_cast<int>(unit / groups);
    const int first = tile * Rows;
    const int rows = min(Rows, q_len - first);
    const int h0 = group * HeadsPerWarp;
    const int kv_head = h0 / (heads / kv_heads);
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));

    float q_values[HeadsPerWarp][Rows][Values];
    float acc[HeadsPerWarp][Rows][Values] = {};
    float running_max[HeadsPerWarp][Rows];
    float running_sum[HeadsPerWarp][Rows];
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            running_max[hh][r] = -INFINITY;
            running_sum[hh][r] = 0.0f;
            if (r < rows) {
                load_span_scaled<Values, kWide>(
                    q + static_cast<std::size_t>(first + r) * heads * kHeadDim, lane,
                    static_cast<std::size_t>(h0 + hh) * kHeadDim, scale,
                    q_values[hh][r]);
            }
        }
    }
    // The tile's causal key range [0, last_keys). The split chunk is anchored
    // to the aligned eight-tile block group's maximum last_keys so all eight
    // tile-fastest warps of a block use identical split boundaries; each warp's
    // end still clips at its own last_keys, so [0, last_keys) stays covered in
    // ascending split order and one split stays bitwise with the tiled kernel.
    const int base_keys = kv_len - q_len + first;
    const int last_keys = base_keys + rows;
    const int group_start =
        (tile / kPrefillSplitWarpsPerBlock) * kPrefillSplitWarpsPerBlock;
    const int group_last =
        min(tiles - 1, group_start + kPrefillSplitWarpsPerBlock - 1);
    const int group_first = group_last * Rows;
    const int group_rows = min(Rows, q_len - group_first);
    const int group_last_keys = kv_len - q_len + group_first + group_rows;
    const int chunk = (group_last_keys + splits - 1) / splits;
    const int begin = split * chunk;
    const int end = min(begin + chunk, last_keys);
    const std::size_t span = static_cast<std::size_t>(kv_heads) * kHeadDim;
    if (begin < end) {
        // Same peeled, lane-folded pointer walk as the unsplit tile (see
        // attention_kernel): begin < end here, so the last key is chunk end - 1.
        const float* kp = k + static_cast<std::size_t>(begin) * span +
                          static_cast<std::size_t>(kv_head) * kHeadDim +
                          (kWide ? 4 * lane : lane);
        const float* vp = v + static_cast<std::size_t>(begin) * span +
                          static_cast<std::size_t>(kv_head) * kHeadDim +
                          (kWide ? 4 * lane : lane);
        float current_k[Values];
        float current_v[Values];
        float next_k[Values];
        float next_v[Values];
        load_span_ptr<Values, kWide>(kp, current_k);
        load_span_ptr<Values, kWide>(vp, current_v);
        // attention_prefill_split_dispatched picks the instantiation: the
        // routed split rungs take the phased walk, while the single-dispatch
        // walk remains for callers below the rung's floor.
        if constexpr (DeepWalk) {
            // Three phases over [begin, end): keys j <= base_keys of a full tile
            // are causal-valid for every row, so that range runs the Interior body
            // with no predicate, no reconvergence push/pop and no divergent branch.
            // The interior phase stops at end - 1 so the peeled last key keeps its
            // guarded body, exactly as the single-dispatch walk runs it; the phases
            // cover disjoint ascending ranges, so key order, every dot and every
            // softmax update stay the walk's and one-split stays bitwise.
            //
            // Each phase advances two keys per iteration and ping-pongs the two
            // register buffers, so a key step loads the next key straight into the
            // slot the previous step emptied instead of copying it there: the
            // per-key rotation (16 register moves per key body) disappears from the
            // hot loop while the consumed key sequence, every load address and the
            // per-key bodies stay the walk's. The interior phase covers
            // [begin, interior_end) and the guarded phase [interior_end, end - 1);
            // each takes the keys in pairs and hands a lone trailing key to the
            // existing single-key step at the same buffer the pair loop left current,
            // so neither phase needs a second copy path.
            const int interior_end =
                rows == Rows ? max(begin, min(end - 1, base_keys + 1)) : begin;
            int j = begin;
            // kp/vp currently point at key begin, held in the current slot.
            for (; j + 1 < interior_end; j += 2) {
                kp += span;
                vp += span;
                load_span_ptr<Values, kWide>(kp, next_k);
                load_span_ptr<Values, kWide>(vp, next_v);
                attend_split_key<Values, Rows, HeadsPerWarp, true>(
                    q_values, current_k, current_v, j, base_keys, rows, acc,
                    running_max, running_sum);
                kp += span;
                vp += span;
                load_span_ptr<Values, kWide>(kp, current_k);
                load_span_ptr<Values, kWide>(vp, current_v);
                attend_split_key<Values, Rows, HeadsPerWarp, true>(
                    q_values, next_k, next_v, j + 1, base_keys, rows, acc,
                    running_max, running_sum);
            }
            if (j < interior_end) {
                kp += span;
                vp += span;
                load_span_ptr<Values, kWide>(kp, next_k);
                load_span_ptr<Values, kWide>(vp, next_v);
                attend_split_key<Values, Rows, HeadsPerWarp, true>(
                    q_values, current_k, current_v, j, base_keys, rows, acc,
                    running_max, running_sum);
#pragma unroll
                for (int i = 0; i < Values; ++i) {
                    current_k[i] = next_k[i];
                    current_v[i] = next_v[i];
                }
                ++j;
            }
            // The guarded phase continues from key j, which is current again.
            for (; j + 1 < end - 1; j += 2) {
                kp += span;
                vp += span;
                load_span_ptr<Values, kWide>(kp, next_k);
                load_span_ptr<Values, kWide>(vp, next_v);
                attend_split_key<Values, Rows, HeadsPerWarp, false>(
                    q_values, current_k, current_v, j, base_keys, rows, acc,
                    running_max, running_sum);
                kp += span;
                vp += span;
                load_span_ptr<Values, kWide>(kp, current_k);
                load_span_ptr<Values, kWide>(vp, current_v);
                attend_split_key<Values, Rows, HeadsPerWarp, false>(
                    q_values, next_k, next_v, j + 1, base_keys, rows, acc,
                    running_max, running_sum);
            }
            if (j < end - 1) {
                kp += span;
                vp += span;
                load_span_ptr<Values, kWide>(kp, next_k);
                load_span_ptr<Values, kWide>(vp, next_v);
                attend_split_key<Values, Rows, HeadsPerWarp, false>(
                    q_values, current_k, current_v, j, base_keys, rows, acc,
                    running_max, running_sum);
#pragma unroll
                for (int i = 0; i < Values; ++i) {
                    current_k[i] = next_k[i];
                    current_v[i] = next_v[i];
                }
            }
        } else {
            for (int j = begin; j + 1 < end; ++j) {
                kp += span;
                vp += span;
                load_span_ptr<Values, kWide>(kp, next_k);
                load_span_ptr<Values, kWide>(vp, next_v);
                // Full tiles run the unguarded body for keys every row can see.
                if (rows == Rows && j <= base_keys) {
                    attend_split_key<Values, Rows, HeadsPerWarp, true>(
                        q_values, current_k, current_v, j, base_keys, rows, acc,
                        running_max, running_sum);
                } else {
                    attend_split_key<Values, Rows, HeadsPerWarp, false>(
                        q_values, current_k, current_v, j, base_keys, rows, acc,
                        running_max, running_sum);
                }
#pragma unroll
                for (int i = 0; i < Values; ++i) {
                    current_k[i] = next_k[i];
                    current_v[i] = next_v[i];
                }
            }
        }
        attend_split_key<Values, Rows, HeadsPerWarp, false>(
            q_values, current_k, current_v, end - 1, base_keys, rows, acc, running_max,
            running_sum);
    }
    const std::size_t stats_base =
        static_cast<std::size_t>(q_len) * heads * splits * kHeadDim;
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r < rows) {
                const std::size_t index =
                    (static_cast<std::size_t>(first + r) * heads + h0 + hh) * splits +
                    split;
                // Values go out unscaled; the combine applies the split's weight.
                store_span<Values, kWide>(partials + index * kHeadDim, lane, 0, 1.0f,
                                          acc[hh][r]);
                if (lane == 0) {
                    float* stats = partials + stats_base + index * 2;
                    stats[0] = running_max[hh][r];
                    stats[1] = running_sum[hh][r];
                }
            }
        }
    }
    chain_trigger();
}

// Folds one row's split partials in fixed 0..splits-1 order; one warp per
// (row, head). The global max is exact (max is order-insensitive), each split
// is rescaled into it, and the fold adds the four weights and values in split
// order, so the result is a fixed function of the partials. With one split the
// single weight is exp2f(0) == 1 and the output is the tiled kernel's bitwise.
// The gated variant multiplies the folded row by sigmoid(gate) and fills the
// row-major f16 wo tile from the same registers, bitwise with the separate
// sigmoid_mul_strided_f16 pass: in the wide layout each 8-lane group owns one
// contiguous 32-value q8 block per 128-value half, while the lane-strided
// layout keeps one warp-wide q8 block per Values index.
template <int Values, bool Gated>
__global__ void attention_prefill_combine_kernel(
    const float* __restrict__ partials, int q_len, int heads, int splits,
    float* __restrict__ out, const float* __restrict__ gate, int gate_stride,
    __half* __restrict__ tile) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    constexpr bool kWide = Values % 4 == 0;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long warp_id =
        static_cast<long long>(blockIdx.x) * kPrefillWarpsPerBlock + warp;
    if (warp_id >= static_cast<long long>(q_len) * heads) return;
    const int head = static_cast<int>(warp_id % heads);
    const int row = static_cast<int>(warp_id / heads);
    const std::size_t index =
        (static_cast<std::size_t>(row) * heads + head) * splits;
    const float* stats = partials +
                         static_cast<std::size_t>(q_len) * heads * splits *
                             kHeadDim +
                         index * 2;
    float overall_max = -INFINITY;
    for (int split = 0; split < splits; ++split) {
        overall_max = max(overall_max, __ldg(stats + split * 2));
    }
    float sum = 0.0f;
    float acc[Values] = {0.0f};
    for (int split = 0; split < splits; ++split) {
        const float weight = exp2f(__ldg(stats + split * 2) - overall_max);
        sum += __ldg(stats + split * 2 + 1) * weight;
        float values[Values];
        load_span<Values, kWide>(partials, lane, (index + split) * kHeadDim,
                                 values);
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            acc[i] += values[i] * weight;
        }
    }
    const float inv_sum = 1.0f / sum;
    const std::size_t flat_row = static_cast<std::size_t>(row) * heads + head;
    const std::size_t row_offset = flat_row * kHeadDim;
    if constexpr (!Gated) {
        store_span<Values, kWide>(out, lane, row_offset, inv_sum, acc);
    } else {
        const float* gate_row =
            gate + flat_row * static_cast<std::size_t>(gate_stride);
        if constexpr (kWide) {
#pragma unroll
            for (int half = 0; half < Values / 4; ++half) {
                const int position = 128 * half + 4 * lane;
                const float4 g =
                    *reinterpret_cast<const float4*>(gate_row + position);
                const float raw0 = acc[4 * half + 0] * inv_sum;
                const float raw1 = acc[4 * half + 1] * inv_sum;
                const float raw2 = acc[4 * half + 2] * inv_sum;
                const float raw3 = acc[4 * half + 3] * inv_sum;
                const float4 result = {
                    raw0 * sigmoid_value(g.x), raw1 * sigmoid_value(g.y),
                    raw2 * sigmoid_value(g.z), raw3 * sigmoid_value(g.w)};
                *reinterpret_cast<float4*>(out + row_offset + position) = result;
                float max_abs = fmaxf(0.0f, fabsf(result.x));
                max_abs = fmaxf(max_abs, fabsf(result.y));
                max_abs = fmaxf(max_abs, fabsf(result.z));
                max_abs = fmaxf(max_abs, fabsf(result.w));
                max_abs = fmaxf(
                    max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 4, 8));
                max_abs = fmaxf(
                    max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 2, 8));
                max_abs = fmaxf(
                    max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 1, 8));
                const float qscale = q8_scale(max_abs);
                const float qinv = q8_inv_scale(qscale);
                const __half h0 =
                    q8_dequant_half(q8_value(result.x, qinv), qscale);
                const __half h1 =
                    q8_dequant_half(q8_value(result.y, qinv), qscale);
                const __half h2 =
                    q8_dequant_half(q8_value(result.z, qinv), qscale);
                const __half h3 =
                    q8_dequant_half(q8_value(result.w, qinv), qscale);
                __half* tile_ptr = tile + row_offset + position;
                *reinterpret_cast<__half2*>(tile_ptr) =
                    __halves2half2(h0, h1);
                *reinterpret_cast<__half2*>(tile_ptr + 2) =
                    __halves2half2(h2, h3);
            }
        } else {
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                const int position = lane + 32 * i;
                const float raw = acc[i] * inv_sum;
                const float result =
                    raw * sigmoid_value(gate_row[position]);
                out[row_offset + position] = result;
                const float qscale = q8_scale(q8_block_max(result));
                tile[row_offset + position] = q8_dequant_half(
                    q8_value(result, q8_inv_scale(qscale)), qscale);
            }
        }
    }
    (void)gate;
    (void)gate_stride;
    (void)tile;
    chain_trigger();
}

// Group decode: one warp per (sequence, head); Values = head_dim / 32 per lane.
struct AttentionPointers {
    const float* q[kBatchKernelMax];
    const float* k[kBatchKernelMax];
    const float* v[kBatchKernelMax];
    float* out[kBatchKernelMax];
    float* partials[kBatchKernelMax];
    const float* gate[kBatchKernelMax];
    int8_t* q8[kBatchKernelMax];
    float* scales[kBatchKernelMax];
    int kv_len[kBatchKernelMax];
    int splits[kBatchKernelMax];
};

template <int Values>
__global__ void attention_batch_kernel(AttentionPointers pointers, int heads,
                                       int kv_heads) {
    chain_wait();
    const int sequence = static_cast<int>(blockIdx.z);
    const int warp = threadIdx.x >> 5;
    const int h = static_cast<int>(blockIdx.x) *
                      (static_cast<int>(blockDim.x) >> 5) +
                  warp;
    if (h >= heads) return;
    attend_head<Values>(pointers.q[sequence], pointers.k[sequence],
                        pointers.v[sequence], h, heads, kv_heads,
                        pointers.kv_len[sequence], pointers.out[sequence]);
    chain_trigger();
}

// Writes one head's (values, max, sum) partial into the split scratch layout:
// values for every (head, split), then two stats floats per (head, split).
template <int Values>
__device__ __forceinline__ void store_split_partial(float* partials, int head,
                                                    int heads, int splits,
                                                    int split,
                                                    const float (&acc)[Values],
                                                    float running_max,
                                                    float running_sum) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const std::size_t index = static_cast<std::size_t>(head) * splits + split;
    float* partial_values = partials + index * kHeadDim;
    float* partial_stats = partials +
                           static_cast<std::size_t>(heads) * splits * kHeadDim +
                           index * 2;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        partial_values[lane + 32 * i] = acc[i];
    }
    if (lane == 0) {
        partial_stats[0] = running_max;
        partial_stats[1] = running_sum;
    }
}

// One (warp unit, split) warp: an online-softmax partial over [begin, end),
// with (max, sum) in the trailing stats block of `partials`. The unit is
// HeadsPerWarp adjacent q-heads of one kv_head; all of them share the K/V
// range, and each writes its own (head, split) slot in the single-head layout.
// `stage` is this warp's private K/V tile (see attend_range_async).
template <int Values, int HeadsPerWarp>
__device__ __forceinline__ void attend_split_heads(
    const float* q, const float* k, const float* v, int head_base, int heads,
    int kv_heads, int splits, int split, int kv_len, float* partials,
    float* stage) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int kv_head = head_base / (heads / kv_heads);
    const int chunk = (kv_len + splits - 1) / splits;
    const int begin = split * chunk;
    const int end = min(begin + chunk, kv_len);
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));

    float q_values[HeadsPerWarp][Values];
#pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        load_span_scaled<Values>(
            q, lane, static_cast<std::size_t>(head_base + h) * kHeadDim, scale,
            q_values[h]);
    }
    float acc[HeadsPerWarp][Values] = {};
    float running_max[HeadsPerWarp];
    float running_sum[HeadsPerWarp];
#pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        running_max[h] = -INFINITY;
        running_sum[h] = 0.0f;
    }
    attend_range_async<Values, HeadsPerWarp>(q_values, k, v, kv_head, kv_heads,
                                             begin, end, stage, acc, running_max,
                                             running_sum);
#pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        store_split_partial<Values>(partials, head_base + h, heads, splits,
                                    split, acc[h], running_max[h],
                                    running_sum[h]);
    }
}

// One block per (sequence, head): kCombineWarps warps each own a contiguous
// slice of the split range, so the serial chain per warp is a slice of what one
// warp had. The max is merged through shared memory (max is exact and
// order-insensitive), each warp accumulates its slice in the existing per-split
// order with one split of load lookahead, and the slices are folded in warp
// order. The fold maps one output dimension to each of the first kHeadDim
// threads, so all dimensions fold in parallel across warps instead of one warp
// serializing Values dimensions per lane, while every dimension still adds the
// quarters in the same 0..kCombineWarps-1 order. Every caller runs this same
// kernel on both sides of a bitwise comparison, so the fold is a fixed function
// of the partials; the CPU reference split checks are tolerance-based and cover
// the regrouping.
template <bool SharedPartials>
__device__ __forceinline__ float load_split_stat(const float* pointer) {
    if constexpr (SharedPartials) {
        return *pointer;
    } else {
        return __ldg(pointer);
    }
}

template <int Values, bool Gated = false, int CombineWarps = kCombineWarps,
          bool SharedPartials = false>
__device__ __forceinline__ void combine_split_head_shared(
    const float* __restrict__ partials, int head, int heads, int splits,
    float* __restrict__ out, const float* __restrict__ gate, int gate_stride,
    int8_t* __restrict__ q8, float* __restrict__ scales, float* quarter_max,
    float* quarter_sum, float* quarter_values) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float* __restrict__ stats =
        partials + static_cast<std::size_t>(heads) * splits * kHeadDim;
    if (splits <= 0) return;
    const std::size_t base = static_cast<std::size_t>(head) * splits;
    const int chunk = (splits + CombineWarps - 1) / CombineWarps;
    const int begin = warp * chunk;
    const int end = min(begin + chunk, splits);

    float local_max = -INFINITY;
    if (begin < end) {
        float pending_max =
            load_split_stat<SharedPartials>(stats + (base + begin) * 2);
        for (int split = begin; split < end; ++split) {
            const float stat_max = pending_max;
            if (split + 1 < end) {
                pending_max = load_split_stat<SharedPartials>(
                    stats + (base + split + 1) * 2);
            }
            local_max = max(local_max, stat_max);
        }
    }
    if (lane == 0) quarter_max[warp] = local_max;
    __syncthreads();
    float overall_max = -INFINITY;
#pragma unroll
    for (int quarter = 0; quarter < CombineWarps; ++quarter) {
        overall_max = max(overall_max, quarter_max[quarter]);
    }

    float sum = 0.0f;
    float acc[Values] = {0.0f};
    if (begin < end) {
        float next_max =
            load_split_stat<SharedPartials>(stats + (base + begin) * 2);
        float next_sum =
            load_split_stat<SharedPartials>(stats + (base + begin) * 2 + 1);
        float next_values[Values];
        load_span<Values>(partials + (base + begin) * kHeadDim, lane, 0,
                          next_values);
        for (int split = begin; split < end; ++split) {
            float weight_values[Values];
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                weight_values[i] = next_values[i];
            }
            const float stat_max = next_max;
            const float stat_sum = next_sum;
            if (split + 1 < end) {
                const std::size_t next = base + split + 1;
                next_max = load_split_stat<SharedPartials>(stats + next * 2);
                next_sum = load_split_stat<SharedPartials>(stats + next * 2 + 1);
                load_span<Values>(partials + next * kHeadDim, lane, 0,
                                  next_values);
            }
            const float weight = exp2f(stat_max - overall_max);
            sum += stat_sum * weight;
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                acc[i] += weight_values[i] * weight;
            }
        }
    }
    if (lane == 0) quarter_sum[warp] = sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        quarter_values[warp * kHeadDim + lane + 32 * i] = acc[i];
    }
    __syncthreads();
    // Fold the quarters in warp order, so the result is a fixed function of the
    // partials rather than of the block's scheduling. One thread owns one
    // output dimension, so the quarter adds of all dimensions run in parallel.
    const int dimension = static_cast<int>(threadIdx.x);
    if (dimension < kHeadDim) {
        float total = quarter_sum[0];
#pragma unroll
        for (int quarter = 1; quarter < CombineWarps; ++quarter) {
            total += quarter_sum[quarter];
        }
        const float inv_sum = 1.0f / total;
        float value = quarter_values[dimension];
#pragma unroll
        for (int quarter = 1; quarter < CombineWarps; ++quarter) {
            value += quarter_values[quarter * kHeadDim + dimension];
        }
        const float raw = value * inv_sum;
        if constexpr (Gated) {
            const float result =
                raw * sigmoid_value(
                          gate[static_cast<std::size_t>(head) * gate_stride +
                               dimension]);
            const std::size_t index =
                static_cast<std::size_t>(head) * kHeadDim + dimension;
            out[index] = result;
            // Threads 0..kHeadDim-1 are full 32-lane warps, so each warp is
            // exactly one contiguous 32-value q8 block in canonical order.
            const float qscale = q8_scale(q8_block_max(result));
            const int8_t quantized =
                q8_value(result, q8_inv_scale(qscale));
            q8[index - lane + q8_group_offset(lane >> 2) + (lane & 3)] =
                quantized;
            if (lane == 0) scales[index / kQ8BlockValues] = qscale;
        } else {
            out[head * kHeadDim + dimension] = raw;
        }
    }
    (void)gate;
    (void)gate_stride;
    (void)q8;
    (void)scales;
}

template <int Values, bool Gated = false, int CombineWarps = kCombineWarps>
__device__ __forceinline__ void combine_split_head(
    const float* __restrict__ partials, int head, int heads, int splits,
    float* __restrict__ out, const float* __restrict__ gate, int gate_stride,
    int8_t* __restrict__ q8, float* __restrict__ scales) {
    constexpr int kHeadDim = Values * 32;
    __shared__ float quarter_max[CombineWarps];
    __shared__ float quarter_sum[CombineWarps];
    __shared__ float quarter_values[CombineWarps * kHeadDim];
    combine_split_head_shared<Values, Gated, CombineWarps>(
        partials, head, heads, splits, out, gate, gate_stride, q8, scales,
        quarter_max, quarter_sum, quarter_values);
}

// Group split-KV decode: one flat grid over all (sequence, warp unit, split)
// warps; a unit is HeadsPerWarp adjacent heads of one kv_head, so sequence i
// owns (heads/HeadsPerWarp)*splits[i] consecutive warps. Each warp owns one
// private K/V tile, and the launch is kSplitWarpsPerBlock wide so the smaller
// register footprint can turn into resident warps (see the launcher).
template <int Values, int HeadsPerWarp>
__global__ void attention_split_batch_kernel(AttentionPointers pointers, int heads,
                                             int kv_heads, int total_warps) {
    chain_wait();
    // Two keys in flight per warp, K and V rows for each; see
    // attend_range_async.
    constexpr int kStageFloats = 2 * 2 * Values * 32;
    __shared__ __align__(16) float stage[kSplitWarpsPerBlock][kStageFloats];
    const int warp = threadIdx.x >> 5;
    const int warp_id =
        static_cast<int>(blockIdx.x) * kSplitWarpsPerBlock + warp;
    if (warp_id >= total_warps) return;
    // Strip whole sequences off the front; warp_id < sum(units*splits)
    // guarantees the loop terminates.
    const int units = heads / HeadsPerWarp;
    int sequence = 0;
    int local = warp_id;
    int warps = units * pointers.splits[0];
    while (local >= warps) {
        local -= warps;
        ++sequence;
        warps = units * pointers.splits[sequence];
    }
    const int splits = pointers.splits[sequence];
    // Unit-minor: one split's units are adjacent warps, so a kv_head's units
    // share a block (and one L1) instead of sitting `splits` warps apart on
    // different SMs, where each unit issues its own copy of the K/V reads.
    const int head_base = (local % units) * HeadsPerWarp;
    const int split = local / units;
    attend_split_heads<Values, HeadsPerWarp>(
        pointers.q[sequence], pointers.k[sequence], pointers.v[sequence],
        head_base, heads, kv_heads, splits, split, pointers.kv_len[sequence],
        pointers.partials[sequence], &stage[warp][0]);
    chain_trigger();
}

template <int Values, bool Gated = false, int CombineWarps = kCombineWarps>
__global__ void attention_combine_batch_kernel(
    AttentionPointers pointers, int heads, const float* __restrict__ gate,
    int gate_stride, int8_t* __restrict__ q8, float* __restrict__ scales) {
    chain_wait();
    // One block per (sequence, head), CombineWarps warps splitting the range.
    const int sequence = static_cast<int>(blockIdx.z);
    const int h = static_cast<int>(blockIdx.x);
    if (h >= heads) return;
    combine_split_head<Values, Gated, CombineWarps>(
        pointers.partials[sequence], h, heads, pointers.splits[sequence],
        pointers.out[sequence], gate, gate_stride, q8, scales);
    chain_trigger();
}

// Fused shallow split-KV decode: one 256-thread block per (sequence, head),
// eight warps where warp s computes split s over the same key chunk and
// online-softmax order as attend_split_heads. Each warp writes its partial
// into a compact per-head shared buffer (heads=1, head=0), the block
// synchronizes, and the same combine_split_head fold runs in place over the
// shared partials; the stage buffer is reused as the combine working area
// after the split barrier so total static shared stays under 48 KB. The
// partial values and fold order are the split8/combine8 pair's, so the result
// is bitwise with it; deeper split counts keep the separate kernels.
template <int Values, bool Gated = false>
__global__ void __launch_bounds__(256) attention_split_combine_batch_kernel(
    AttentionPointers pointers, int heads, int kv_heads, int gate_stride) {
    chain_wait();
    constexpr int kWarps = 8;
    constexpr int kHeadDim = Values * 32;
    constexpr int kStageFloats = 4 * kHeadDim;
    constexpr int kPartialsFloats = kWarps * kHeadDim + 2 * kWarps;
    __shared__ __align__(16) float shared_storage[kWarps * kStageFloats];
    __shared__ __align__(16) float compact_partials[kPartialsFloats];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int sequence = static_cast<int>(blockIdx.z);
    const int head = static_cast<int>(blockIdx.x);
    if (head >= heads) return;
    const float* gate = pointers.gate[sequence];
    int8_t* q8 = pointers.q8[sequence];
    float* scales = pointers.scales[sequence];
    const int splits = pointers.splits[sequence];
    const int kv_len = pointers.kv_len[sequence];
    if (warp < splits) {
        const int chunk = (kv_len + splits - 1) / splits;
        const int begin = warp * chunk;
        const int end = min(begin + chunk, kv_len);
        const int kv_head = head / (heads / kv_heads);
        const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));
        float q_values[1][Values];
        load_span_scaled<Values>(
            pointers.q[sequence], lane,
            static_cast<std::size_t>(head) * kHeadDim, scale, q_values[0]);
        float acc[1][Values] = {};
        float running_max[1] = {-INFINITY};
        float running_sum[1] = {0.0f};
        attend_range_async<Values, 1>(
            q_values, pointers.k[sequence], pointers.v[sequence], kv_head,
            kv_heads, begin, end, &shared_storage[warp * kStageFloats], acc,
            running_max, running_sum);
        store_split_partial<Values>(compact_partials, 0, 1, splits, warp,
                                    acc[0], running_max[0], running_sum[0]);
    }
    __syncthreads();
    float* quarter_max = shared_storage;
    float* quarter_sum = shared_storage + kWarps;
    float* quarter_values = shared_storage + 2 * kWarps;
    const float* gate_head =
        gate != nullptr
            ? gate + static_cast<std::size_t>(head) * gate_stride
            : nullptr;
    int8_t* q8_head =
        q8 != nullptr ? q8 + static_cast<std::size_t>(head) * kHeadDim
                      : nullptr;
    float* scales_head =
        scales != nullptr
            ? scales +
                  static_cast<std::size_t>(head) *
                      (kHeadDim / kQ8BlockValues)
            : nullptr;
    float* out_head =
        pointers.out[sequence] + static_cast<std::size_t>(head) * kHeadDim;
    combine_split_head_shared<Values, Gated, kWarps, true>(
        compact_partials, 0, 1, splits, out_head, gate_head, gate_stride,
        q8_head, scales_head, quarter_max, quarter_sum, quarter_values);
    chain_trigger();
}

// Group KV append: one block row per sequence, one thread per column (or
// float4 for aligned rows). Caches and cursors ride in a by-value record so
// the kernel never dereferences host arrays.
struct KvAppendPointers {
    float* k[kBatchKernelMax];
    float* v[kBatchKernelMax];
    int position[kBatchKernelMax];
};

template <bool Vector>
__device__ __forceinline__ void copy_column(float* destination,
                                            const float* source, int column) {
    if constexpr (Vector) {
        reinterpret_cast<float4*>(destination)[column] =
            reinterpret_cast<const float4*>(source)[column];
    } else {
        destination[column] = source[column];
    }
}

template <bool Vector>
__global__ void kv_append_kernel(const float* __restrict__ k,
                                 const float* __restrict__ v,
                                 KvAppendPointers caches, int kv_dim) {
    chain_wait();
    const int sequence = static_cast<int>(blockIdx.y);
    const int column = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                       static_cast<int>(threadIdx.x);
    const int width = Vector ? kv_dim / 4 : kv_dim;
    if (column >= width) return;
    const std::size_t source = static_cast<std::size_t>(sequence) * kv_dim;
    const std::size_t destination =
        static_cast<std::size_t>(caches.position[sequence]) * kv_dim;
    copy_column<Vector>(caches.k[sequence] + destination, k + source, column);
    copy_column<Vector>(caches.v[sequence] + destination, v + source, column);
    chain_trigger();
}

bool valid_shape(int heads, int kv_heads, int head_dim) {
    return heads > 0 && kv_heads > 0 && heads % kv_heads == 0 && head_dim > 0;
}

template <typename Launcher, std::size_t Count>
constexpr bool supports_values(int values, const Launcher (&)[Count]) {
    return values >= 1 && values <= static_cast<int>(Count);
}

using AttentionLauncher = void (*)(const float*, const float*, const float*, int, int,
                                   int, int, float*, int);

template <int Values, int Rows = kPrefillRows>
void launch_attention(const float* q, const float* k, const float* v, int q_len,
                      int kv_len, int heads, int kv_heads, float* out, int blocks) {
    attention_kernel<Values, Rows><<<blocks, 32 * kPrefillWarpsPerBlock>>>(
        q, k, v, q_len, kv_len, heads, kv_heads, out);
}

template <int Values>
void launch_attention_rowwise(const float* q, const float* k, const float* v,
                              int q_len, int kv_len, int heads, int kv_heads,
                              float* out, int blocks) {
    if constexpr (Values % 4 == 0) {
        if (q_len > 1) {
            attention_rowwise_kernel<Values, true>
                <<<blocks, 32 * kPrefillWarpsPerBlock>>>(q, k, v, q_len, kv_len,
                                                         heads, kv_heads, out);
            return;
        }
    }
    attention_rowwise_kernel<Values, false><<<blocks, 32 * kPrefillWarpsPerBlock>>>(
        q, k, v, q_len, kv_len, heads, kv_heads, out);
}

using AttentionBatchLauncher = void (*)(AttentionPointers, int, int, int);
template <int Values>
void launch_attention_batch(AttentionPointers pointers, int heads, int kv_heads,
                            int batch) {
    // One warp per block spreads the grouped decode heads over one block per
    // SM instead of packing eight warps onto each block's SM.
    launch_chain(true, dim3(32), attention_batch_kernel<Values>,
                 dim3(heads, 1, batch), pointers, heads, kv_heads);
}

constexpr AttentionLauncher kLaunchers[] = {
    launch_attention<1>, launch_attention<2>, launch_attention<3>,
    launch_attention<4>, launch_attention<5>, launch_attention<6>,
    launch_attention<7>, launch_attention<8>,
};
// Row-at-a-time prefill for the shallow rows the tile cannot fill; see
// attention_rows in the header.
constexpr AttentionLauncher kRowwiseLaunchers[] = {
    launch_attention_rowwise<1>, launch_attention_rowwise<2>,
    launch_attention_rowwise<3>, launch_attention_rowwise<4>,
    launch_attention_rowwise<5>, launch_attention_rowwise<6>,
    launch_attention_rowwise<7>, launch_attention_rowwise<8>,
};

using PrefillSplitLauncher = void (*)(const float*, const float*, const float*,
                                      int, int, int, int, int, float*, float*,
                                      int, int, const float*, int, void*);
// Two launches: the (tile, head group, split) partial pass and the (row, head)
// combine. Both grids are flat and sized by their warp counts.
template <int Values, int HeadsPerWarp>
void launch_attention_prefill_split(const float* q, const float* k, const float* v,
                                    int q_len, int kv_len, int heads, int kv_heads,
                                    int splits, float* partials, float* out,
                                    int split_blocks, int combine_blocks,
                                    const float* gate, int gate_stride, void* tile) {
    // Two instantiations of the same kernel, selected by shape: the routed
    // split rungs take the phased walk, while the single-dispatch walk remains
    // for callers below the rung's floor.
    if (attention_prefill_split_dispatched(kv_len)) {
        launch_chain(true, dim3(32 * kPrefillSplitWarpsPerBlock),
                     attention_prefill_split_kernel<Values, kPrefillRows,
                                                    HeadsPerWarp, true>,
                     dim3(split_blocks), q, k, v, q_len, kv_len, heads,
                     kv_heads, splits, partials);
    } else {
        launch_chain(true, dim3(32 * kPrefillSplitWarpsPerBlock),
                     attention_prefill_split_kernel<Values, kPrefillRows,
                                                    HeadsPerWarp, false>,
                     dim3(split_blocks), q, k, v, q_len, kv_len, heads,
                     kv_heads, splits, partials);
    }
    if (gate != nullptr && tile != nullptr) {
        launch_chain(true, dim3(32 * kPrefillWarpsPerBlock),
                     attention_prefill_combine_kernel<Values, true>,
                     dim3(combine_blocks), partials, q_len, heads, splits, out,
                     gate, gate_stride, static_cast<__half*>(tile));
    } else {
        launch_chain(true, dim3(32 * kPrefillWarpsPerBlock),
                     attention_prefill_combine_kernel<Values, false>,
                     dim3(combine_blocks), partials, q_len, heads, splits, out,
                     nullptr, 0, nullptr);
    }
}

// Prefill key-split rung; see attention_prefill_split in the header. One table
// per heads-per-warp tier, indexed by (heads per warp - 1, Values - 1).
template <int HeadsPerWarp>
constexpr PrefillSplitLauncher kPrefillSplitLaunchers[] = {
    launch_attention_prefill_split<1, HeadsPerWarp>,
    launch_attention_prefill_split<2, HeadsPerWarp>,
    launch_attention_prefill_split<3, HeadsPerWarp>,
    launch_attention_prefill_split<4, HeadsPerWarp>,
    launch_attention_prefill_split<5, HeadsPerWarp>,
    launch_attention_prefill_split<6, HeadsPerWarp>,
    launch_attention_prefill_split<7, HeadsPerWarp>,
    launch_attention_prefill_split<8, HeadsPerWarp>,
};
constexpr const PrefillSplitLauncher* kPrefillSplitTierLaunchers[] = {
    kPrefillSplitLaunchers<1>, kPrefillSplitLaunchers<2>};
constexpr AttentionBatchLauncher kBatchLaunchers[] = {
    launch_attention_batch<1>, launch_attention_batch<2>,
    launch_attention_batch<3>, launch_attention_batch<4>,
    launch_attention_batch<5>, launch_attention_batch<6>,
    launch_attention_batch<7>, launch_attention_batch<8>,
};

using SplitBatchLauncher = void (*)(AttentionPointers, int, int, int, int, int,
                                    int, const float*, int, int8_t*, float*);
// The split kernel packs exactly sum(units*splits) warps into one flat grid;
// the combine kernel keeps grid.z = batch because its work unit is
// (sequence, head) with no ragged padding to remove.
template <int Values, int HeadsPerWarp>
void launch_attention_split_batch(AttentionPointers pointers, int heads,
                                  int kv_heads, int batch, int total_warps,
                                  int split_blocks, int combine_blocks,
                                  const float* gate, int gate_stride,
                                  int8_t* q8, float* scales) {
    int max_splits = 0;
    for (int index = 0; index < batch; ++index) {
        if (pointers.splits[index] > max_splits) {
            max_splits = pointers.splits[index];
        }
    }
    if (max_splits <= 8) {
        // Shallow splits run the fused block-per-(sequence, head) kernel: the
        // eight split warps write compact shared partials and fold them in the
        // same block, skipping the partials scratch round trip and the second
        // launch.
        if (gate != nullptr && q8 != nullptr && scales != nullptr) {
            launch_chain(true, dim3(256),
                         attention_split_combine_batch_kernel<Values, true>,
                         dim3(static_cast<unsigned>(heads), 1,
                              static_cast<unsigned>(batch)),
                         pointers, heads, kv_heads, gate_stride);
        } else {
            launch_chain(true, dim3(256),
                         attention_split_combine_batch_kernel<Values, false>,
                         dim3(static_cast<unsigned>(heads), 1,
                              static_cast<unsigned>(batch)),
                         pointers, heads, kv_heads, 0);
        }
        return;
    }
    launch_chain(true, dim3(32 * kSplitWarpsPerBlock),
                 attention_split_batch_kernel<Values, HeadsPerWarp>,
                 dim3(split_blocks, 1, 1), pointers, heads, kv_heads,
                 total_warps);
    if (gate != nullptr && q8 != nullptr && scales != nullptr) {
        launch_chain(true, dim3(32 * kCombineWarps),
                     attention_combine_batch_kernel<Values, true>,
                     dim3(combine_blocks, 1, batch), pointers, heads, gate,
                     gate_stride, q8, scales);
    } else {
        launch_chain(true, dim3(32 * kCombineWarps),
                     attention_combine_batch_kernel<Values, false>,
                     dim3(combine_blocks, 1, batch), pointers, heads, nullptr, 0,
                     nullptr, nullptr);
    }
}

// The Values ladder is written once per heads-per-warp tier; the tier tables
// therefore cannot drift in length, and supports_values validates any of them.
template <int HeadsPerWarp>
constexpr SplitBatchLauncher kSplitLaunchers[] = {
    launch_attention_split_batch<1, HeadsPerWarp>,
    launch_attention_split_batch<2, HeadsPerWarp>,
    launch_attention_split_batch<3, HeadsPerWarp>,
    launch_attention_split_batch<4, HeadsPerWarp>,
    launch_attention_split_batch<5, HeadsPerWarp>,
    launch_attention_split_batch<6, HeadsPerWarp>,
    launch_attention_split_batch<7, HeadsPerWarp>,
    launch_attention_split_batch<8, HeadsPerWarp>,
};
// One table indexed by (heads per warp - 1, Values - 1); adding a G tier is
// one more row here, not another dispatch arm.
constexpr const SplitBatchLauncher* kSplitTierLaunchers[] = {
    kSplitLaunchers<1>, kSplitLaunchers<2>, kSplitLaunchers<3>};

// Gated q8 shallow group entry: one fused block per (sequence, head) fills the
// attention output and the primary q8 workspace rows for the whole batch.
using SplitCombineQ8BatchLauncher = void (*)(AttentionPointers, int, int, int,
                                             int);
template <int Values>
void launch_attention_split_combine_q8_batch(AttentionPointers pointers,
                                             int heads, int kv_heads, int batch,
                                             int gate_stride) {
    launch_chain(true, dim3(256),
                 attention_split_combine_batch_kernel<Values, true>,
                 dim3(static_cast<unsigned>(heads), 1,
                      static_cast<unsigned>(batch)),
                 pointers, heads, kv_heads, gate_stride);
}
constexpr SplitCombineQ8BatchLauncher kSplitCombineQ8BatchLaunchers[] = {
    launch_attention_split_combine_q8_batch<1>,
    launch_attention_split_combine_q8_batch<2>,
    launch_attention_split_combine_q8_batch<3>,
    launch_attention_split_combine_q8_batch<4>,
    launch_attention_split_combine_q8_batch<5>,
    launch_attention_split_combine_q8_batch<6>,
    launch_attention_split_combine_q8_batch<7>,
    launch_attention_split_combine_q8_batch<8>,
};

// One block per (token row, head row), the q heads first and then the KV heads
// of each row. Every block runs the same block_sum the rms_norm launch uses for
// a row of this width, so the scale is that launch's bit for bit; the
// normalized row is staged in shared memory and the RoPE pair update follows
// one barrier, so the four prologue launches become one for every token width.
// A pair thread owns i and i + rot/2, which are exactly rope_positioned_kernel's
// two writes for pair i. Indexed selects the absolute position: false uses
// base_position + row (one contiguous token block), true uses the per-row
// positions record (group decode sequences with independent position cursors).
template <bool Indexed>
__device__ __forceinline__ void attention_qk_norm_rope_block(
    const float* __restrict__ qg, float* __restrict__ k, float* __restrict__ q_out,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight,
    int heads, int kv_heads, int head_dim, int half_rot,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    int base_position, const RopeBatchPositions& positions, float eps) {
    const int per_row = heads + kv_heads;
    const int block = static_cast<int>(blockIdx.x);
    const int row = block / per_row;
    const int head_block = block - row * per_row;
    const bool is_q = head_block < heads;
    const int head = is_q ? head_block : head_block - heads;
    const std::size_t q_index =
        static_cast<std::size_t>(row) * heads + head;
    const std::size_t k_index =
        static_cast<std::size_t>(row) * kv_heads + head;
    const float* row_x =
        is_q ? qg + q_index * (2 * head_dim) : k + k_index * head_dim;
    float* row_out =
        is_q ? q_out + q_index * head_dim : k + k_index * head_dim;
    const float* row_weight = is_q ? q_weight : k_weight;
    const int lane = static_cast<int>(threadIdx.x);
    const float value = row_x[lane];
    const float scale = rsqrtf(
        block_sum(value * value) / static_cast<float>(head_dim) + eps);
    __shared__ float normalized[kAttentionQkNormRopeMaxHeadDim];
    normalized[lane] = value * scale * row_weight[lane];
    __syncthreads();
    int position;
    if constexpr (Indexed) {
        position = positions.value[row];
    } else {
        position = base_position + row;
    }
    if (lane < half_rot) {
        const float a = normalized[lane];
        const float b = normalized[lane + half_rot];
        const float c =
            cos_table[static_cast<std::size_t>(position) * half_rot + lane];
        const float s =
            sin_table[static_cast<std::size_t>(position) * half_rot + lane];
        row_out[lane] = a * c - b * s;
        row_out[lane + half_rot] = a * s + b * c;
    } else if (lane >= 2 * half_rot) {
        // Lanes in [rot/2, rot) own the second half of a rotated pair, which
        // the pair thread above already wrote; the tail is not rotated.
        row_out[lane] = normalized[lane];
    }
}

__global__ void attention_qk_norm_rope_kernel(
    const float* __restrict__ qg, float* __restrict__ k, float* __restrict__ q_out,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight,
    int rows, int heads, int kv_heads, int head_dim, int half_rot,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    int base_position, float eps) {
    chain_wait();
    attention_qk_norm_rope_block<false>(
        qg, k, q_out, q_weight, k_weight, heads, kv_heads, head_dim, half_rot,
        cos_table, sin_table, base_position, RopeBatchPositions{}, eps);
    (void)rows;
    chain_trigger();
}

// Group-decode variant: the same per-(row, head) block body with each row's
// absolute position taken from the positions record, replacing the q/k norm and
// row-positioned RoPE pair in one launch for grouped sequences whose position
// cursors differ.
__global__ void attention_qk_norm_rope_rows_kernel(
    const float* __restrict__ qg, float* __restrict__ k, float* __restrict__ q_out,
    const float* __restrict__ q_weight, const float* __restrict__ k_weight,
    int heads, int kv_heads, int head_dim, int half_rot,
    const float* __restrict__ cos_table, const float* __restrict__ sin_table,
    RopeBatchPositions positions, float eps) {
    chain_wait();
    attention_qk_norm_rope_block<true>(
        qg, k, q_out, q_weight, k_weight, heads, kv_heads, head_dim, half_rot,
        cos_table, sin_table, 0, positions, eps);
    chain_trigger();
}
}  // namespace

Status attention(const float* q, const float* k, const float* v, int q_len, int kv_len,
                 int heads, int kv_heads, int head_dim, float* out,
                 float* partials, const float* gate, int gate_stride,
                 void* tile) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || q_len <= 0 ||
        kv_len < q_len || !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if ((gate == nullptr) != (tile == nullptr) ||
        (gate != nullptr &&
         (gate_stride < head_dim ||
          (head_dim % 128 == 0 &&
           (reinterpret_cast<std::uintptr_t>(gate) % 16 != 0 ||
            gate_stride % 4 != 0 ||
            reinterpret_cast<std::uintptr_t>(tile) % 4 != 0))))) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kLaunchers)) return Status::Unsupported;
    const long long rowwise_warps = static_cast<long long>(q_len) * heads;
    // The tiled launch is one warp per (tile, head), so its grid must be sized
    // by ceil(q_len / Rows) * heads, not by q_len * heads / Rows: the latter
    // drops the partial tail tile's high heads when q_len is not a multiple of
    // Rows.
    const long long tiled_warps =
        static_cast<long long>((q_len + kPrefillRows - 1) / kPrefillRows) * heads;
    if (rowwise_warps > 0x7fffffffLL) return Status::Error;
    const int prefill_splits = attention_prefill_splits(q_len, kv_len, heads);
    if (prefill_splits > 0 && partials != nullptr) {
        return attention_prefill_split(q, k, v, q_len, kv_len, heads, kv_heads,
                                       head_dim, prefill_splits, partials, out,
                                       gate, gate_stride, tile);
    }
    if (gate != nullptr || tile != nullptr) return Status::Unsupported;
    if (q_len > 1 && tiled_warps >= kPrefillTileMinWarps) {
        kLaunchers[values - 1](q, k, v, q_len, kv_len, heads, kv_heads, out,
                               prefill_block_count(
                                   static_cast<int>(tiled_warps)));
    } else {
        kRowwiseLaunchers[values - 1](
            q, k, v, q_len, kv_len, heads, kv_heads, out,
            prefill_block_count(static_cast<int>(rowwise_warps)));
    }
    return finish_launch();
}

Status attention_prefill_split(const float* q, const float* k, const float* v,
                               int q_len, int kv_len, int heads, int kv_heads,
                               int head_dim, int splits, float* partials,
                               float* out, const float* gate, int gate_stride,
                               void* tile) {
    if (q == nullptr || k == nullptr || v == nullptr || partials == nullptr ||
        out == nullptr || q_len <= 0 || kv_len < q_len || splits <= 0 ||
        !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if ((gate == nullptr) != (tile == nullptr) ||
        (gate != nullptr &&
         (gate_stride < head_dim ||
          (head_dim % 128 == 0 &&
           (reinterpret_cast<std::uintptr_t>(gate) % 16 != 0 ||
            gate_stride % 4 != 0 ||
            reinterpret_cast<std::uintptr_t>(tile) % 4 != 0))))) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    // A kv group of an even number of q-heads runs as head pairs, so each K/V
    // load serves two heads; an odd group keeps one head per warp.
    const int heads_per_warp = (heads / kv_heads) % 2 == 0 ? 2 : 1;
    if (!supports_values(values, kPrefillSplitLaunchers<2>)) return Status::Unsupported;
    const long long split_warps =
        static_cast<long long>((q_len + kPrefillRows - 1) / kPrefillRows) *
        (heads / heads_per_warp) * splits;
    const long long combine_warps = static_cast<long long>(q_len) * heads;
    if (split_warps > 0x7fffffffLL || combine_warps > 0x7fffffffLL) {
        return Status::Error;
    }
    kPrefillSplitTierLaunchers[heads_per_warp - 1][values - 1](
        q, k, v, q_len, kv_len, heads, kv_heads, splits, partials, out,
        prefill_split_block_count(static_cast<int>(split_warps)),
        prefill_block_count(static_cast<int>(combine_warps)), gate, gate_stride,
        tile);
    return finish_launch();
}

Status attention_rows(const float* q, const float* k, const float* v, int q_len,
                      int kv_len, int heads, int kv_heads, int head_dim,
                      float* out) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || q_len <= 0 ||
        kv_len < q_len || !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kRowwiseLaunchers)) return Status::Unsupported;
    const long long warps = static_cast<long long>(q_len) * heads;
    if (warps > 0x7fffffffLL) return Status::Error;
    kRowwiseLaunchers[values - 1](q, k, v, q_len, kv_len, heads, kv_heads, out,
                                  prefill_block_count(static_cast<int>(warps)));
    return finish_launch();
}

Status attention_split(const float* q, const float* k, const float* v, int kv_len,
                       int heads, int kv_heads, int head_dim, int splits,
                       float* partials, float* out) {
    // A single sequence is the group path with one entry.
    const float* qs[1] = {q};
    const float* ks[1] = {k};
    const float* vs[1] = {v};
    const int lens[1] = {kv_len};
    const int counts[1] = {splits};
    float* partial_arrays[1] = {partials};
    float* outs[1] = {out};
    return attention_split_batch(qs, ks, vs, lens, counts, partial_arrays, outs, 1,
                                 heads, kv_heads, head_dim);
}

Status attention_split_q8(const float* q, const float* k, const float* v,
                          int kv_len, int heads, int kv_heads, int head_dim,
                          int splits, float* partials, float* out,
                          const float* gate, int gate_stride,
                          std::uint64_t* generation) {
    if (q == nullptr || k == nullptr || v == nullptr || partials == nullptr ||
        out == nullptr || gate == nullptr || generation == nullptr ||
        kv_len <= 0 || splits <= 0 || gate_stride < head_dim ||
        !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kSplitLaunchers<1>)) return Status::Unsupported;
    if (reinterpret_cast<std::uintptr_t>(k) % 16 != 0 ||
        reinterpret_cast<std::uintptr_t>(v) % 16 != 0) {
        return Status::Unsupported;
    }
    const long long total_warps = static_cast<long long>(heads) * splits;
    if (total_warps > 0x7fffffffLL ||
        static_cast<long long>(heads) * head_dim > 0x7fffffffLL) {
        return Status::Error;
    }
    if (!ensure_q8_workspace(static_cast<std::size_t>(heads) * head_dim)) {
        return Status::Error;
    }
    AttentionPointers pointers{};
    pointers.q[0] = q;
    pointers.k[0] = k;
    pointers.v[0] = v;
    pointers.out[0] = out;
    pointers.partials[0] = partials;
    pointers.gate[0] = gate;
    pointers.q8[0] = q8_workspace.values;
    pointers.scales[0] = q8_workspace.scales;
    pointers.kv_len[0] = kv_len;
    pointers.splits[0] = splits;
    const int heads_per_warp = attention_split_heads_per_warp(
        heads, kv_heads, total_warps, splits);
    const int warps = static_cast<int>(total_warps / heads_per_warp);
    kSplitTierLaunchers[heads_per_warp - 1][values - 1](
        pointers, heads, kv_heads, 1, warps, split_block_count(warps), heads,
        gate, gate_stride, q8_workspace.values, q8_workspace.scales);
    const Status status = finish_launch();
    if (status == Status::Ok) *generation = advance_q8_generation();
    return status;
}

Status attention_split_q8_batch(
    const float* const* q, const float* const* k, const float* const* v,
    const int* kv_len, const int* splits, float* const* partials,
    float* const* out, const float* const* gate, int gate_stride, int batch,
    int heads, int kv_heads, int head_dim, std::uint64_t* generation) {
    if (q == nullptr || k == nullptr || v == nullptr || kv_len == nullptr ||
        splits == nullptr || out == nullptr || gate == nullptr ||
        generation == nullptr || batch <= 0 || batch > kBatchKernelMax ||
        gate_stride < head_dim || !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kSplitLaunchers<1>)) return Status::Unsupported;
    AttentionPointers pointers{};
    for (int index = 0; index < batch; ++index) {
        if (q[index] == nullptr || k[index] == nullptr || v[index] == nullptr ||
            out[index] == nullptr || gate[index] == nullptr ||
            kv_len[index] <= 0 || splits[index] <= 0) {
            return Status::Error;
        }
        // The fused shallow path covers split counts up to eight; deeper or
        // mixed groups keep the separate split/combine + gate path.
        if (splits[index] > 8) return Status::Unsupported;
        if (reinterpret_cast<std::uintptr_t>(k[index]) % 16 != 0 ||
            reinterpret_cast<std::uintptr_t>(v[index]) % 16 != 0) {
            return Status::Unsupported;
        }
        pointers.q[index] = q[index];
        pointers.k[index] = k[index];
        pointers.v[index] = v[index];
        pointers.out[index] = out[index];
        if (partials != nullptr) pointers.partials[index] = partials[index];
        pointers.gate[index] = gate[index];
        pointers.kv_len[index] = kv_len[index];
        pointers.splits[index] = splits[index];
    }
    const long long total_values =
        static_cast<long long>(batch) * heads * head_dim;
    if (total_values > 0x7fffffffLL) return Status::Error;
    if (!ensure_q8_workspace(static_cast<std::size_t>(total_values))) {
        return Status::Error;
    }
    const int q_dim = heads * head_dim;
    const int row_scales = q_dim / kQ8BlockValues;
    for (int index = 0; index < batch; ++index) {
        pointers.q8[index] =
            q8_workspace.values + static_cast<std::size_t>(index) * q_dim;
        pointers.scales[index] = q8_workspace.scales +
                                 static_cast<std::size_t>(index) * row_scales;
    }
    kSplitCombineQ8BatchLaunchers[values - 1](pointers, heads, kv_heads, batch,
                                              gate_stride);
    const Status status = finish_launch();
    if (status == Status::Ok) *generation = advance_q8_generation();
    return status;
}

Status attention_batch(const float* const* q, const float* const* k,
                       const float* const* v, const int* kv_len, float* const* out,
                       int batch, int heads, int kv_heads, int head_dim) {
    if (q == nullptr || k == nullptr || v == nullptr || kv_len == nullptr ||
        out == nullptr || batch <= 0 || batch > kBatchKernelMax ||
        !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kBatchLaunchers)) return Status::Unsupported;
    AttentionPointers pointers{};
    for (int index = 0; index < batch; ++index) {
        if (q[index] == nullptr || k[index] == nullptr || v[index] == nullptr ||
            out[index] == nullptr || kv_len[index] <= 0) {
            return Status::Error;
        }
        pointers.q[index] = q[index];
        pointers.k[index] = k[index];
        pointers.v[index] = v[index];
        pointers.out[index] = out[index];
        pointers.kv_len[index] = kv_len[index];
    }
    kBatchLaunchers[values - 1](pointers, heads, kv_heads, batch);
    return finish_launch();
}

Status attention_split_batch(const float* const* q, const float* const* k,
                             const float* const* v, const int* kv_len,
                             const int* splits, float* const* partials,
                             float* const* out, int batch, int heads,
                             int kv_heads, int head_dim) {
    if (q == nullptr || k == nullptr || v == nullptr || kv_len == nullptr ||
        splits == nullptr || partials == nullptr || out == nullptr || batch <= 0 ||
        batch > kBatchKernelMax || !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kSplitLaunchers<1>)) return Status::Unsupported;
    AttentionPointers pointers{};
    long long total_warps = 0;
    int min_splits = splits[0];
    for (int index = 0; index < batch; ++index) {
        if (q[index] == nullptr || k[index] == nullptr || v[index] == nullptr ||
            partials[index] == nullptr || out[index] == nullptr ||
            kv_len[index] <= 0 || splits[index] <= 0) {
            return Status::Error;
        }
        // The split kernel stages each warp's K/V rows with 16-byte cp.async
        // copies; every row base inherits this alignment.
        if (reinterpret_cast<std::uintptr_t>(k[index]) % 16 != 0 ||
            reinterpret_cast<std::uintptr_t>(v[index]) % 16 != 0) {
            return Status::Unsupported;
        }
        pointers.q[index] = q[index];
        pointers.k[index] = k[index];
        pointers.v[index] = v[index];
        pointers.out[index] = out[index];
        pointers.partials[index] = partials[index];
        pointers.kv_len[index] = kv_len[index];
        pointers.splits[index] = splits[index];
        total_warps += static_cast<long long>(heads) * splits[index];
        if (splits[index] < min_splits) min_splits = splits[index];
    }
    if (total_warps > 0x7fffffffLL) return Status::Error;
    // Adjacent q-heads of one kv_head share every K/V load; the header policy
    // only grows G while the shrunken group still fills the device (and, for
    // G=3, while each sequence keeps the measured per-sequence work).
    const int heads_per_warp = attention_split_heads_per_warp(
        heads, kv_heads, total_warps, min_splits);
    const int warps = static_cast<int>(total_warps / heads_per_warp);
    kSplitTierLaunchers[heads_per_warp - 1][values - 1](
        pointers, heads, kv_heads, batch, warps, split_block_count(warps),
        heads, nullptr, 0, nullptr, nullptr);
    return finish_launch();
}

Status attention_kv_append(const float* k, const float* v, float* const* k_caches,
                           float* const* v_caches, const int* positions, int batch,
                           int kv_dim) {
    if (k == nullptr || v == nullptr || k_caches == nullptr ||
        v_caches == nullptr || positions == nullptr || batch <= 0 ||
        batch > kBatchKernelMax || kv_dim <= 0) {
        return Status::Error;
    }
    KvAppendPointers caches{};
    bool aligned = reinterpret_cast<std::uintptr_t>(k) % 16 == 0 &&
                   reinterpret_cast<std::uintptr_t>(v) % 16 == 0;
    for (int index = 0; index < batch; ++index) {
        if (k_caches[index] == nullptr || v_caches[index] == nullptr ||
            positions[index] < 0) {
            return Status::Error;
        }
        aligned = aligned &&
                  reinterpret_cast<std::uintptr_t>(k_caches[index]) % 16 == 0 &&
                  reinterpret_cast<std::uintptr_t>(v_caches[index]) % 16 == 0;
        caches.k[index] = k_caches[index];
        caches.v[index] = v_caches[index];
        caches.position[index] = positions[index];
    }
    if (kv_dim % 4 == 0 && aligned) {
        const int vectors = kv_dim / 4;
        launch_chain(true, dim3(warp_threads(vectors)), kv_append_kernel<true>,
                     dim3(block_count(vectors), static_cast<unsigned>(batch)), k,
                     v, caches, kv_dim);
    } else {
        launch_chain(true, dim3(warp_threads(kv_dim)), kv_append_kernel<false>,
                     dim3(block_count(kv_dim), static_cast<unsigned>(batch)), k, v,
                     caches, kv_dim);
    }
    return finish_launch();
}

Status attention_qk_norm_rope(const float* qg, float* k, float* q_out,
                              const float* q_weight, const float* k_weight,
                              int heads, int kv_heads, int head_dim, int rot,
                              const float* cos_table, const float* sin_table,
                              int position, float eps, int rows) {
    if (qg == nullptr || k == nullptr || q_out == nullptr ||
        q_weight == nullptr || k_weight == nullptr || rows <= 0 ||
        !valid_shape(heads, kv_heads, head_dim) || position < 0) {
        return Status::Error;
    }
    if (!attention_qk_norm_rope_supported(head_dim)) return Status::Unsupported;
    if (rot < 0 || rot > head_dim || rot % 2 != 0) return Status::Error;
    if (rot > 0 && (cos_table == nullptr || sin_table == nullptr)) {
        return Status::Error;
    }
    const long long blocks =
        static_cast<long long>(rows) * (heads + kv_heads);
    if (blocks > 0x7fffffffLL) return Status::Error;
    launch_chain(true, dim3(head_dim), attention_qk_norm_rope_kernel,
                 dim3(static_cast<unsigned>(blocks)), qg, k, q_out, q_weight,
                 k_weight, rows, heads, kv_heads, head_dim, rot / 2, cos_table,
                 sin_table, position, eps);
    return finish_launch();
}

Status attention_qk_norm_rope_rows(const float* qg, float* k, float* q_out,
                                   const float* q_weight, const float* k_weight,
                                   int heads, int kv_heads, int head_dim, int rot,
                                   const float* cos_table, const float* sin_table,
                                   RopeBatchPositions positions, float eps,
                                   int rows) {
    if (qg == nullptr || k == nullptr || q_out == nullptr ||
        q_weight == nullptr || k_weight == nullptr || rows <= 0 ||
        rows > kBatchKernelMax || !valid_shape(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    for (int row = 0; row < rows; ++row) {
        if (positions.value[row] < 0) return Status::Error;
    }
    if (!attention_qk_norm_rope_supported(head_dim)) return Status::Unsupported;
    if (rot < 0 || rot > head_dim || rot % 2 != 0) return Status::Error;
    if (rot > 0 && (cos_table == nullptr || sin_table == nullptr)) {
        return Status::Error;
    }
    const long long blocks =
        static_cast<long long>(rows) * (heads + kv_heads);
    if (blocks > 0x7fffffffLL) return Status::Error;
    launch_chain(true, dim3(head_dim), attention_qk_norm_rope_rows_kernel,
                 dim3(static_cast<unsigned>(blocks)), qg, k, q_out, q_weight,
                 k_weight, heads, kv_heads, head_dim, rot / 2, cos_table,
                 sin_table, positions, eps);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
