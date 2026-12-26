#include "paged_attention.h"

#include "activation.cuh"
#include "attention.h"
#include "attention_math.cuh"
#include "batch_limits.h"
#include "launch.cuh"
#include "q8_workspace.cuh"
#include "reduction.cuh"

#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace instinct::kernel::cuda {
namespace {
__device__ __forceinline__ float load1(const float* p) { return *p; }
__device__ __forceinline__ float4 load4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ void store1(float* p, float value) { *p = value; }
__device__ __forceinline__ void store4(float* p, float4 value) {
    *reinterpret_cast<float4*>(p) = value;
}
#if INSTINCT_KV_F16
__device__ __forceinline__ float load1(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float4 load4(const __half* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 low = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 high = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    return make_float4(low.x, low.y, high.x, high.y);
}
__device__ __forceinline__ void store1(__half* p, float value) {
    *p = __float2half(value);
}
__device__ __forceinline__ void store4(__half* p, float4 value) {
    const __half2 low = __floats2half2_rn(value.x, value.y);
    const __half2 high = __floats2half2_rn(value.z, value.w);
    *reinterpret_cast<uint2*>(p) =
        make_uint2(*reinterpret_cast<const unsigned*>(&low),
                   *reinterpret_cast<const unsigned*>(&high));
}
#endif

// Loads/stores this lane's Values-element span in the same layout the
// contiguous attention kernels use: wide (one float4 per 128-element half) for
// prefill shapes whose head_dim is a multiple of 128, lane-strided otherwise.
// Matching the layout keeps the paged kernels bitwise with the contiguous path.
template <int Values, bool Wide, typename T>
__device__ __forceinline__ void paged_load_span(
    const T* base, int lane, std::size_t offset,
    float (&values)[Values]) {
    if constexpr (Wide) {
        static_assert(Values % 4 == 0, "the wide span layout needs whole float4s");
#pragma unroll
        for (int half = 0; half < Values / 4; ++half) {
            const float4 group = load4(base + offset + 128 * half + 4 * lane);
            values[4 * half + 0] = group.x;
            values[4 * half + 1] = group.y;
            values[4 * half + 2] = group.z;
            values[4 * half + 3] = group.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            values[i] = load1(base + offset + lane + 32 * i);
        }
    }
}

// Pointer-shaped paged_load_span for the prefill key walk: the caller folds
// this lane's own offset into the pointer (4*lane in the wide layout, lane in
// the strided one), so a key step only adds the key's row offset and the
// addresses are byte-for-byte paged_load_span's.
template <int Values, bool Wide, typename T>
__device__ __forceinline__ void paged_load_span_ptr(const T* p,
                                                    float (&values)[Values]) {
    if constexpr (Wide) {
        static_assert(Values % 4 == 0, "the wide span layout needs whole float4s");
#pragma unroll
        for (int half = 0; half < Values / 4; ++half) {
            const float4 group = load4(p + 128 * half);
            values[4 * half + 0] = group.x;
            values[4 * half + 1] = group.y;
            values[4 * half + 2] = group.z;
            values[4 * half + 3] = group.w;
        }
    } else {
#pragma unroll
        for (int i = 0; i < Values; ++i) values[i] = load1(p + 32 * i);
    }
}

template <int Values, bool Wide>
__device__ __forceinline__ void paged_store_span(
    float* base, int lane, std::size_t offset, float scale,
    const float (&values)[Values]) {
    if constexpr (Wide) {
        static_assert(Values % 4 == 0, "the wide span layout needs whole float4s");
#pragma unroll
        for (int half = 0; half < Values / 4; ++half) {
            *reinterpret_cast<float4*>(base + offset + 128 * half + 4 * lane) =
                make_float4(values[4 * half + 0] * scale,
                            values[4 * half + 1] * scale,
                            values[4 * half + 2] * scale,
                            values[4 * half + 3] * scale);
        }
    } else {
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            base[offset + lane + 32 * i] = values[i] * scale;
        }
    }
}

// Same two-row butterfly as attention.cu's warp_sum_pair: two independent
// warp sums (two rows of a prefill tile, two q-heads, or two keys of one row)
// in six shuffles. Each value keeps warp_sum's pairwise reduction tree (the
// first xor-16 add only swaps the operands of warp_sum's a[L] + a[L ^ 16], and
// float addition commutes), so pairing is bitwise with two warp_sum calls; a
// zero partner leaves the other value's sum unchanged.
__device__ __forceinline__ void paged_warp_sum_pair(float& row0, float& row1) {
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

// One key's online-softmax step for a query tile of up to two rows and
// HeadsPerWarp adjacent q-heads sharing one kv_head. `Interior` is the full
// two-row tile's predicate-free form: key <= base_keys, so both rows are
// causal-valid and no row or key bound is checked. Every state keeps the
// contiguous path's dot, warp reduction and softmax_update order, so the
// interior loop is bitwise with the guarded loop it replaces.
template <int Values, int HeadsPerWarp, bool Ftz, bool Interior>
__device__ __forceinline__ void paged_prefill_key(
    const float (&q_values)[HeadsPerWarp][2][Values],
    const float (&k_values)[Values], const float (&v_values)[Values],
    int key, int base_keys, int rows,
    float (&acc)[HeadsPerWarp][2][Values],
    float (&running_max)[HeadsPerWarp][2],
    float (&running_sum)[HeadsPerWarp][2]) {
    float scores[HeadsPerWarp][2];
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            scores[hh][r] = 0.0f;
            if constexpr (!Interior) {
                if (r >= rows) continue;
            }
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                scores[hh][r] += q_values[hh][r][i] * k_values[i];
            }
        }
    }
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
        paged_warp_sum_pair(scores[hh][0], scores[hh][1]);
    }
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if constexpr (!Interior) {
                if (r >= rows || key > base_keys + r) continue;
            }
            softmax_update<Values, Ftz>(
                scores[hh][r], v_values, acc[hh][r], running_max[hh][r],
                running_sum[hh][r]);
        }
    }
}

// Online softmax over paged keys [begin, end) for a query tile of up to two
// rows and HeadsPerWarp adjacent q-heads sharing one kv_head; both paged
// prefill kernels (unsplit and split) use it. The walk has the shape of the
// contiguous prefill split kernel's phased walk: K/V for the next key are
// loaded into the other register buffer before the current key's body runs,
// two keys per iteration so the buffers ping-pong instead of being copied,
// and lane-folded K/V pointers step one row per key, re-based from the block
// table when the walk crosses into the next block. Full two-row tiles run the
// interior keys (key <= base_keys, valid for both rows) through the
// predicate-free body; the phases end at end - 1 so no prefetch reads past
// the range, and the peeled last key takes the guarded body. Partial one-row
// tiles take the guarded body throughout. The in-function cursor mirrors
// PagedKeyCursor with less live state (alternatives in docs/design/26). The
// walk shape is a performance choice only: every key is still visited once
// in ascending order with the same dot, reduction and softmax_update, so the
// result is bitwise with the contiguous prefill kernels (unsplit and split)
// whatever walk they use.
template <int Values, int HeadsPerWarp, bool Wide, bool Ftz>
__device__ __forceinline__ void paged_prefill_range(
    const float (&q_values)[HeadsPerWarp][2][Values],
    const PagedKv* k_pool, const PagedKv* v_pool, const int* block_table,
    int block_tokens, int begin, int end, int kv_head, int kv_heads,
    int base_keys, int rows,
    float (&acc)[HeadsPerWarp][2][Values],
    float (&running_max)[HeadsPerWarp][2],
    float (&running_sum)[HeadsPerWarp][2]) {
    if (begin >= end) return;
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const std::size_t span = static_cast<std::size_t>(kv_heads) * kHeadDim;
    const std::size_t lane_offset =
        static_cast<std::size_t>(kv_head) * kHeadDim +
        (Wide ? 4 * lane : lane);
    // Lane-folded K/V pointers to the current key; advance() steps them by
    // one row inside a block and re-bases them on the next physical block.
    int logical = begin / block_tokens;
    int slot = begin - logical * block_tokens;
    std::size_t row =
        (static_cast<std::size_t>(block_table[logical]) * block_tokens +
         slot) * span + lane_offset;
    const PagedKv* kp = k_pool + row;
    const PagedKv* vp = v_pool + row;
    const auto advance = [&]() {
        if (++slot == block_tokens) {
            slot = 0;
            ++logical;
            row = static_cast<std::size_t>(block_table[logical]) *
                      block_tokens * span + lane_offset;
            kp = k_pool + row;
            vp = v_pool + row;
        } else {
            kp += span;
            vp += span;
        }
    };
    float current_k[Values];
    float current_v[Values];
    float next_k[Values];
    float next_v[Values];
    paged_load_span_ptr<Values, Wide>(kp, current_k);
    paged_load_span_ptr<Values, Wide>(vp, current_v);
    const int interior_end =
        rows == 2 ? max(begin, min(end - 1, base_keys + 1)) : begin;
    int j = begin;
    for (; j + 1 < interior_end; j += 2) {
        advance();
        paged_load_span_ptr<Values, Wide>(kp, next_k);
        paged_load_span_ptr<Values, Wide>(vp, next_v);
        paged_prefill_key<Values, HeadsPerWarp, Ftz, true>(
            q_values, current_k, current_v, j, base_keys, rows, acc,
            running_max, running_sum);
        advance();
        paged_load_span_ptr<Values, Wide>(kp, current_k);
        paged_load_span_ptr<Values, Wide>(vp, current_v);
        paged_prefill_key<Values, HeadsPerWarp, Ftz, true>(
            q_values, next_k, next_v, j + 1, base_keys, rows, acc,
            running_max, running_sum);
    }
    if (j < interior_end) {
        advance();
        paged_load_span_ptr<Values, Wide>(kp, next_k);
        paged_load_span_ptr<Values, Wide>(vp, next_v);
        paged_prefill_key<Values, HeadsPerWarp, Ftz, true>(
            q_values, current_k, current_v, j, base_keys, rows, acc,
            running_max, running_sum);
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            current_k[i] = next_k[i];
            current_v[i] = next_v[i];
        }
        ++j;
    }
    for (; j + 1 < end - 1; j += 2) {
        advance();
        paged_load_span_ptr<Values, Wide>(kp, next_k);
        paged_load_span_ptr<Values, Wide>(vp, next_v);
        paged_prefill_key<Values, HeadsPerWarp, Ftz, false>(
            q_values, current_k, current_v, j, base_keys, rows, acc,
            running_max, running_sum);
        advance();
        paged_load_span_ptr<Values, Wide>(kp, current_k);
        paged_load_span_ptr<Values, Wide>(vp, current_v);
        paged_prefill_key<Values, HeadsPerWarp, Ftz, false>(
            q_values, next_k, next_v, j + 1, base_keys, rows, acc,
            running_max, running_sum);
    }
    if (j < end - 1) {
        advance();
        paged_load_span_ptr<Values, Wide>(kp, next_k);
        paged_load_span_ptr<Values, Wide>(vp, next_v);
        paged_prefill_key<Values, HeadsPerWarp, Ftz, false>(
            q_values, current_k, current_v, j, base_keys, rows, acc,
            running_max, running_sum);
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            current_k[i] = next_k[i];
            current_v[i] = next_v[i];
        }
    }
    paged_prefill_key<Values, HeadsPerWarp, Ftz, false>(
        q_values, current_k, current_v, end - 1, base_keys, rows, acc,
        running_max, running_sum);
}

template <int Values, int HeadsPerWarp, bool Wide>
__device__ __forceinline__ void paged_prefill_init_tile(
    const float* q, int heads, int kv_heads, int first, int h0, int rows,
    int& kv_head, float (&q_values)[HeadsPerWarp][2][Values],
    float (&acc)[HeadsPerWarp][2][Values],
    float (&running_max)[HeadsPerWarp][2],
    float (&running_sum)[HeadsPerWarp][2]) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    kv_head = h0 / (heads / kv_heads);
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            running_max[hh][r] = -INFINITY;
            running_sum[hh][r] = 0.0f;
            if (r >= rows) continue;
            const std::size_t row_offset =
                (static_cast<std::size_t>(first + r) * heads + h0 + hh) *
                kHeadDim;
            paged_load_span<Values, Wide>(q, lane, row_offset, q_values[hh][r]);
#pragma unroll
            for (int i = 0; i < Values; ++i) q_values[hh][r][i] *= scale;
        }
    }
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < Values; ++i) acc[hh][r][i] = 0.0f;
        }
    }
}

// Each staged key is one K row then one V row of head_dim floats.
template <int Values>
constexpr int kPagedStageTile = 2 * Values * 32;
// Keys in flight per warp's private stage. The split decode walk
// double-buffers. The row-at-a-time walk runs one warp per block over the
// whole causal range and consumes keys in pairs, so it keeps four in flight:
// a pair being read plus the next pair landing (three stages leave the next
// pair half-staged and measured slower, six measured no better; numbers in
// docs/design/26). At head_dim 256 that is 8 KB per one-warp block; the Wide
// row kernel (86 registers) measured 20 resident blocks per SM with the
// occupancy API, and the strided one (70 registers) is shared-memory bound
// at about 25. The row path launches at most q_len < 86 rows x heads warps
// for a prefill chunk (18 per SM on the 27B shape) and kBatchKernelMax x
// heads for grouped shallow decode, under either cap. The split walk keeps
// its own copy of the cp.async loop: routing it through the shared staging
// helper (then one key per step) raised the <8, 3> split kernel from 96 to
// 106 registers (seven to six resident blocks per SM).
constexpr int kPagedSplitStages = 2;
constexpr int kPagedFusedPairStages = 3;
constexpr int kPagedPairStages = 4;
template <int Stages>
constexpr bool kPagedPaired = Stages != kPagedSplitStages;
template <int Values, int Stages>
constexpr int kPagedStageFloats = Stages * kPagedStageTile<Values>;

template <int Values>
__device__ __forceinline__ void paged_stage_key_async(
    const PagedKv* k_pool, const PagedKv* v_pool, std::size_t offset,
    float* staged) {
    constexpr int kHeadDim = Values * 32;
    PagedKv* staged_k = reinterpret_cast<PagedKv*>(staged);
    PagedKv* staged_v = staged_k + kHeadDim;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int base = lane * 4; base < kHeadDim; base += 128) {
        __pipeline_memcpy_async(staged_k + base, k_pool + offset + base,
                                4 * sizeof(PagedKv));
        __pipeline_memcpy_async(staged_v + base, v_pool + offset + base,
                                4 * sizeof(PagedKv));
    }
}

// Walks paged keys in ascending logical order, resolving one physical block
// per logical block and advancing the flattened offset by the KV span. The
// pool pointers passed to the cursor are already offset to `kv_head`.
struct PagedKeyCursor {
    const int* block_table;
    int block_tokens;
    std::size_t kv_stride;
    int logical;
    int slot;
    std::size_t offset;
    __device__ __forceinline__ PagedKeyCursor(const int* table, int tokens,
                                              int kv_heads, int head_dim,
                                              int key)
        : block_table(table), block_tokens(tokens),
          kv_stride(static_cast<std::size_t>(kv_heads) * head_dim) {
        logical = key / block_tokens;
        slot = key - logical * block_tokens;
        offset = block_base(logical) +
                 static_cast<std::size_t>(slot) * kv_stride;
    }
    __device__ __forceinline__ std::size_t block_base(int block) const {
        return static_cast<std::size_t>(block_table[block]) *
               static_cast<std::size_t>(block_tokens) * kv_stride;
    }
    __device__ __forceinline__ void advance() {
        ++slot;
        if (slot == block_tokens) {
            slot = 0;
            ++logical;
            offset = block_base(logical);
        } else {
            offset += kv_stride;
        }
    }
};

// Streams paged keys [begin, end) (begin < end) of `kv_head` through the
// warp's private Stages-deep shared tile with cp.async (16-byte aligned pools)
// and hands the keys' K/V spans, read back in the Wide or lane-strided layout,
// to `step` two consecutive keys at a time in ascending key order. `step`
// takes (k_first, v_first, k_second, v_second, has_second): a std::true_type
// tag for a pair, a std::false_type tag (second spans aliasing the first) for
// a lone last key, so one body serves both. One commit group per staged key
// (empty past `end`) and two per pair, so waiting for all but the newest
// Stages - 2 groups completes exactly the pair's keys, and for all but the
// newest Stages - 1 the lone last key; __syncwarp publishes every lane's
// copies before the read and orders the slots' refill after every lane has
// read them. No register holds a key beyond the pair being consumed, and the
// values each step sees are exactly the pool's, so a walk through this helper
// is bitwise with a direct-load walk over the same keys.
template <int Values, bool Wide, int Stages, typename Step>
__device__ __forceinline__ void paged_stream_key_pairs(
    const PagedKv* k_pool, const PagedKv* v_pool, const int* block_table,
    int block_tokens, int begin, int end, int kv_head, int kv_heads,
    float* stage, Step&& step) {
    static_assert(Stages >= 3, "a key pair plus at least one key in flight");
    constexpr int kHeadDim = Values * 32;
    constexpr int kTile = kPagedStageTile<Values>;
    const int lane = threadIdx.x & 31;
    const std::size_t head_offset =
        static_cast<std::size_t>(kv_head) * kHeadDim;
    const PagedKv* k_head = k_pool + head_offset;
    const PagedKv* v_head = v_pool + head_offset;
    PagedKeyCursor cursor(block_table, block_tokens, kv_heads, kHeadDim,
                          begin);
#pragma unroll
    for (int slot = 0; slot < Stages; ++slot) {
        if (begin + slot < end) {
            if (slot > 0) cursor.advance();
            paged_stage_key_async<Values>(k_head, v_head, cursor.offset,
                                          stage + slot * kTile);
        }
        __pipeline_commit();
    }
    int buffer = 0;
    int key = begin;
    for (; key + 1 < end; key += 2) {
        __pipeline_wait_prior(Stages - 2);
        __syncwarp();
        const int next_slot = buffer + 1 == Stages ? 0 : buffer + 1;
        const PagedKv* tile_first =
            reinterpret_cast<const PagedKv*>(stage + buffer * kTile);
        const PagedKv* tile_second =
            reinterpret_cast<const PagedKv*>(stage + next_slot * kTile);
        float k_first[Values];
        float v_first[Values];
        float k_second[Values];
        float v_second[Values];
        paged_load_span<Values, Wide>(tile_first, lane, 0, k_first);
        paged_load_span<Values, Wide>(tile_first + kHeadDim, lane, 0,
                                      v_first);
        paged_load_span<Values, Wide>(tile_second, lane, 0, k_second);
        paged_load_span<Values, Wide>(tile_second + kHeadDim, lane, 0,
                                      v_second);
        __syncwarp();
        if (key + Stages < end) {
            cursor.advance();
            paged_stage_key_async<Values>(k_head, v_head, cursor.offset,
                                          stage + buffer * kTile);
        }
        __pipeline_commit();
        if (key + 1 + Stages < end) {
            cursor.advance();
            paged_stage_key_async<Values>(k_head, v_head, cursor.offset,
                                          stage + next_slot * kTile);
        }
        __pipeline_commit();
        step(k_first, v_first, k_second, v_second, std::true_type{});
        buffer = next_slot + 1 == Stages ? 0 : next_slot + 1;
    }
    if (key < end) {
        __pipeline_wait_prior(Stages - 1);
        __syncwarp();
        const PagedKv* tile =
            reinterpret_cast<const PagedKv*>(stage + buffer * kTile);
        float k_values[Values];
        float v_values[Values];
        paged_load_span<Values, Wide>(tile, lane, 0, k_values);
        paged_load_span<Values, Wide>(tile + kHeadDim, lane, 0, v_values);
        step(k_values, v_values, k_values, v_values, std::false_type{});
    }
}

// Online softmax of one query row over keys [begin, end) through the staged
// walk. Two consecutive keys' dots are reduced in one paged_warp_sum_pair
// butterfly (a lone last key with a zero partner), which keeps each key's
// warp_sum tree, and their updates still run in key order, so the pair walk is
// bitwise with the one-key walk while two independent dot/shuffle chains
// overlap. Kept apart from paged_attention_head: folding the two (or inlining
// the walk) measured ~4.5% slower on the short-suffix prefill shape.
template <int Values, bool Wide, int Stages, int HeadsPerWarp>
__device__ __forceinline__ void paged_attention_range(
    const float* q_row, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int begin, int end, int kv_head,
    int kv_heads, float* stage, float (&acc)[HeadsPerWarp][Values],
    float (&running_max)[HeadsPerWarp], float (&running_sum)[HeadsPerWarp]) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));
    float q_values[HeadsPerWarp][Values];
#pragma unroll
    for (int head = 0; head < HeadsPerWarp; ++head) {
        paged_load_span<Values, Wide>(q_row, lane, head * kHeadDim,
                                      q_values[head]);
#pragma unroll
        for (int index = 0; index < Values; ++index) {
            q_values[head][index] *= scale;
        }
    }
    if (begin >= end) return;
    paged_stream_key_pairs<Values, Wide, Stages>(
        k_pool, v_pool, block_table, block_tokens, begin, end, kv_head,
        kv_heads, stage,
        [&](const float (&k_first)[Values], const float (&v_first)[Values],
            const float (&k_second)[Values], const float (&v_second)[Values],
            auto has_second) {
            constexpr bool kPair = decltype(has_second)::value;
            float first[HeadsPerWarp] = {};
            float second[HeadsPerWarp] = {};
#pragma unroll
            for (int head = 0; head < HeadsPerWarp; ++head) {
#pragma unroll
                for (int index = 0; index < Values; ++index) {
                    first[head] += q_values[head][index] * k_first[index];
                    if constexpr (kPair) {
                        second[head] +=
                            q_values[head][index] * k_second[index];
                    }
                }
                paged_warp_sum_pair(first[head], second[head]);
            }
#pragma unroll
            for (int head = 0; head < HeadsPerWarp; ++head) {
                softmax_update<Values>(first[head], v_first, acc[head],
                                       running_max[head], running_sum[head]);
                if constexpr (kPair) {
                    softmax_update<Values>(second[head], v_second, acc[head],
                                           running_max[head],
                                           running_sum[head]);
                }
            }
        });
}

template <int Values, bool Wide>
__device__ __forceinline__ void paged_attention_head(
    const float* q_row, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int kv_head, int position,
    int kv_heads, float* stage, float* out_row) {
    const int lane = threadIdx.x & 31;
    float acc[1][Values] = {};
    float running_max[1] = {-INFINITY};
    float running_sum[1] = {};
    paged_attention_range<Values, Wide, kPagedPairStages>(
        q_row, k_pool, v_pool, block_table, block_tokens, 0, position + 1,
        kv_head, kv_heads, stage, acc, running_max, running_sum);
    const float inv_sum = 1.0f / running_sum[0];
    paged_store_span<Values, Wide>(out_row, lane, 0, inv_sum, acc[0]);
}

struct PagedSequence {
    const float* q;
    const int* block_table;
    int q_len;
    int kv_len;
    float* out;
};

struct PagedAttentionBatch {
    PagedSequence sequences[kBatchKernelMax];
};

template <int Values, int HeadsPerWarp, int Stages>
__device__ __forceinline__ void paged_attention_split_range(
    const float* q_head_base, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int begin, int end,
    int kv_head, int kv_heads, float* stage,
    float (&acc)[HeadsPerWarp][Values],
    float (&running_max)[HeadsPerWarp],
    float (&running_sum)[HeadsPerWarp]) {
    if (begin >= end) return;
    if constexpr (kPagedPaired<Stages>) {
        paged_attention_range<Values, false, Stages>(
            q_head_base, k_pool, v_pool, block_table, block_tokens, begin,
            end, kv_head, kv_heads, stage, acc, running_max, running_sum);
        return;
    }
    constexpr int kHeadDim = Values * 32;
    constexpr int kTile = kPagedStageTile<Values>;
    const int lane = threadIdx.x & 31;
    const float scale = kLog2E / sqrtf(static_cast<float>(kHeadDim));
    float q_values[HeadsPerWarp][Values];
#pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        paged_load_span<Values, false>(q_head_base, lane,
                                        static_cast<std::size_t>(h) * kHeadDim,
                                        q_values[h]);
#pragma unroll
        for (int i = 0; i < Values; ++i) q_values[h][i] *= scale;
    }
    // Each warp stages its own K/V stream in a private double-buffered shared
    // tile with cp.async, so no register holds the next key and no block
    // barrier is needed; the key order and per-key arithmetic are the scalar
    // walk's, so results stay bitwise identical.
    const std::size_t head_offset =
        static_cast<std::size_t>(kv_head) * kHeadDim;
    const PagedKv* k_head = k_pool + head_offset;
    const PagedKv* v_head = v_pool + head_offset;
    PagedKeyCursor cursor(block_table, block_tokens, kv_heads, kHeadDim,
                          begin);
    paged_stage_key_async<Values>(k_head, v_head, cursor.offset, stage);
    __pipeline_commit();
    if (begin + 1 < end) {
        cursor.advance();
        paged_stage_key_async<Values>(k_head, v_head, cursor.offset,
                                      stage + kTile);
    }
    __pipeline_commit();
    int buffer = 0;
    for (int key = begin; key < end; ++key) {
        // The newest group is the key after this one, so allowing one group
        // in flight completes exactly this key's copies.
        __pipeline_wait_prior(1);
        __syncwarp();
        const PagedKv* tile_k =
            reinterpret_cast<const PagedKv*>(stage + buffer * kTile);
        const PagedKv* tile_v = tile_k + kHeadDim;
        float k_values[Values];
        float v_values[Values];
        paged_load_span<Values, false>(tile_k, lane, 0, k_values);
        paged_load_span<Values, false>(tile_v, lane, 0, v_values);
        // Every lane has read the slot before any lane refills it.
        __syncwarp();
        if (key + 2 < end) {
            cursor.advance();
            paged_stage_key_async<Values>(k_head, v_head, cursor.offset,
                                          stage + buffer * kTile);
        }
        __pipeline_commit();
        float scores[HeadsPerWarp];
#pragma unroll
        for (int h = 0; h < HeadsPerWarp; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < Values; ++i) {
                dot += q_values[h][i] * k_values[i];
            }
            scores[h] = dot;
        }
        if constexpr (HeadsPerWarp >= 2) {
            paged_warp_sum_pair(scores[0], scores[1]);
#pragma unroll
            for (int h = 2; h < HeadsPerWarp; ++h) {
                scores[h] = warp_sum(scores[h]);
            }
        } else {
            scores[0] = warp_sum(scores[0]);
        }
#pragma unroll
        for (int h = 0; h < HeadsPerWarp; ++h) {
            softmax_update<Values>(scores[h], v_values, acc[h],
                                   running_max[h], running_sum[h]);
        }
        buffer ^= 1;
    }
}

template <int Values, int HeadsPerWarp, int Stages>
__device__ __forceinline__ void paged_attention_split_head(
    const float* q_head_base, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int kv_len, int heads,
    int head_base, int split, int splits, int kv_head, int kv_heads,
    float* partials, float* stage) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int chunk = (kv_len + splits - 1) / splits;
    const int split_start = split * chunk < kv_len ? split * chunk : kv_len;
    const int split_end =
        split_start + chunk < kv_len ? split_start + chunk : kv_len;
    float acc[HeadsPerWarp][Values] = {};
    float running_max[HeadsPerWarp];
    float running_sum[HeadsPerWarp];
#pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        running_max[h] = -INFINITY;
        running_sum[h] = 0.0f;
    }
    paged_attention_split_range<Values, HeadsPerWarp, Stages>(
        q_head_base, k_pool, v_pool, block_table, block_tokens, split_start,
        split_end, kv_head, kv_heads, stage, acc, running_max, running_sum);
    const std::size_t stats_base =
        static_cast<std::size_t>(heads) * splits * kHeadDim;
#pragma unroll
    for (int h = 0; h < HeadsPerWarp; ++h) {
        const int head = head_base + h;
        const std::size_t index =
            static_cast<std::size_t>(head) * splits + split;
        float* values = partials + index * kHeadDim;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            values[lane + 32 * i] = acc[h][i];
        }
        if (lane == 0) {
            float* stats = partials + stats_base + index * 2;
            stats[0] = running_max[h];
            stats[1] = running_sum[h];
        }
    }
}

struct PagedSplitBatch {
    const float* q[kBatchKernelMax];
    const int* block_table[kBatchKernelMax];
    float* partials[kBatchKernelMax];
    float* out[kBatchKernelMax];
    const float* gate[kBatchKernelMax];
    int kv_len[kBatchKernelMax];
    int splits[kBatchKernelMax];
};

constexpr int kPagedSplitWarpsPerBlock = 3;

template <int Values, int HeadsPerWarp, int Stages>
__launch_bounds__(32 * kPagedSplitWarpsPerBlock)
__global__ void attention_paged_split_batch_kernel(
    PagedSplitBatch batch, int total_warps, const PagedKv* __restrict__ k_pool,
    const PagedKv* __restrict__ v_pool, int block_tokens, int heads,
    int kv_heads) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    __shared__ __align__(16) float
        stage[kPagedSplitWarpsPerBlock]
             [kPagedStageFloats<Values, Stages>];
    const int warp = threadIdx.x >> 5;
    const long long warp_id =
        static_cast<long long>(blockIdx.x) * kPagedSplitWarpsPerBlock + warp;
    if (warp_id >= total_warps) return;
    const int units = heads / HeadsPerWarp;
    int sequence = 0;
    int local = static_cast<int>(warp_id);
    int warps = units * batch.splits[0];
    while (local >= warps) {
        local -= warps;
        ++sequence;
        warps = units * batch.splits[sequence];
    }
    const int splits = batch.splits[sequence];
    const int group = local % units;
    const int split = local / units;
    const int head_base = group * HeadsPerWarp;
    const int kv_head = head_base / (heads / kv_heads);
    paged_attention_split_head<Values, HeadsPerWarp, Stages>(
        batch.q[sequence] + static_cast<std::size_t>(head_base) * kHeadDim,
        k_pool, v_pool, batch.block_table[sequence], block_tokens,
        batch.kv_len[sequence], heads, head_base, split, splits, kv_head,
        kv_heads, batch.partials[sequence], stage[warp]);
    chain_trigger();
}

// Mirrors the contiguous split-combine fold: splits are grouped into
// CombineWarps quarters (8 for splits <= 8, 32 otherwise, matching the
// contiguous launcher's warp counts), each quarter folds its chunk in split
// order relative to the overall max, then the quarters fold in warp order.
// Keeping the same arithmetic makes the paged result bitwise with the
// contiguous split path.
template <int Values, int CombineWarps, bool Gated>
__device__ __forceinline__ void paged_combine_final(
    const float* __restrict__ quarter_sum,
    const float* __restrict__ quarter_values, int head,
    float* __restrict__ out, const float* __restrict__ gate, int gate_stride,
    int8_t* __restrict__ q8, float* __restrict__ scales) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int dimension = static_cast<int>(threadIdx.x);
    if (dimension < kHeadDim) {
        float total = quarter_sum[0];
#pragma unroll
        for (int quarter = 1; quarter < CombineWarps; ++quarter) {
            total += quarter_sum[quarter];
        }
        const float inv_total = 1.0f / total;
        float value = quarter_values[dimension];
#pragma unroll
        for (int quarter = 1; quarter < CombineWarps; ++quarter) {
            value += quarter_values[quarter * kHeadDim + dimension];
        }
        const float raw = value * inv_total;
        if constexpr (!Gated) {
            out[head * kHeadDim + dimension] = raw;
        } else {
            const float result =
                raw * sigmoid_value(
                          gate[static_cast<std::size_t>(head) * gate_stride +
                               dimension]);
            const std::size_t index =
                static_cast<std::size_t>(head) * kHeadDim + dimension;
            out[index] = result;
            // Threads 0..kHeadDim-1 form full warps, one per q8 block.
            q8_store_block(result, q8, scales, index - lane);
        }
    }
}

template <int Values, int CombineWarps, bool Gated>
__device__ __forceinline__ void paged_combine_head(
    const float* __restrict__ partials, int head, int heads, int splits,
    float* __restrict__ out, const float* __restrict__ gate, int gate_stride,
    int8_t* __restrict__ q8, float* __restrict__ scales, float* quarter_max,
    float* quarter_sum, float* quarter_values) {
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const std::size_t stats_base =
        static_cast<std::size_t>(heads) * splits * kHeadDim;
    const std::size_t index = static_cast<std::size_t>(head) * splits;
    const float* stats = partials + stats_base + index * 2;
    const int chunk = (splits + CombineWarps - 1) / CombineWarps;
    const int begin = warp * chunk;
    const int end = begin + chunk < splits ? begin + chunk : splits;
    float local_max = -INFINITY;
    for (int split = begin; split < end; ++split) {
        local_max = fmaxf(local_max, stats[split * 2]);
    }
    if (lane == 0) quarter_max[warp] = local_max;
    __syncthreads();
    float overall_max = -INFINITY;
#pragma unroll
    for (int quarter = 0; quarter < CombineWarps; ++quarter) {
        overall_max = fmaxf(overall_max, quarter_max[quarter]);
    }
    float sum = 0.0f;
    float acc[Values] = {};
    for (int split = begin; split < end; ++split) {
        const float weight = exp2f(stats[split * 2] - overall_max);
        sum += stats[split * 2 + 1] * weight;
        float values[Values];
        paged_load_span<Values, false>(
            partials, lane, (index + split) * kHeadDim, values);
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            acc[i] += values[i] * weight;
        }
    }
    if (lane == 0) quarter_sum[warp] = sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        quarter_values[warp * kHeadDim + lane + 32 * i] = acc[i];
    }
    __syncthreads();
    paged_combine_final<Values, CombineWarps, Gated>(
        quarter_sum, quarter_values, head, out, gate, gate_stride, q8, scales);
}

// Per-sequence, per-head q8 workspace row pointers in the batch layout the
// fused epilogue fills: [sequence, head, head_dim] values and one scale per
// 32-value block. Null q8 returns null pointers, so ungated kernels can pass
// their arguments straight through.
template <int Values>
struct PagedQ8HeadPointers {
    int8_t* q8 = nullptr;
    float* scales = nullptr;
};

template <int Values>
__device__ __forceinline__ PagedQ8HeadPointers<Values> paged_q8_head_pointers(
    int8_t* q8, float* scales, int sequence, int head, int heads) {
    if (q8 == nullptr) return {};
    constexpr int kHeadDim = Values * 32;
    const std::size_t sequence_values =
        static_cast<std::size_t>(sequence) * heads * kHeadDim;
    return {q8 + sequence_values + static_cast<std::size_t>(head) * kHeadDim,
            scales + sequence_values / kQ8BlockValues +
                static_cast<std::size_t>(head) *
                    (kHeadDim / kQ8BlockValues)};
}

// Output, gate and q8 workspace targets for one (sequence, head) combine.
template <int Values>
struct PagedCombineTarget {
    float* out = nullptr;
    const float* gate = nullptr;
    int8_t* q8 = nullptr;
    float* scales = nullptr;
};

template <int Values, bool Gated>
__device__ __forceinline__ PagedCombineTarget<Values> paged_combine_target(
    const PagedSplitBatch& batch, int sequence, int head, int heads,
    int gate_stride, int8_t* q8, float* scales) {
    constexpr int kHeadDim = Values * 32;
    PagedCombineTarget<Values> target{};
    target.out =
        batch.out[sequence] + static_cast<std::size_t>(head) * kHeadDim;
    if constexpr (Gated) {
        target.gate = batch.gate[sequence] +
                      static_cast<std::size_t>(head) * gate_stride;
        const PagedQ8HeadPointers<Values> q8_pointers =
            paged_q8_head_pointers<Values>(q8, scales, sequence, head, heads);
        target.q8 = q8_pointers.q8;
        target.scales = q8_pointers.scales;
    }
    return target;
}

// Fused shallow paged split-KV decode: one block per (sequence, head) with
// kMaxWarps warps, where warp s computes split s over the same paged KV chunk
// and online-softmax order as attention_paged_split_batch. The split warp keeps
// its partial values and stats in registers across the overall-max barrier,
// scales them by the split weight, and writes the weighted values straight
// into the combine quarters; the block then runs paged_combine_final (and the
// optional gated q8 epilogue). That skips the global partials round trip, the
// shared partials staging copy and the second launch while keeping the same
// per-split weight and quarter fold arithmetic, so results stay bitwise with
// the two-kernel path. A head group of one matches the ungrouped split path;
// deeper split counts or grouped batches keep the two-kernel path.
template <int Values, bool Gated, int Stages>
__launch_bounds__(kMaxBlockThreads)
__global__ void attention_paged_split_combine_batch_kernel(
    PagedSplitBatch batch, const PagedKv* __restrict__ k_pool,
    const PagedKv* __restrict__ v_pool, int block_tokens, int heads,
    int kv_heads, int gate_stride, int8_t* __restrict__ q8,
    float* __restrict__ scales) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    constexpr int kWarps = kMaxWarps;
    // Dynamic shared storage holds max_splits warp tiles during the split
    // phase; after the first barrier the combine quarters reuse it.
    extern __shared__ __align__(16) float shared_storage[];
    float* quarter_max;
    if constexpr (kPagedPaired<Stages>) {
        quarter_max = shared_storage;
    } else {
        __shared__ float maxima[kWarps];
        quarter_max = maxima;
    }
    const int sequence = static_cast<int>(blockIdx.y);
    const int head = static_cast<int>(blockIdx.x);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int splits = batch.splits[sequence];
    float acc[1][Values] = {};
    float running_max[1] = {-INFINITY};
    float running_sum[1] = {0.0f};
    if (warp < splits) {
        const int kv_len = batch.kv_len[sequence];
        const int chunk = (kv_len + splits - 1) / splits;
        const int begin = warp * chunk < kv_len ? warp * chunk : kv_len;
        const int end = begin + chunk < kv_len ? begin + chunk : kv_len;
        const int kv_head = head / (heads / kv_heads);
        paged_attention_split_range<Values, 1, Stages>(
            batch.q[sequence] + static_cast<std::size_t>(head) * kHeadDim,
            k_pool, v_pool, batch.block_table[sequence], block_tokens, begin,
            end, kv_head, kv_heads,
            shared_storage + warp * kPagedStageFloats<Values, Stages>,
            acc, running_max, running_sum);
    }
    if constexpr (kPagedPaired<Stages>) __syncthreads();
    if (lane == 0) quarter_max[warp] = running_max[0];
    __syncthreads();
    float overall_max = -INFINITY;
#pragma unroll
    for (int quarter = 0; quarter < kWarps; ++quarter) {
        overall_max = fmaxf(overall_max, quarter_max[quarter]);
    }
    float sum = 0.0f;
    if (warp < splits) {
        const float weight = exp2f(running_max[0] - overall_max);
        sum += running_sum[0] * weight;
#pragma unroll
        for (int i = 0; i < Values; ++i) {
            const float value = acc[0][i];
            acc[0][i] = 0.0f;
            acc[0][i] += value * weight;
        }
    }
    // The split tile is no longer needed once the first barrier above has
    // completed, so the combine quarters share its storage.
    float* quarter_sum =
        kPagedPaired<Stages> ? quarter_max + kWarps : shared_storage;
    float* quarter_values = quarter_sum + kWarps;
    if (lane == 0) quarter_sum[warp] = sum;
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        quarter_values[warp * kHeadDim + lane + 32 * i] = acc[0][i];
    }
    __syncthreads();
    const PagedCombineTarget<Values> target =
        paged_combine_target<Values, Gated>(batch, sequence, head, heads,
                                            gate_stride, q8, scales);
    paged_combine_final<Values, kWarps, Gated>(
        quarter_sum, quarter_values, 0, target.out, target.gate, gate_stride,
        target.q8, target.scales);
    chain_trigger();
}

template <int Values, int CombineWarps, bool Gated>
__launch_bounds__(32 * CombineWarps)
__global__ void attention_paged_combine_batch_kernel(
    PagedSplitBatch batch, int heads, int gate_stride,
    int8_t* __restrict__ q8, float* __restrict__ scales) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    __shared__ float quarter_max[CombineWarps];
    __shared__ float quarter_sum[CombineWarps];
    __shared__ float quarter_values[CombineWarps * kHeadDim];
    const int sequence = static_cast<int>(blockIdx.y);
    const int head = static_cast<int>(blockIdx.x);
    const PagedQ8HeadPointers<Values> q8_pointers =
        paged_q8_head_pointers<Values>(q8, scales, sequence, 0, heads);
    paged_combine_head<Values, CombineWarps, Gated>(
        batch.partials[sequence], head, heads, batch.splits[sequence],
        batch.out[sequence], batch.gate[sequence], gate_stride,
        q8_pointers.q8, q8_pointers.scales, quarter_max, quarter_sum,
        quarter_values);
    chain_trigger();
}

// Grouping halves/thirds the split-decode warps while sharing each K/V load;
// keep at least 1024 grouped warps so H800 occupancy stays full. Measured at
// 2048-token depth (768 pair warps) grouping was ~0.6% slower; the 4096-token
// depth (1024 triple warps) gained ~2.5%.
constexpr long long kPagedSplitGroupMinWarps = 1024;

using PagedSplitBatchImpl = void (*)(PagedSplitBatch, int, const PagedKv*,
                                     const PagedKv*, int, int, int);

template <int Values, int HeadsPerWarp, int Stages = kPagedSplitStages>
void launch_paged_split_batch_impl(PagedSplitBatch batch, int total_warps,
                                   const PagedKv* k_pool, const PagedKv* v_pool,
                                   int block_tokens, int heads,
                                   int kv_heads) {
    const unsigned blocks = static_cast<unsigned>(
        (static_cast<long long>(total_warps) + kPagedSplitWarpsPerBlock - 1) /
        kPagedSplitWarpsPerBlock);
    const auto kernel =
        attention_paged_split_batch_kernel<Values, HeadsPerWarp, Stages>;
    launch_chain(true, dim3(32 * kPagedSplitWarpsPerBlock), kernel,
                 dim3(blocks), batch, total_warps, k_pool, v_pool, block_tokens,
                 heads, kv_heads);
}

template <int Values, int CombineWarps, bool Gated>
void launch_paged_combine_batch_impl(PagedSplitBatch batch, int batch_count,
                                     int heads, int gate_stride,
                                     int8_t* q8, float* scales) {
    launch_chain(true, dim3(32 * CombineWarps),
                 attention_paged_combine_batch_kernel<Values, CombineWarps,
                                                      Gated>,
                 dim3(static_cast<unsigned>(heads),
                      static_cast<unsigned>(batch_count)),
                 batch, heads, gate_stride, q8, scales);
}

// Deeper split counts use the contiguous split path's 32-warp combine block
// (one warp folds a chunk of splits in a 1024-thread block with a
// 32 * head_dim quarter buffer); shallow splits keep the 8-warp combine/fused
// block.
constexpr int kPagedDeepCombineWarps = 32;

template <int Values, int Stages>
void launch_paged_split_combine_batch_impl(
    PagedSplitBatch batch, int batch_count, const PagedKv* k_pool,
    const PagedKv* v_pool, int block_tokens, int heads, int kv_heads,
    int gate_stride, int8_t* q8, float* scales, int max_splits) {
    constexpr int kHeadDim = Values * 32;
    const std::size_t stage_floats =
        static_cast<std::size_t>(max_splits) *
        kPagedStageFloats<Values, Stages>;
    const std::size_t combine_floats =
        kMaxWarps * (kHeadDim + 1 + kPagedPaired<Stages>);
    const std::size_t shared_bytes =
        (stage_floats > combine_floats ? stage_floats : combine_floats) *
        sizeof(float);
    const auto kernel = q8 != nullptr
        ? attention_paged_split_combine_batch_kernel<Values, true, Stages>
        : attention_paged_split_combine_batch_kernel<Values, false, Stages>;
    launch_chain(true, dim3(kMaxBlockThreads), shared_bytes, kernel,
                 dim3(static_cast<unsigned>(heads),
                      static_cast<unsigned>(batch_count)),
                 batch, k_pool, v_pool, block_tokens, heads, kv_heads,
                 gate_stride, q8, scales);
}

// One dispatch point for the split-decode kernels: shallow ungrouped batches
// run the fused block-per-(sequence, head) kernel; deeper or grouped batches
// run the two-kernel split + combine pair. The block has kMaxWarps warps, so a
// shallow split count maps one warp per split.
template <int Values, int CombineWarps>
void launch_paged_combine_tier(PagedSplitBatch batch, int batch_count,
                               int heads, int gate_stride, int8_t* q8,
                               float* scales) {
    if (q8 != nullptr) {
        launch_paged_combine_batch_impl<Values, CombineWarps, true>(
            batch, batch_count, heads, gate_stride, q8, scales);
    } else {
        launch_paged_combine_batch_impl<Values, CombineWarps, false>(
            batch, batch_count, heads, gate_stride, q8, scales);
    }
}

template <int Values>
void launch_paged_split_decode(
    PagedSplitBatch batch, int batch_count, int total_warps,
    const PagedKv* k_pool, const PagedKv* v_pool, int block_tokens, int heads,
    int kv_heads, int heads_per_warp, int max_splits, int gate_stride,
    int8_t* q8, float* scales) {
    auto fused =
        launch_paged_split_combine_batch_impl<Values, kPagedSplitStages>;
    auto triple = launch_paged_split_batch_impl<Values, 3>;
    if constexpr (Values == 8) {
        if (batch_count == 1) {
            triple = launch_paged_split_batch_impl<Values, 3, kPagedPairStages>;
            if (max_splits == kMaxWarps) {
                fused = launch_paged_split_combine_batch_impl<
                    Values, kPagedFusedPairStages>;
            }
        }
    }
    if (max_splits <= kMaxWarps && heads_per_warp == 1) {
        fused(batch, batch_count, k_pool, v_pool, block_tokens, heads,
              kv_heads, gate_stride, q8, scales, max_splits);
        return;
    }
    const PagedSplitBatchImpl impls[3] = {
        launch_paged_split_batch_impl<Values, 1>,
        launch_paged_split_batch_impl<Values, 2>, triple};
    impls[heads_per_warp - 1](batch, total_warps, k_pool, v_pool, block_tokens,
                              heads, kv_heads);
    if (max_splits <= kMaxWarps) {
        launch_paged_combine_tier<Values, kMaxWarps>(
            batch, batch_count, heads, gate_stride, q8, scales);
    } else {
        launch_paged_combine_tier<Values, kPagedDeepCombineWarps>(
            batch, batch_count, heads, gate_stride, q8, scales);
    }
}

using PagedSplitDecodeLauncher = void (*)(
    PagedSplitBatch, int, int, const PagedKv*, const PagedKv*, int, int, int, int,
    int, int, int8_t*, float*);
constexpr PagedSplitDecodeLauncher kPagedSplitDecodeLaunchers[] = {
    launch_paged_split_decode<1>, launch_paged_split_decode<2>,
    launch_paged_split_decode<3>, launch_paged_split_decode<4>,
    launch_paged_split_decode<5>, launch_paged_split_decode<6>,
    launch_paged_split_decode<7>, launch_paged_split_decode<8>};

// One warp per (sequence, query row, head), one warp per block. Single
// sequence prefill and grouped decode share this kernel through descriptors.
// Each warp streams its keys in absolute order through its block's cp.async
// stage (paged_stream_key_pairs), resolving the physical block once per logical
// block, and runs the online softmax over them.
template <int Values, bool Wide>
__global__ void attention_paged_kernel(PagedAttentionBatch batch,
                                       int batch_count,
                                       const PagedKv* __restrict__ k_pool,
                                       const PagedKv* __restrict__ v_pool,
                                       int block_tokens, int heads,
                                       int kv_heads) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    __shared__ __align__(16) float
        stage[kPagedStageFloats<Values, kPagedPairStages>];
    const int sequence = static_cast<int>(blockIdx.y);
    if (sequence >= batch_count) return;
    const PagedSequence& desc = batch.sequences[sequence];
    const int warp = static_cast<int>(blockIdx.x);
    const int row = warp / heads;
    const int head = warp - row * heads;
    if (row >= desc.q_len) return;
    const int kv_head = head / (heads / kv_heads);
    const int position = desc.kv_len - desc.q_len + row;
    paged_attention_head<Values, Wide>(
        desc.q + (static_cast<std::size_t>(row) * heads + head) * kHeadDim,
        k_pool, v_pool, desc.block_table, block_tokens, kv_head, position,
        kv_heads, stage,
        desc.out + (static_cast<std::size_t>(row) * heads + head) * kHeadDim);
    chain_trigger();
}

using PagedLauncher = void (*)(PagedAttentionBatch, int, const PagedKv*,
                               const PagedKv*, int, int, int, int, int);

template <int Values, bool Wide>
void launch_paged_attention(PagedAttentionBatch batch, int batch_count,
                            const PagedKv* k_pool, const PagedKv* v_pool,
                            int block_tokens, int heads, int kv_heads,
                            int grid_x, int grid_y) {
    launch_chain(true, dim3(32), attention_paged_kernel<Values, Wide>,
                 dim3(grid_x, grid_y), batch, batch_count, k_pool, v_pool,
                 block_tokens, heads, kv_heads);
}

constexpr PagedLauncher kPagedLaunchers[] = {
    launch_paged_attention<1, false>, launch_paged_attention<2, false>,
    launch_paged_attention<3, false>, launch_paged_attention<4, false>,
    launch_paged_attention<5, false>, launch_paged_attention<6, false>,
    launch_paged_attention<7, false>, launch_paged_attention<8, false>,
};

struct PagedKvWrite {
    const int* block_table;
    int start_position;
    int rows;
    int source_row;
};

struct PagedKvWriteBatch {
    PagedKvWrite writes[kBatchKernelMax];
};

template <bool Vector, typename To, typename From>
__device__ __forceinline__ void copy_kv_pair(To* dst_k, To* dst_v,
                                             const From* src_k,
                                             const From* src_v, int kv_dim) {
    const int width = Vector ? kv_dim / 4 : kv_dim;
    for (int column = threadIdx.x; column < width; column += blockDim.x) {
        if constexpr (Vector) {
            store4(dst_k + 4 * column, load4(src_k + 4 * column));
            store4(dst_v + 4 * column, load4(src_v + 4 * column));
        } else {
            store1(dst_k + column, load1(src_k + column));
            store1(dst_v + column, load1(src_v + column));
        }
    }
}

__device__ __forceinline__ std::size_t paged_kv_offset(
    const int* block_table, int block_tokens, int position, int kv_dim) {
    const int logical = position / block_tokens;
    const int slot = position - logical * block_tokens;
    const int physical = block_table[logical];
    return (static_cast<std::size_t>(physical) * block_tokens + slot) * kv_dim;
}

template <bool Vector>
__device__ __forceinline__ void copy_paged_kv_row(
    const float* k_row, const float* v_row, PagedKv* k_pool, PagedKv* v_pool,
    const int* block_table, int block_tokens, int position, int kv_dim) {
    const std::size_t destination =
        paged_kv_offset(block_table, block_tokens, position, kv_dim);
    copy_kv_pair<Vector>(k_pool + destination, v_pool + destination, k_row,
                         v_row, kv_dim);
}

// One block per (sequence, row): blockIdx.y selects the sequence descriptor,
// blockIdx.x the row inside it. Single-sequence chunks and grouped decode rows
// share this kernel.
template <bool Vector>
__global__ void kv_append_paged_kernel(const float* __restrict__ k,
                                       const float* __restrict__ v,
                                       PagedKv* __restrict__ k_pool,
                                       PagedKv* __restrict__ v_pool,
                                       PagedKvWriteBatch batch,
                                       int block_tokens, int kv_dim) {
    chain_wait();
    const int sequence = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x);
    const PagedKvWrite& write = batch.writes[sequence];
    if (row >= write.rows) return;
    const int source_row = write.source_row + row;
    copy_paged_kv_row<Vector>(
        k + static_cast<std::size_t>(source_row) * kv_dim,
        v + static_cast<std::size_t>(source_row) * kv_dim, k_pool, v_pool,
        write.block_table, block_tokens, write.start_position + row, kv_dim);
    chain_trigger();
}

template <bool Vector>
__device__ __forceinline__ void gather_paged_kv_row(
    const PagedKv* k_pool, const PagedKv* v_pool, const int* block_table,
    int block_tokens, int position, int kv_dim, float* k_row, float* v_row) {
    const std::size_t source =
        paged_kv_offset(block_table, block_tokens, position, kv_dim);
    copy_kv_pair<Vector>(k_row, v_row, k_pool + source, v_pool + source, kv_dim);
}

template <bool Vector>
__global__ void kv_copy_paged_kernel(const PagedKv* __restrict__ src_k_pool,
                                     const PagedKv* __restrict__ src_v_pool,
                                     const int* __restrict__ src_block_table,
                                     int src_block_tokens,
                                     PagedKv* __restrict__ dst_k_pool,
                                     PagedKv* __restrict__ dst_v_pool,
                                     const int* __restrict__ dst_block_table,
                                     int dst_block_tokens, int start_position,
                                     int kv_dim) {
    chain_wait();
    const int row = start_position + static_cast<int>(blockIdx.x);
    const std::size_t source =
        paged_kv_offset(src_block_table, src_block_tokens, row, kv_dim);
    const std::size_t destination =
        paged_kv_offset(dst_block_table, dst_block_tokens, row, kv_dim);
    copy_kv_pair<Vector>(dst_k_pool + destination, dst_v_pool + destination,
                         src_k_pool + source, src_v_pool + source, kv_dim);
    chain_trigger();
}

template <bool Vector>
__global__ void kv_gather_paged_kernel(const PagedKv* __restrict__ k_pool,
                                       const PagedKv* __restrict__ v_pool,
                                       const int* __restrict__ block_table,
                                       int block_tokens, int start_position,
                                       int kv_dim, float* __restrict__ k_out,
                                       float* __restrict__ v_out) {
    chain_wait();
    const int row = static_cast<int>(blockIdx.x);
    gather_paged_kv_row<Vector>(
        k_pool, v_pool, block_table, block_tokens, start_position + row, kv_dim,
        k_out + static_cast<std::size_t>(row) * kv_dim,
        v_out + static_cast<std::size_t>(row) * kv_dim);
    chain_trigger();
}

bool paged_copy_aligned(const void* a, const void* b, const void* c,
                        const void* d, int kv_dim) {
    return kv_dim % 4 == 0 && pointer_aligned_16(a) && pointer_aligned_16(b) &&
           pointer_aligned_16(c) && pointer_aligned_16(d);
}

// The staged key walks copy 16-byte spans with cp.async, so the split decode
// and row-at-a-time entries require 16-byte aligned pools and report
// Unsupported otherwise, like the contiguous split kernels' cp.async staging.
bool paged_pools_aligned(const PagedKv* k_pool, const PagedKv* v_pool) {
    return pointer_aligned_16(k_pool) && pointer_aligned_16(v_pool);
}

Status launch_paged_append(const PagedKvWriteBatch& batch, int grid_rows,
                           int batch_count, const float* k, const float* v,
                           PagedKv* k_pool, PagedKv* v_pool, int block_tokens,
                           int kv_dim) {
    const bool aligned = paged_copy_aligned(k, v, k_pool, v_pool, kv_dim);
    const int width = aligned ? kv_dim / 4 : kv_dim;
    const int threads = warp_threads(width);
    const dim3 grid(static_cast<unsigned>(grid_rows),
                    static_cast<unsigned>(batch_count));
    if (aligned) {
        launch_chain(true, dim3(threads), kv_append_paged_kernel<true>, grid, k,
                     v, k_pool, v_pool, batch, block_tokens, kv_dim);
    } else {
        launch_chain(true, dim3(threads), kv_append_paged_kernel<false>, grid, k,
                     v, k_pool, v_pool, batch, block_tokens, kv_dim);
    }
    return finish_launch();
}

// Shared prefill constants. These mirror attention.cu's kPrefillRows,
// kPrefillSplitWarpsPerBlock and kPrefillWarpsPerBlock; the chunk boundary
// anchors to the same aligned eight-tile group so split results stay bitwise
// with the contiguous prefill split kernel.
constexpr int kPagedPrefillRows = 2;
constexpr int kPagedPrefillSplitTilesPerBlock = 8;
constexpr int kPagedPrefillWarpsPerBlock = 4;
constexpr int kPagedPrefillSplitWarpsPerBlock = 8;
constexpr int kPagedPrefillPairMinWarps = 512;
constexpr int paged_prefill_heads_per_warp(int heads, int kv_heads) {
    return (heads / kv_heads) % 2 == 0 ? 2 : 1;
}
constexpr long long paged_prefill_pair_warps(int q_len, int heads,
                                             int kv_heads) {
    const int heads_per_warp = paged_prefill_heads_per_warp(heads, kv_heads);
    return static_cast<long long>((q_len + kPagedPrefillRows - 1) /
                                  kPagedPrefillRows) *
           (heads / heads_per_warp);
}

// Unsplit paged prefill with a two-row query tile and GQA head grouping: each
// warp owns up to two consecutive rows and HeadsPerWarp adjacent q-heads of
// one kv_head, so every K/V load is reused by 2 * HeadsPerWarp states. The
// per-state arithmetic stays the contiguous path's exact key order and
// softmax_update, so the result is bitwise with contiguous attention.
template <int Values, int HeadsPerWarp, bool Wide>
__launch_bounds__(128, 4)
__global__ void attention_paged_prefill_kernel(
    const float* __restrict__ q, const PagedKv* __restrict__ k_pool,
    const PagedKv* __restrict__ v_pool, const int* __restrict__ block_table,
    int block_tokens, int q_len, int kv_len, int heads, int kv_heads,
    float* __restrict__ out) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long warp_id =
        static_cast<long long>(blockIdx.x) * kPagedPrefillWarpsPerBlock + warp;
    const int tiles = (q_len + kPagedPrefillRows - 1) / kPagedPrefillRows;
    const int groups = heads / HeadsPerWarp;
    if (warp_id >= static_cast<long long>(tiles) * groups) return;
    const int tile = static_cast<int>(warp_id / groups);
    const int group = static_cast<int>(warp_id % groups);
    const int first = tile * kPagedPrefillRows;
    const int rows = min(kPagedPrefillRows, q_len - first);
    const int h0 = group * HeadsPerWarp;
    int kv_head = 0;
    float q_values[HeadsPerWarp][2][Values];
    float acc[HeadsPerWarp][2][Values] = {};
    float running_max[HeadsPerWarp][2];
    float running_sum[HeadsPerWarp][2];
    paged_prefill_init_tile<Values, HeadsPerWarp, Wide>(
        q, heads, kv_heads, first, h0, rows, kv_head, q_values, acc,
        running_max, running_sum);
    const int base_keys = kv_len - q_len + first;
    const int last_keys = base_keys + rows;
    paged_prefill_range<Values, HeadsPerWarp, Wide, false>(
        q_values, k_pool, v_pool, block_table, block_tokens, 0, last_keys,
        kv_head, kv_heads, base_keys, rows, acc, running_max, running_sum);
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r >= rows) continue;
            const float inv_sum = 1.0f / running_sum[hh][r];
            paged_store_span<Values, Wide>(
                out, lane,
                (static_cast<std::size_t>(first + r) * heads + h0 + hh) *
                    kHeadDim,
                inv_sum, acc[hh][r]);
        }
    }
    chain_trigger();
}

// Prefill split-KV paged attention with the same two-row tile and GQA head
// grouping as the unsplit prefill kernel. Each warp owns one (tile, head
// group, split), writes per-row partials in the contiguous layout, and the
// combine below folds them in the contiguous order.
template <int Values, int HeadsPerWarp, bool Wide>
__launch_bounds__(256, 2)
__global__ void attention_paged_prefill_split_kernel(
    const float* __restrict__ q, const PagedKv* __restrict__ k_pool,
    const PagedKv* __restrict__ v_pool, const int* __restrict__ block_table,
    int block_tokens, int q_len, int kv_len, int heads, int kv_heads,
    int splits, float* __restrict__ partials) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long warp_id =
        static_cast<long long>(blockIdx.x) * kPagedPrefillSplitWarpsPerBlock +
        warp;
    const int tiles = (q_len + kPagedPrefillRows - 1) / kPagedPrefillRows;
    const int groups = heads / HeadsPerWarp;
    if (warp_id >= static_cast<long long>(tiles) * groups * splits) return;
    const int tile = static_cast<int>(warp_id % tiles);
    const long long unit = warp_id / tiles;
    const int group = static_cast<int>(unit % groups);
    const int split = static_cast<int>(unit / groups);
    const int first = tile * kPagedPrefillRows;
    const int rows = min(kPagedPrefillRows, q_len - first);
    const int h0 = group * HeadsPerWarp;
    int kv_head = 0;
    float q_values[HeadsPerWarp][2][Values];
    float acc[HeadsPerWarp][2][Values] = {};
    float running_max[HeadsPerWarp][2];
    float running_sum[HeadsPerWarp][2];
    paged_prefill_init_tile<Values, HeadsPerWarp, Wide>(
        q, heads, kv_heads, first, h0, rows, kv_head, q_values, acc,
        running_max, running_sum);
    const int base_keys = kv_len - q_len + first;
    const int last_keys = base_keys + rows;
    const int group_start =
        (tile / kPagedPrefillSplitTilesPerBlock) *
        kPagedPrefillSplitTilesPerBlock;
    const int group_last =
        min(tiles - 1, group_start + kPagedPrefillSplitTilesPerBlock - 1);
    const int group_first = group_last * kPagedPrefillRows;
    const int group_rows = min(kPagedPrefillRows, q_len - group_first);
    const int group_last_keys = kv_len - q_len + group_first + group_rows;
    const int chunk = (group_last_keys + splits - 1) / splits;
    const int begin = split * chunk;
    const int end = min(begin + chunk, last_keys);
    paged_prefill_range<Values, HeadsPerWarp, Wide, true>(
        q_values, k_pool, v_pool, block_table, block_tokens, begin, end,
        kv_head, kv_heads, base_keys, rows, acc, running_max, running_sum);
    const std::size_t stats_base =
        static_cast<std::size_t>(q_len) * heads * splits * kHeadDim;
#pragma unroll
    for (int hh = 0; hh < HeadsPerWarp; ++hh) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (r >= rows) continue;
            const int row = first + r;
            const std::size_t index =
                (static_cast<std::size_t>(row) * heads + h0 + hh) * splits +
                split;
            paged_store_span<Values, Wide>(partials, lane, index * kHeadDim,
                                           1.0f, acc[hh][r]);
            if (lane == 0) {
                float* stats = partials + stats_base + index * 2;
                stats[0] = running_max[hh][r];
                stats[1] = running_sum[hh][r];
            }
        }
    }
    chain_trigger();
}

template <int Values, bool Wide, bool Gated>
__global__ void attention_paged_prefill_combine_kernel(
    const float* __restrict__ partials, int q_len, int heads, int splits,
    float* __restrict__ out, const float* __restrict__ gate, int gate_stride,
    __half* __restrict__ tile) {
    chain_wait();
    constexpr int kHeadDim = Values * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long warp_id =
        static_cast<long long>(blockIdx.x) * kPagedPrefillWarpsPerBlock + warp;
    if (warp_id >= static_cast<long long>(q_len) * heads) return;
    const int head = static_cast<int>(warp_id % heads);
    const int row = static_cast<int>(warp_id / heads);
    const std::size_t index =
        (static_cast<std::size_t>(row) * heads + head) * splits;
    const std::size_t stats_base =
        static_cast<std::size_t>(q_len) * heads * splits * kHeadDim;
    const float* stats = partials + stats_base + index * 2;
    float overall_max = -INFINITY;
    for (int split = 0; split < splits; ++split) {
        overall_max = max(overall_max, stats[split * 2]);
    }
    float sum = 0.0f;
    float acc[Values] = {};
    for (int split = 0; split < splits; ++split) {
        const float weight = exp2f(stats[split * 2] - overall_max);
        sum += stats[split * 2 + 1] * weight;
        float values[Values];
        paged_load_span<Values, Wide>(
            partials, lane, (index + split) * kHeadDim, values);
#pragma unroll
        for (int i = 0; i < Values; ++i) acc[i] += values[i] * weight;
    }
    const float inv_sum = 1.0f / sum;
    const std::size_t flat_row =
        static_cast<std::size_t>(row) * heads + head;
    const std::size_t row_offset = flat_row * kHeadDim;
    if constexpr (!Gated) {
        paged_store_span<Values, Wide>(out, lane, row_offset, inv_sum, acc);
    } else {
        const float* gate_row =
            gate + flat_row * static_cast<std::size_t>(gate_stride);
        if constexpr (Wide) {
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
                max_abs =
                    fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 4, 8));
                max_abs =
                    fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 2, 8));
                max_abs =
                    fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, 1, 8));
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
    chain_trigger();
}

using PagedPrefillSplitLauncher = void (*)(
    const float*, const PagedKv*, const PagedKv*, const int*, int, int, int, int,
    int, int, float*, float*, const float*, int, void*);

template <int Values, int HeadsPerWarp, bool Wide>
void launch_paged_prefill_split_impl(
    const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int q_len, int kv_len,
    int heads, int kv_heads, int splits, float* partials, float* out,
    const float* gate, int gate_stride, void* tile) {
    const int tiles = (q_len + kPagedPrefillRows - 1) / kPagedPrefillRows;
    const int groups = heads / HeadsPerWarp;
    const long long warps =
        static_cast<long long>(tiles) * groups * splits;
    const unsigned split_blocks = static_cast<unsigned>(
        (warps + kPagedPrefillSplitWarpsPerBlock - 1) /
        kPagedPrefillSplitWarpsPerBlock);
    launch_chain(true, dim3(32 * kPagedPrefillSplitWarpsPerBlock),
                 attention_paged_prefill_split_kernel<Values, HeadsPerWarp,
                                                      Wide>,
                 dim3(split_blocks), q, k_pool, v_pool, block_table,
                 block_tokens, q_len, kv_len, heads, kv_heads, splits,
                 partials);
    const long long combine_warps = static_cast<long long>(q_len) * heads;
    const unsigned combine_blocks = static_cast<unsigned>(
        (combine_warps + kPagedPrefillWarpsPerBlock - 1) /
        kPagedPrefillWarpsPerBlock);
    if (gate != nullptr && tile != nullptr) {
        launch_chain(true, dim3(32 * kPagedPrefillWarpsPerBlock),
                     attention_paged_prefill_combine_kernel<Values, Wide, true>,
                     dim3(combine_blocks), partials, q_len, heads, splits, out,
                     gate, gate_stride, static_cast<__half*>(tile));
    } else {
        launch_chain(true, dim3(32 * kPagedPrefillWarpsPerBlock),
                     attention_paged_prefill_combine_kernel<Values, Wide,
                                                            false>,
                     dim3(combine_blocks), partials, q_len, heads, splits, out,
                     nullptr, 0, nullptr);
    }
}

template <int Values, int HeadsPerWarp>
void launch_paged_prefill_split_tier(
    const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int q_len, int kv_len,
    int heads, int kv_heads, int splits, float* partials, float* out,
    const float* gate, int gate_stride, void* tile) {
    if constexpr (Values % 4 == 0) {
        launch_paged_prefill_split_impl<Values, HeadsPerWarp, true>(
            q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
            kv_heads, splits, partials, out, gate, gate_stride, tile);
    } else {
        launch_paged_prefill_split_impl<Values, HeadsPerWarp, false>(
            q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
            kv_heads, splits, partials, out, gate, gate_stride, tile);
    }
}

template <int Values>
void launch_paged_prefill_split(
    const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int q_len, int kv_len,
    int heads, int kv_heads, int splits, float* partials, float* out,
    const float* gate, int gate_stride, void* tile) {
    if (paged_prefill_heads_per_warp(heads, kv_heads) == 2) {
        launch_paged_prefill_split_tier<Values, 2>(
            q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
            kv_heads, splits, partials, out, gate, gate_stride, tile);
    } else {
        launch_paged_prefill_split_tier<Values, 1>(
            q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
            kv_heads, splits, partials, out, gate, gate_stride, tile);
    }
}

constexpr PagedPrefillSplitLauncher kPagedPrefillSplitLaunchers[] = {
    launch_paged_prefill_split<1>, launch_paged_prefill_split<2>,
    launch_paged_prefill_split<3>, launch_paged_prefill_split<4>,
    launch_paged_prefill_split<5>, launch_paged_prefill_split<6>,
    launch_paged_prefill_split<7>, launch_paged_prefill_split<8>,
};

using PagedPrefillLauncher = void (*)(
    const float*, const PagedKv*, const PagedKv*, const int*, int, int, int, int,
    int, float*);

template <int Values, int HeadsPerWarp, bool Wide>
void launch_paged_prefill_impl(
    const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int q_len, int kv_len,
    int heads, int kv_heads, float* out) {
    const int tiles = (q_len + kPagedPrefillRows - 1) / kPagedPrefillRows;
    const int groups = heads / HeadsPerWarp;
    const long long warps = static_cast<long long>(tiles) * groups;
    const unsigned blocks = static_cast<unsigned>(
        (warps + kPagedPrefillWarpsPerBlock - 1) /
        kPagedPrefillWarpsPerBlock);
    launch_chain(true, dim3(32 * kPagedPrefillWarpsPerBlock),
                 attention_paged_prefill_kernel<Values, HeadsPerWarp, Wide>,
                 dim3(blocks), q, k_pool, v_pool, block_table, block_tokens,
                 q_len, kv_len, heads, kv_heads, out);
}

template <int Values, int HeadsPerWarp>
void launch_paged_prefill_tier(
    const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int q_len, int kv_len,
    int heads, int kv_heads, float* out) {
    if constexpr (Values % 4 == 0) {
        launch_paged_prefill_impl<Values, HeadsPerWarp, true>(
            q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
            kv_heads, out);
    } else {
        launch_paged_prefill_impl<Values, HeadsPerWarp, false>(
            q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
            kv_heads, out);
    }
}

template <int Values>
void launch_paged_prefill(
    const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int q_len, int kv_len,
    int heads, int kv_heads, float* out) {
    if (paged_prefill_heads_per_warp(heads, kv_heads) == 2) {
        launch_paged_prefill_tier<Values, 2>(
            q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
            kv_heads, out);
    } else {
        launch_paged_prefill_tier<Values, 1>(
            q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
            kv_heads, out);
    }
}

constexpr PagedPrefillLauncher kPagedPrefillLaunchers[] = {
    launch_paged_prefill<1>, launch_paged_prefill<2>,
    launch_paged_prefill<3>, launch_paged_prefill<4>,
    launch_paged_prefill<5>, launch_paged_prefill<6>,
    launch_paged_prefill<7>, launch_paged_prefill<8>,
};
}  // namespace

Status attention_paged_split(const float* q, const PagedKv* k_pool,
                             const PagedKv* v_pool, const int* block_table,
                             int block_tokens, int kv_len, int heads,
                             int kv_heads, int head_dim, int splits,
                             float* partials, float* out, const float* gate,
                             int gate_stride, std::uint64_t* generation) {
    const float* qs[1] = {q};
    const int* tables[1] = {block_table};
    float* partial_arrays[1] = {partials};
    float* outs[1] = {out};
    const int kv_lens[1] = {kv_len};
    const int split_counts[1] = {splits};
    const float* gates[1] = {gate};
    return attention_paged_split_batch(
        qs, k_pool, v_pool, tables, kv_lens, split_counts, block_tokens, 1,
        heads, kv_heads, head_dim, partial_arrays, outs,
        gate != nullptr ? gates : nullptr, gate_stride, generation);
}

Status attention_paged_split_batch(
    const float* const* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* const* block_tables, const int* kv_len, const int* splits,
    int block_tokens, int batch, int heads, int kv_heads, int head_dim,
    float* const* partials, float* const* out, const float* const* gates,
    int gate_stride, std::uint64_t* generation) {
    if (q == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_tables == nullptr || kv_len == nullptr || splits == nullptr ||
        partials == nullptr || out == nullptr || block_tokens <= 0 ||
        batch <= 0 || batch > kBatchKernelMax ||
        !valid_attention_gqa(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    const bool gated = gates != nullptr;
    if (gated != (generation != nullptr) ||
        (gated && gate_stride < head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kPagedSplitDecodeLaunchers)) {
        return Status::Unsupported;
    }
    PagedSplitBatch descriptors{};
    long long sum_splits = 0;
    int min_splits = 0;
    int max_splits = 0;
    for (int index = 0; index < batch; ++index) {
        if (q[index] == nullptr || block_tables[index] == nullptr ||
            partials[index] == nullptr || out[index] == nullptr ||
            kv_len[index] <= 0 || splits[index] <= 0) {
            return Status::Error;
        }
        descriptors.q[index] = q[index];
        descriptors.block_table[index] = block_tables[index];
        descriptors.partials[index] = partials[index];
        descriptors.out[index] = out[index];
        descriptors.kv_len[index] = kv_len[index];
        descriptors.splits[index] = splits[index];
        if (gated) {
            if (gates[index] == nullptr) return Status::Error;
            descriptors.gate[index] = gates[index];
        }
        sum_splits += splits[index];
        if (index == 0 || splits[index] < min_splits) {
            min_splits = splits[index];
        }
        if (splits[index] > max_splits) max_splits = splits[index];
    }
    if (!paged_pools_aligned(k_pool, v_pool)) return Status::Unsupported;
    const long long single_head_warps =
        static_cast<long long>(heads) * sum_splits;
    const int candidate = attention_split_heads_per_warp(
        heads, kv_heads, single_head_warps, min_splits);
    const long long grouped_warps =
        static_cast<long long>(heads / candidate) * sum_splits;
    const int heads_per_warp =
        grouped_warps >= kPagedSplitGroupMinWarps ? candidate : 1;
    const long long total_warps =
        static_cast<long long>(heads / heads_per_warp) * sum_splits;
    if (total_warps > 0x7fffffffLL) return Status::Error;
    int8_t* q8 = nullptr;
    float* scales = nullptr;
    if (gated) {
        if (!ensure_q8_workspace(static_cast<std::size_t>(batch) *
                                 static_cast<std::size_t>(heads) *
                                 static_cast<std::size_t>(head_dim))) {
            return Status::Error;
        }
        q8 = q8_workspace.values;
        scales = q8_workspace.scales;
    }
    kPagedSplitDecodeLaunchers[values - 1](
        descriptors, batch, static_cast<int>(total_warps), k_pool, v_pool,
        block_tokens, heads, kv_heads, heads_per_warp, max_splits,
        gate_stride, q8, scales);
    const Status status = finish_launch();
    if (status == Status::Ok && gated) *generation = advance_q8_generation();
    return status;
}

Status attention_paged_prefill_split(
    const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
    const int* block_table, int block_tokens, int q_len, int kv_len, int heads,
    int kv_heads, int head_dim, int splits, float* partials, float* out,
    const float* gate, int gate_stride, void* tile) {
    if (q == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_table == nullptr || partials == nullptr || out == nullptr ||
        block_tokens <= 0 || q_len <= 0 || kv_len < q_len || splits <= 0 ||
        !valid_attention_gqa(heads, kv_heads, head_dim)) {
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
    if (!supports_values(values, kPagedPrefillSplitLaunchers)) {
        return Status::Unsupported;
    }
    if (static_cast<long long>(q_len) * heads * splits > 0x7fffffffLL) {
        return Status::Error;
    }
    kPagedPrefillSplitLaunchers[values - 1](
        q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len, heads,
        kv_heads, splits, partials, out, gate, gate_stride, tile);
    return finish_launch();
}

Status attention_paged(const float* q, const PagedKv* k_pool, const PagedKv* v_pool,
                       const int* block_table, int block_tokens, int q_len,
                       int kv_len, int heads, int kv_heads, int head_dim,
                       float* out) {
    if (q == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_table == nullptr || out == nullptr || block_tokens <= 0 ||
        q_len <= 0 || kv_len < q_len ||
        !valid_attention_gqa(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kPagedLaunchers)) return Status::Unsupported;
    const long long warps = static_cast<long long>(q_len) * heads;
    if (warps > 0x7fffffffLL) return Status::Error;
    if (q_len > 1) {
        const long long paired_warps =
            paged_prefill_pair_warps(q_len, heads, kv_heads);
        if (paired_warps >= kPagedPrefillPairMinWarps) {
            kPagedPrefillLaunchers[values - 1](
                q, k_pool, v_pool, block_table, block_tokens, q_len, kv_len,
                heads, kv_heads, out);
            return finish_launch();
        }
    }
    if (!paged_pools_aligned(k_pool, v_pool)) return Status::Unsupported;
    PagedAttentionBatch batch{};
    batch.sequences[0] = {q, block_table, q_len, kv_len, out};
    const int grid_x = static_cast<int>(warps);
    if (q_len > 1 && values == 4) {
        launch_paged_attention<4, true>(batch, 1, k_pool, v_pool, block_tokens,
                                        heads, kv_heads, grid_x, 1);
    } else if (q_len > 1 && values == 8) {
        launch_paged_attention<8, true>(batch, 1, k_pool, v_pool, block_tokens,
                                        heads, kv_heads, grid_x, 1);
    } else {
        kPagedLaunchers[values - 1](batch, 1, k_pool, v_pool, block_tokens,
                                    heads, kv_heads, grid_x, 1);
    }
    return finish_launch();
}

Status attention_paged_batch(const float* const* q, const PagedKv* k_pool,
                             const PagedKv* v_pool,
                             const int* const* block_tables, const int* kv_len,
                             int block_tokens, int batch, int heads,
                             int kv_heads, int head_dim, float* const* out) {
    if (q == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_tables == nullptr || kv_len == nullptr || out == nullptr ||
        block_tokens <= 0 || batch <= 0 || batch > kBatchKernelMax ||
        !valid_attention_gqa(heads, kv_heads, head_dim)) {
        return Status::Error;
    }
    if (head_dim % 32 != 0) return Status::Unsupported;
    const int values = head_dim / 32;
    if (!supports_values(values, kPagedLaunchers)) return Status::Unsupported;
    PagedAttentionBatch descriptors{};
    for (int index = 0; index < batch; ++index) {
        if (q[index] == nullptr || block_tables[index] == nullptr ||
            out[index] == nullptr || kv_len[index] <= 0) {
            return Status::Error;
        }
        descriptors.sequences[index] = {q[index], block_tables[index], 1,
                                        kv_len[index], out[index]};
    }
    if (!paged_pools_aligned(k_pool, v_pool)) return Status::Unsupported;
    kPagedLaunchers[values - 1](descriptors, batch, k_pool, v_pool,
                                block_tokens, heads, kv_heads, heads, batch);
    return finish_launch();
}

Status attention_kv_append_paged(const float* k, const float* v, PagedKv* k_pool,
                                 PagedKv* v_pool, const int* block_table,
                                 int block_tokens, int start_position, int rows,
                                 int kv_dim) {
    if (k == nullptr || v == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_table == nullptr || block_tokens <= 0 || start_position < 0 ||
        rows <= 0 || kv_dim <= 0 ||
        static_cast<long long>(start_position) + rows > 0x7fffffffLL) {
        return Status::Error;
    }
    PagedKvWriteBatch batch{};
    batch.writes[0] = {block_table, start_position, rows, 0};
    return launch_paged_append(batch, rows, 1, k, v, k_pool, v_pool,
                               block_tokens, kv_dim);
}

Status attention_kv_append_paged_batch(const float* k, const float* v,
                                       PagedKv* k_pool, PagedKv* v_pool,
                                       const int* const* block_tables,
                                       int block_tokens, const int* positions,
                                       int batch, int kv_dim) {
    if (k == nullptr || v == nullptr || k_pool == nullptr || v_pool == nullptr ||
        block_tables == nullptr || positions == nullptr || block_tokens <= 0 ||
        batch <= 0 || batch > kBatchKernelMax || kv_dim <= 0) {
        return Status::Error;
    }
    PagedKvWriteBatch writes{};
    for (int index = 0; index < batch; ++index) {
        if (block_tables[index] == nullptr || positions[index] < 0) {
            return Status::Error;
        }
        writes.writes[index] = {block_tables[index], positions[index], 1,
                                index};
    }
    return launch_paged_append(writes, 1, batch, k, v, k_pool, v_pool,
                               block_tokens, kv_dim);
}

Status attention_paged_kv_copy(const PagedKv* src_k_pool, const PagedKv* src_v_pool,
                               const int* src_block_table, int src_block_tokens,
                               PagedKv* dst_k_pool, PagedKv* dst_v_pool,
                               const int* dst_block_table, int dst_block_tokens,
                               int start_position, int rows, int kv_dim) {
    if (src_k_pool == nullptr || src_v_pool == nullptr ||
        src_block_table == nullptr || dst_k_pool == nullptr ||
        dst_v_pool == nullptr || dst_block_table == nullptr ||
        src_block_tokens <= 0 || dst_block_tokens <= 0 || start_position < 0 ||
        rows <= 0 || kv_dim <= 0 ||
        static_cast<long long>(start_position) + rows > 0x7fffffffLL) {
        return Status::Error;
    }
    const bool aligned = paged_copy_aligned(src_k_pool, src_v_pool, dst_k_pool,
                                            dst_v_pool, kv_dim);
    const int width = aligned ? kv_dim / 4 : kv_dim;
    const int threads = warp_threads(width);
    const dim3 grid(static_cast<unsigned>(rows));
    if (aligned) {
        launch_chain(true, dim3(threads), kv_copy_paged_kernel<true>, grid,
                     src_k_pool, src_v_pool, src_block_table, src_block_tokens,
                     dst_k_pool, dst_v_pool, dst_block_table, dst_block_tokens,
                     start_position, kv_dim);
    } else {
        launch_chain(true, dim3(threads), kv_copy_paged_kernel<false>, grid,
                     src_k_pool, src_v_pool, src_block_table, src_block_tokens,
                     dst_k_pool, dst_v_pool, dst_block_table, dst_block_tokens,
                     start_position, kv_dim);
    }
    return finish_launch();
}

Status attention_kv_gather_paged(const PagedKv* k_pool, const PagedKv* v_pool,
                                 const int* block_table, int block_tokens,
                                 int start_position, int rows, int kv_dim,
                                 float* k_out, float* v_out) {
    if (k_pool == nullptr || v_pool == nullptr || block_table == nullptr ||
        k_out == nullptr || v_out == nullptr || block_tokens <= 0 ||
        start_position < 0 || rows <= 0 || kv_dim <= 0 ||
        static_cast<long long>(start_position) + rows > 0x7fffffffLL) {
        return Status::Error;
    }
    const bool aligned =
        paged_copy_aligned(k_pool, v_pool, k_out, v_out, kv_dim);
    const int width = aligned ? kv_dim / 4 : kv_dim;
    const int threads = warp_threads(width);
    if (aligned) {
        launch_chain(true, dim3(threads), kv_gather_paged_kernel<true>,
                     dim3(static_cast<unsigned>(rows)), k_pool, v_pool,
                     block_table, block_tokens, start_position, kv_dim,
                     k_out, v_out);
    } else {
        launch_chain(true, dim3(threads), kv_gather_paged_kernel<false>,
                     dim3(static_cast<unsigned>(rows)), k_pool, v_pool,
                     block_table, block_tokens, start_position, kv_dim,
                     k_out, v_out);
    }
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
