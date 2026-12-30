#include "gdn_step.h"

#include "batch_limits.h"
#include "launch.cuh"

#include <cuda_pipeline.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace instinct::kernel::cuda {
namespace {
// A block covers kColumns columns of one head; warp w owns key chunk w and the
// 32 lanes own the columns, so a warp's state access is one contiguous 128B
// span, k/q reads broadcast, and the two key-dim reductions cross the warps
// through shared memory.
constexpr int kChunks = 4;
constexpr int kColumns = 32;
constexpr int kBlockThreads = kChunks * kColumns;
static_assert(kColumns == 32, "a warp must cover the columns");
static_assert(kChunks == 4, "the shared reduction assumes four chunks");
static_assert(kBlockThreads == kChunks * 32, "block must be kChunks warps");
// Column groups one serial prefill block scans. A block is the unit that shares
// work between column groups: the chunk coefficients a_st = k_s.k_t and
// k_s.q_t are dots of two key/query rows, so every column of a head's value
// block computes the same value, and packing a head's whole value dimension
// into one block pays for them once instead of once per group. The group count
// is what the reduction is shared across, so it also sets the block width
// (kScanGroups * kChunks warps) and the blocks per head the launcher asks for.
// The batch scan keeps one group per block: its parallel axis is the sequence,
// not the column.
constexpr int kScanGroups = 2;
constexpr int kScanBlockThreads = kScanGroups * kBlockThreads;
static_assert(kScanBlockThreads == kScanGroups * kChunks * kColumns,
              "a scan block is kScanGroups groups of kChunks warps");
// Key-dim cells per lane kept across the delta-rule passes. The update needs
// the full dot product before it can rescale a cell, so the two passes are
// inherent; retaining the cells keeps the second pass off the state array.
// The cached path applies only when a lane's key slice is exactly
// kCachedCells wide; other key_dim keeps the two-pass loop.
constexpr int kCachedCells = 128 / kChunks;
static_assert(kCachedCells * kChunks >= 128, "cache must cover the 27B key_dim");
static_assert(kCachedCells == kColumns, "a staged row is one lane wide");
// One staged chunk: its four k rows, then four q rows, then four v rows, then
// one row holding the chunk's four gate and four beta scalars.
constexpr int kStageRows = 13;
constexpr int kStageQ = 4;
constexpr int kStageV = 8;
// The scalar row holds gate[0..3] then beta[0..3].
constexpr int kStageScalars = 12;

// One decayed delta-rule cell update; shared by the scan kernels so their
// arithmetic stays identical (batch-vs-single parity is bitwise).
__device__ __forceinline__ float delta_cell(float cell, float key, float decay,
                                            float scratch) {
    return cell * decay + key * scratch;
}

// Loads this lane's cells from the state array (the resident scan does this
// once, before its token loop).
__device__ __forceinline__ void load_state_cells(float (&cells)[kCachedCells],
                                                 const float* state,
                                                 int value_dim) {
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        cells[i] = state[static_cast<std::size_t>(i) * value_dim];
    }
}

// Non-resident cached pass 1: load the cells and accumulate the dot product on
// the fly, re-reading the key row in pass 2 instead of caching a 32-register key
// slice. Keeps the same i=0..kCachedCells accumulation order as load_cells.
__device__ __forceinline__ float load_cells_reload(
    float (&cells)[kCachedCells], const float* state, const float* key,
    int value_dim) {
    float partial = 0.0f;
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        cells[i] = state[static_cast<std::size_t>(i) * value_dim];
        partial += cells[i] * key[i];
    }
    return partial;
}

// Non-resident cached pass 2: re-read each key value, update and write back the
// cell at once, and accumulate the output with the same order as update_cells.
__device__ __forceinline__ float update_cells_reload(
    float (&cells)[kCachedCells], float* state, const float* key,
    const float* query, int value_dim, float decay, float scratch) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        const float cell = delta_cell(cells[i], key[i], decay, scratch);
        state[static_cast<std::size_t>(i) * value_dim] = cell;
        sum += cell * query[i];
    }
    return sum;
}

// Resident cached pass 1: load the key values and accumulate the dot product.
// The resident scan (serial prefill) keeps its cells in registers across tokens.
__device__ __forceinline__ float load_cells(float (&cells)[kCachedCells],
                                            float (&keys)[kCachedCells],
                                            const float* state, const float* key,
                                            int value_dim) {
    float partial = 0.0f;
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        keys[i] = key[i];
        partial += cells[i] * keys[i];
    }
    return partial;
}

// Resident cached pass 2: rescale each cell and accumulate the output. The
// resident scan keeps the cell for the next token and writes the whole slice
// once after its token loop.
__device__ __forceinline__ float update_cells(float (&cells)[kCachedCells],
                                              const float (&keys)[kCachedCells],
                                              float* state, const float* query,
                                              int value_dim, float decay,
                                              float scratch) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        const float cell = delta_cell(cells[i], keys[i], decay, scratch);
        cells[i] = cell;
        sum += cell * query[i];
    }
    return sum;
}

// Writes a resident scan's cells back after its token loop.
__device__ __forceinline__ void store_cells(const float (&cells)[kCachedCells],
                                            float* state, int value_dim) {
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        state[static_cast<std::size_t>(i) * value_dim] = cells[i];
    }
}

// Cross-warp reduction of the four key chunks. The add order matches the old
// 4-lane warp shuffle ((p0 + p2) + (p1 + p3)); batch-vs-single parity depends
// on this exact shape.
__device__ __forceinline__ float sum4(const float (&values)[kChunks][kColumns],
                                      int lane) {
    return (values[0][lane] + values[2][lane]) + (values[1][lane] + values[3][lane]);
}

// The C=2 chunked delta rule (WY form), for the resident cached path only: a
// pair of tokens is evaluated from the pair's carried state without waiting for
// its first token, so the two barrier pairs per token become one barrier pair
// per pair. With P_1 = d_0, P_2 = d_0 d_1 and v-hat_t = v_t / P_t:
//   a = k_0 . k_1;  b_t = beta_t (v-hat_t - S0^T k_t);  g_0 = b_0;
//   g_1 = b_1 - beta_1 a g_0;  out_t = (P_t / sqrt(K)) (S0^T q_t +
//   (k_0 . q_t) g_0 + [t = 1] (k_1 . q_1) g_1);
//   S_2 = P_2 (S0 + k_0 g_0^T + k_1 g_1^T).
// The eight block reductions share one barrier; the per-column substitution is
// closed form, so no solve is needed at C = 2. Every quantity is derived from
// the same per-cell sums the serial path uses, so the only difference is the
// floating-point association of the state advance. Four of the eight sums are
// the state-side dots S0^T k_t / S0^T q_t and belong to one column group; the
// other four are dots of two k/q rows, identical for every column, so the block
// computes them once (see kScanGroups).
__device__ __forceinline__ void scan_pairs(
    float (&cells)[kCachedCells], std::size_t row_base, const float* q,
    const float* k, const float* v, const float* gate,
    const float* beta, int tokens, int heads, int head, int key_head, int begin,
    int key_dim, int value_dim, int qk_stride, int v_stride, int out_stride,
    float* out, int group, int chunk, int column, int lane) {
    // Column-dependent sums, one slot per group: 0: S0^T k_0, 1: S0^T k_1,
    // 2: S0^T q_0, 3: S0^T q_1. The odd tail reuses slots 0 and 1 for its two
    // block reductions (S0^T k and the output sum).
    __shared__ float column_partials[4][kScanGroups][kChunks][kColumns];
    // Chunk coefficients, shared by the block: 0: k_0.k_1, 1: k_0.q_0,
    // 2: k_0.q_1, 3: k_1.q_1. They are dots of two key/query rows, so every
    // column of the block would compute the same value; group 0 publishes them
    // once and both groups read them back.
    __shared__ float coeff_partials[4][kChunks][kColumns];
    const float scale = 1.0f / sqrtf(static_cast<float>(key_dim));
    int t = 0;
    while (t + 1 < tokens) {
        const std::size_t row0 = row_base + static_cast<std::size_t>(t);
        const std::size_t row1 = row0 + 1;
        const std::size_t qk0 = row0 * static_cast<std::size_t>(qk_stride) +
                                static_cast<std::size_t>(key_head) * key_dim;
        const std::size_t qk1 = row1 * static_cast<std::size_t>(qk_stride) +
                                static_cast<std::size_t>(key_head) * key_dim;
        const std::size_t v0 = row0 * static_cast<std::size_t>(v_stride) +
                               static_cast<std::size_t>(head) * value_dim + column;
        const std::size_t v1 = row1 * static_cast<std::size_t>(v_stride) +
                               static_cast<std::size_t>(head) * value_dim + column;
        const float d0 = expf(gate[row0 * heads + head]);
        const float d1 = expf(gate[row1 * heads + head]);
        const float p1 = d0;
        const float p2 = d0 * d1;
        float column_sums[4];
        float coeff_sums[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            column_sums[r] = 0.0f;
            coeff_sums[r] = 0.0f;
        }
        // The group that publishes the coefficients also computes them; the
        // other group's lanes load the k/q rows only for their own column sums.
        if (group == 0) {
#pragma unroll
            for (int i = 0; i < kCachedCells; ++i) {
                const float k0 = k[qk0 + begin + i];
                const float k1 = k[qk1 + begin + i];
                const float q0 = q[qk0 + begin + i];
                const float q1 = q[qk1 + begin + i];
                column_sums[0] += cells[i] * k0;
                column_sums[1] += cells[i] * k1;
                column_sums[2] += cells[i] * q0;
                column_sums[3] += cells[i] * q1;
                coeff_sums[0] += k0 * k1;
                coeff_sums[1] += k0 * q0;
                coeff_sums[2] += k0 * q1;
                coeff_sums[3] += k1 * q1;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                coeff_partials[r][chunk][lane] = coeff_sums[r];
            }
        } else {
#pragma unroll
            for (int i = 0; i < kCachedCells; ++i) {
                const float k0 = k[qk0 + begin + i];
                const float k1 = k[qk1 + begin + i];
                column_sums[0] += cells[i] * k0;
                column_sums[1] += cells[i] * k1;
                column_sums[2] += cells[i] * q[qk0 + begin + i];
                column_sums[3] += cells[i] * q[qk1 + begin + i];
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            column_partials[r][group][chunk][lane] = column_sums[r];
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            column_sums[r] = sum4(column_partials[r][group], lane);
            coeff_sums[r] = sum4(coeff_partials[r], lane);
        }
        const float beta0 = beta[row0 * heads + head];
        const float beta1 = beta[row1 * heads + head];
        const float b0 = beta0 * (v[v0] / p1 - column_sums[0]);
        const float b1 = beta1 * (v[v1] / p2 - column_sums[1]);
        const float g0 = b0;
        const float g1 = b1 - beta1 * coeff_sums[0] * g0;
        out[row0 * out_stride + static_cast<std::size_t>(head) * value_dim +
            column] = (p1 * scale) * (column_sums[2] + coeff_sums[1] * g0);
        out[row1 * out_stride + static_cast<std::size_t>(head) * value_dim +
            column] = (p2 * scale) * (column_sums[3] + coeff_sums[2] * g0 +
                                      coeff_sums[3] * g1);
#pragma unroll
        for (int i = 0; i < kCachedCells; ++i) {
            const float k0 = k[qk0 + begin + i];
            const float k1 = k[qk1 + begin + i];
            cells[i] = p2 * (cells[i] + k0 * g0 + k1 * g1);
        }
        __syncthreads();
        t += 2;
    }
    if (t < tokens) {
        // Odd tail: one serial token, exactly the existing recurrence.
        const std::size_t row = row_base + static_cast<std::size_t>(t);
        const std::size_t qk = row * static_cast<std::size_t>(qk_stride) +
                               static_cast<std::size_t>(key_head) * key_dim;
        const float decay = expf(gate[row * heads + head]);
        const float update = beta[row * heads + head];
        float partial = 0.0f;
#pragma unroll
        for (int i = 0; i < kCachedCells; ++i) {
            partial += cells[i] * k[qk + begin + i];
        }
        column_partials[0][group][chunk][lane] = partial;
        __syncthreads();
        const float scratch =
            (v[row * static_cast<std::size_t>(v_stride) +
               static_cast<std::size_t>(head) * value_dim + column] -
             decay * sum4(column_partials[0][group], lane)) *
            update;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kCachedCells; ++i) {
            cells[i] = delta_cell(cells[i], k[qk + begin + i], decay, scratch);
            sum += cells[i] * q[qk + begin + i];
        }
        column_partials[1][group][chunk][lane] = sum;
        __syncthreads();
        if (chunk == 0) {
            out[row * out_stride + static_cast<std::size_t>(head) * value_dim +
                column] = sum4(column_partials[1][group], lane) * scale;
        }
    }
}

// Stages one chunk's k/q/v slice (four k rows, four q rows then four v rows,
// kCachedCells floats each) and the chunk's four gate and four beta scalars into
// this warp's private slot with cp.async. The k/q rows are read in full by every
// lane of the warp, so their copies are warp-uniform: one 128B copy per row, four
// bytes per lane; the v rows are read one column per lane, which is the same
// 4-byte copy. The gate/beta scalars are also read by every lane, so lanes 0-3
// copy the four gate values and lanes 4-7 the four beta values into the first
// eight columns of the scalar row. The rows are `qk_stride`/`v_stride`/`heads`
// apart rather than contiguous, and 4-byte copies keep every source address valid
// for any stride; the copies hold no registers, which is what keeps the occupancy
// floor where the in-register prefetch would not.
__device__ __forceinline__ void stage_chunk_async(
    float* slot, const float* q, const float* k, const float* v,
    const float* gate, const float* beta, std::size_t chunk_base,
    std::size_t v_base, std::size_t g_base, int heads, int qk_stride,
    int v_stride, int lane) {
#pragma unroll
    for (int row = 0; row < 4; ++row) {
        const std::size_t offset =
            chunk_base + static_cast<std::size_t>(row) * qk_stride + lane;
        __pipeline_memcpy_async(slot + row * kColumns + lane, k + offset,
                                sizeof(float));
        __pipeline_memcpy_async(slot + (kStageQ + row) * kColumns + lane, q + offset,
                                sizeof(float));
        __pipeline_memcpy_async(
            slot + (kStageV + row) * kColumns + lane,
            v + v_base + static_cast<std::size_t>(row) * v_stride + lane,
            sizeof(float));
    }
    if (lane < 8) {
        const float* const source = lane < 4 ? gate : beta;
        __pipeline_memcpy_async(
            slot + kStageScalars * kColumns + lane,
            source + g_base + static_cast<std::size_t>(lane & 3) * heads,
            sizeof(float));
    }
}

// The C=4 chunked delta rule, the resident cached path's outer step: a quad of
// tokens is evaluated from the quad's carried state, so the block reduction runs
// once per quad instead of once per token. With P_t = d_0 ... d_t (the cumulative
// decay) and v-hat_t = v_t / P_t the normalised state obeys the decay-free delta
// rule, so the quad solves one 4x4 unit-lower-triangular system in closed form:
//   b_t = beta_t (v-hat_t - S0^T k_t);  g_0 = b_0;
//   g_1 = b_1 - beta_1 a_01 g_0;
//   g_2 = b_2 - beta_2 (a_02 g_0 + a_12 g_1);
//   g_3 = b_3 - beta_3 (a_03 g_0 + a_13 g_1 + a_23 g_2);
// with a_st = k_s . k_t, and then
//   out_t = (P_t / sqrt(K)) (S0^T q_t + sum_{s<=t} (k_s . q_t) g_s),
//   S_4   = P_3 (S0 + sum_t k_t g_t^T).
// Folding q_t into the running cell value c_i = S0_i + sum_{s<=t} k_s,i g_s gives
// out_t = (P_t / sqrt(K)) sum_i q_t,i c_i, so one per-cell pass produces the four
// outputs and the new state together: ten reductions (the four S0^T k_t and the
// six a_st) before it, four per-chunk output sums after it, and two barriers per
// quad where C = 2 needed four. All arithmetic is derived from the same per-cell
// sums as the serial path; only the association of the state advance differs.
// Six of the ten are dots of two key rows, so they are the same for every column
// of the block: the block's publishing group computes them once and every column
// group reads them back (see kScanGroups).
// Returns the number of tokens consumed (a multiple of four) so the caller hands
// a 2/3-token remainder to scan_pairs and its serial tail.
__device__ __forceinline__ int scan_quads(
    float (&cells)[kCachedCells], std::size_t row_base, const float* q,
    const float* k, const float* v, const float* gate,
    const float* beta, int tokens, int heads, int head, int key_head, int begin,
    int key_dim, int value_dim, int qk_stride, int v_stride, int out_stride,
    float* out, int group, int chunk, int column, int lane) {
    // Column-dependent sums, one slot per group: index 0..3: S0^T k_t.
    __shared__ float column_partials[4][kScanGroups][kChunks][kColumns];
    // Chunk coefficients, shared by the block: index 0..5: a_01, a_02, a_03,
    // a_12, a_13, a_23. Each is a dot of two key rows, so every column of the
    // block would compute the same value; group 0 publishes them once and both
    // groups read them back through the same barrier.
    __shared__ float coeff_partials[6][kChunks][kColumns];
    // index 0..3: the per-chunk part of S_t^T q_t, one slot per group.
    __shared__ float outputs[4][kScanGroups][kChunks][kColumns];
    // Warp-private double buffer: both passes read the same warp-uniform k/q rows
    // and gate/beta scalars and each lane's own v column, so staging the next
    // chunk while this one is consumed takes their latency off the critical path.
    __shared__ float staged[kScanGroups][kChunks][2][kStageRows][kColumns];
    const float scale = 1.0f / sqrtf(static_cast<float>(key_dim));
    if (tokens < 4) return 0;
    // First key cell of the first chunk; a chunk's first row is `qk_stride` per
    // token beyond it, and its v rows are `v_stride` apart. The staged v copy
    // adds the lane's own column back, so its base is the lane-independent one.
    const std::size_t first = row_base * static_cast<std::size_t>(qk_stride) +
                              static_cast<std::size_t>(key_head) * key_dim + begin;
    const int value_column = column - lane;
    const std::size_t v_first = row_base * static_cast<std::size_t>(v_stride) +
                                static_cast<std::size_t>(head) * value_dim +
                                static_cast<std::size_t>(value_column);
    // Gate/beta are one scalar per (token, head), `heads` apart; this is the
    // first token's scalar.
    const std::size_t g_first = row_base * static_cast<std::size_t>(heads) + head;
    int t = 0;
    stage_chunk_async(staged[group][chunk][0][0], q, k, v, gate, beta, first,
                      v_first, g_first, heads, qk_stride, v_stride, lane);
    __pipeline_commit();
    while (t + 4 <= tokens) {
        const std::size_t row = row_base + static_cast<std::size_t>(t);
        const int slot = (t >> 2) & 1;
        // The next chunk lands in the slot two chunks behind, which every lane
        // has already read; the commit is unconditional so each chunk adds
        // exactly one group, and allowing one group in flight therefore
        // completes this chunk's copies and not the next chunk's.
        if (t + 8 <= tokens) {
            stage_chunk_async(
                staged[group][chunk][slot ^ 1][0], q, k, v, gate, beta,
                first + static_cast<std::size_t>(t + 4) * qk_stride,
                v_first + static_cast<std::size_t>(t + 4) * v_stride,
                g_first + static_cast<std::size_t>(t + 4) * heads, heads,
                qk_stride, v_stride, lane);
        }
        __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncwarp();
        const float* const tile = staged[group][chunk][slot][0];
        // The chunk's four gate and four beta scalars were staged with the k/q/v
        // rows, so the quad reads them from this slot instead of the global loads
        // whose latency the sums loop cannot hide past the barrier.
        const float* const scalars = tile + kStageScalars * kColumns;
        const float d0 = expf(scalars[0]);
        const float d1 = expf(scalars[1]);
        const float d2 = expf(scalars[2]);
        const float d3 = expf(scalars[3]);
        const float p1 = d0;
        const float p2 = p1 * d1;
        const float p3 = p2 * d2;
        const float p4 = p3 * d3;
        float column_sums[4];
        float coeff_sums[6];
#pragma unroll
        for (int r = 0; r < 4; ++r) column_sums[r] = 0.0f;
#pragma unroll
        for (int r = 0; r < 6; ++r) coeff_sums[r] = 0.0f;
        // Only the publishing group's lanes carry the coefficient FMAs; the other
        // group's lanes are one barrier behind, feeding their own column sums.
        if (group == 0) {
#pragma unroll
            for (int i = 0; i < kCachedCells; ++i) {
                const float k0 = tile[i];
                const float k1 = tile[kColumns + i];
                const float k2 = tile[2 * kColumns + i];
                const float k3 = tile[3 * kColumns + i];
                column_sums[0] += cells[i] * k0;
                column_sums[1] += cells[i] * k1;
                column_sums[2] += cells[i] * k2;
                column_sums[3] += cells[i] * k3;
                coeff_sums[0] += k0 * k1;
                coeff_sums[1] += k0 * k2;
                coeff_sums[2] += k0 * k3;
                coeff_sums[3] += k1 * k2;
                coeff_sums[4] += k1 * k3;
                coeff_sums[5] += k2 * k3;
            }
#pragma unroll
            for (int r = 0; r < 6; ++r) {
                coeff_partials[r][chunk][lane] = coeff_sums[r];
            }
        } else {
#pragma unroll
            for (int i = 0; i < kCachedCells; ++i) {
                const float k0 = tile[i];
                const float k1 = tile[kColumns + i];
                const float k2 = tile[2 * kColumns + i];
                const float k3 = tile[3 * kColumns + i];
                column_sums[0] += cells[i] * k0;
                column_sums[1] += cells[i] * k1;
                column_sums[2] += cells[i] * k2;
                column_sums[3] += cells[i] * k3;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            column_partials[r][group][chunk][lane] = column_sums[r];
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            column_sums[r] = sum4(column_partials[r][group], lane);
        }
#pragma unroll
        for (int r = 0; r < 6; ++r) coeff_sums[r] = sum4(coeff_partials[r], lane);
        const float beta0 = scalars[4];
        const float beta1 = scalars[5];
        const float beta2 = scalars[6];
        const float beta3 = scalars[7];
        const float* const vtile = tile + kStageV * kColumns;
        const float b0 = beta0 * (vtile[lane] / p1 - column_sums[0]);
        const float b1 = beta1 * (vtile[kColumns + lane] / p2 - column_sums[1]);
        const float b2 =
            beta2 * (vtile[2 * kColumns + lane] / p3 - column_sums[2]);
        const float b3 =
            beta3 * (vtile[3 * kColumns + lane] / p4 - column_sums[3]);
        const float g0 = b0;
        const float g1 = b1 - beta1 * coeff_sums[0] * g0;
        const float g2 = b2 - beta2 * (coeff_sums[1] * g0 + coeff_sums[3] * g1);
        const float g3 = b3 - beta3 * (coeff_sums[2] * g0 + coeff_sums[4] * g1 +
                                       coeff_sums[5] * g2);
        float out0 = 0.0f;
        float out1 = 0.0f;
        float out2 = 0.0f;
        float out3 = 0.0f;
#pragma unroll
        for (int i = 0; i < kCachedCells; ++i) {
            float cell = cells[i];
            cell += tile[i] * g0;
            out0 += tile[kStageQ * kColumns + i] * cell;
            cell += tile[kColumns + i] * g1;
            out1 += tile[(kStageQ + 1) * kColumns + i] * cell;
            cell += tile[2 * kColumns + i] * g2;
            out2 += tile[(kStageQ + 2) * kColumns + i] * cell;
            cell += tile[3 * kColumns + i] * g3;
            out3 += tile[(kStageQ + 3) * kColumns + i] * cell;
            cells[i] = p4 * cell;
        }
        outputs[0][group][chunk][lane] = out0;
        outputs[1][group][chunk][lane] = out1;
        outputs[2][group][chunk][lane] = out2;
        outputs[3][group][chunk][lane] = out3;
        __syncthreads();
        float* const out_row = out + row * static_cast<std::size_t>(out_stride) +
                               static_cast<std::size_t>(head) * value_dim + column;
        out_row[0] = (p1 * scale) * sum4(outputs[0][group], lane);
        out_row[out_stride] = (p2 * scale) * sum4(outputs[1][group], lane);
        out_row[2 * out_stride] = (p3 * scale) * sum4(outputs[2][group], lane);
        out_row[3 * out_stride] = (p4 * scale) * sum4(outputs[3][group], lane);
        __syncthreads();
        t += 4;
    }
    // The last chunk's commit is the empty group; draining it leaves no copy
    // outstanding for the pair/tail path that follows.
    __pipeline_wait_prior(0);
    return t;
}

// Delta-rule scan for one head's 32-column block over `tokens` positions;
// `row_base` is the first token's index in q/k/v/gate/beta/out (a serial scan
// passes 0, a batch sequence passes its row offset). Shared by the serial and
// batch kernels so their arithmetic cannot drift: batch-vs-single is bitwise.
// `kResident` keeps the cells in registers across tokens (a serial prefill
// chunk owns its state slice for the whole launch); a batch sequence scans one
// token, so it writes each cell back at once. `kGroups` is the number of
// 32-column groups the block carries: the serial prefill block packs
// kScanGroups of them so the chunk coefficients are shared, the batch block one.
// `full_block` says whether every column of every group is inside value_dim,
// which is what lets both groups of a block choose one code path: they share
// every __syncthreads, so a block that runs off the end of value_dim keeps the
// serial fallback for all of its lanes. `kChunked` is false for the one-token
// serial decode kernel: the quad/pair helpers are then not instantiated, so
// their static shared arrays (26.6 KB + 6 KB) do not count against the block's
// shared footprint and the 2 KB partials/sums are all the block carries.
template <bool kResident, int kGroups, bool kChunked = true>
__device__ __forceinline__ void scan_head(
    float* state, std::size_t row_base, const float* q, const float* k,
    const float* v, const float* gate, const float* beta, int tokens, int heads,
    int head, int key_head, int key_dim, int value_dim, int qk_stride,
    int v_stride, int out_stride, float* out, int column, int chunk, int group,
    int lane, bool valid, bool full_block) {
    float* column_state =
        state + static_cast<std::size_t>(head) * key_dim * value_dim +
        (valid ? column : 0);
    const int chunk_size = (key_dim + kChunks - 1) / kChunks;
    const int begin = chunk * chunk_size;
    const int end = min(begin + chunk_size, key_dim);
    const bool cached = valid && full_block && end - begin == kCachedCells;
    float* const state_begin =
        column_state + static_cast<std::size_t>(begin) * value_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(key_dim));
    float cells[kCachedCells];
    float keys[kResident ? kCachedCells : 1];
    if constexpr (kResident) {
        if (cached) load_state_cells(cells, state_begin, value_dim);
    }
    if constexpr (kResident && kChunked) {
        if (cached && tokens > 1) {
            const int quads = scan_quads(cells, row_base, q, k, v, gate, beta,
                                         tokens, heads, head, key_head, begin,
                                         key_dim, value_dim, qk_stride, v_stride,
                                         out_stride, out, group, chunk, column,
                                         lane);
            if (const int rest = tokens - quads; rest > 0) {
                scan_pairs(cells, row_base + static_cast<std::size_t>(quads), q, k,
                           v, gate, beta, rest, heads, head, key_head, begin,
                           key_dim, value_dim, qk_stride, v_stride, out_stride,
                           out, group, chunk, column, lane);
            }
            store_cells(cells, state_begin, value_dim);
            return;
        }
    }
    __shared__ float partials[kGroups][kChunks][kColumns];
    __shared__ float sums[kGroups][kChunks][kColumns];
    for (int t = 0; t < tokens; ++t) {
        const std::size_t row = row_base + static_cast<std::size_t>(t);
        const std::size_t head_offset = row * heads + head;
        const float decay = expf(gate[head_offset]);
        const float update = beta[head_offset];
        const std::size_t qk_offset =
            row * qk_stride + static_cast<std::size_t>(key_head) * key_dim;
        const float* q_head = q + qk_offset;
        const float* k_head = k + qk_offset;
        float partial = 0.0f;
        if (cached) {
            if constexpr (kResident) {
                partial = load_cells(cells, keys, state_begin, k_head + begin,
                                     value_dim);
            } else {
                partial = load_cells_reload(cells, state_begin, k_head + begin,
                                            value_dim);
            }
        } else if (valid) {
            for (int i = begin; i < end; ++i) {
                partial += column_state[static_cast<std::size_t>(i) * value_dim] *
                           k_head[i];
            }
        }
        partials[group][chunk][lane] = partial;
        __syncthreads();
        float scratch = 0.0f;
        if (valid) {
            scratch = (v[row * v_stride +
                         static_cast<std::size_t>(head) * value_dim + column] -
                       decay * sum4(partials[group], lane)) *
                      update;
        }
        float sum = 0.0f;
        if (cached) {
            if constexpr (kResident) {
                sum = update_cells(cells, keys, state_begin, q_head + begin,
                                   value_dim, decay, scratch);
            } else {
                sum = update_cells_reload(cells, state_begin, k_head + begin,
                                          q_head + begin, value_dim, decay,
                                          scratch);
            }
        } else if (valid) {
            for (int i = begin; i < end; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * value_dim;
                const float cell =
                    delta_cell(column_state[index], k_head[i], decay, scratch);
                column_state[index] = cell;
                sum += cell * q_head[i];
            }
        }
        sums[group][chunk][lane] = sum;
        __syncthreads();
        if (chunk == 0 && valid) {
            out[row * out_stride + static_cast<std::size_t>(head) * value_dim +
                column] = sum4(sums[group], lane) * scale;
        }
    }
    if constexpr (kResident) {
        if (cached) store_cells(cells, state_begin, value_dim);
    }
}

// One block per head: the block carries kScanGroups adjacent 32-column groups of
// its head's value dimension, so the chunk coefficients are computed once for the
// whole value block. A serial scan owns its state slice for the whole launch, so
// it keeps the cells resident across tokens. The one-token decode launch runs
// the kChunked=false instantiation, whose only shared memory is the two 2 KB
// reduction arrays: the quad/pair helpers' arrays are not emitted, so the
// 64-block grid fits one 46-SM wave at two blocks/SM instead of 1.39 waves at
// one. Its arithmetic is the same per-cell order, so the outputs stay bitwise.
template <bool kChunked>
__global__ void gdn_scan_kernel(float* __restrict__ state,
                                const float* __restrict__ q,
                                const float* __restrict__ k,
                                const float* __restrict__ v,
                                const float* __restrict__ gate,
                                const float* __restrict__ beta, int tokens,
                                int heads, int key_heads, int key_dim, int value_dim,
                                int qk_stride, int v_stride, int out_stride,
                                float* __restrict__ out) {
    chain_wait();
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int group = static_cast<int>(threadIdx.x) / kBlockThreads;
    const int column =
        (static_cast<int>(blockIdx.x) * kScanGroups + group) * kColumns + lane;
    // Both groups of the block share every barrier, so the block takes one code
    // path: a block whose column range runs past value_dim keeps the serial
    // fallback instead of splitting cached and uncached lanes across a barrier.
    const bool full_block =
        (static_cast<int>(blockIdx.x) + 1) * kScanGroups * kColumns <= value_dim;
    scan_head<true, kScanGroups, kChunked>(
        state, 0, q, k, v, gate, beta, tokens, heads,
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.y) % key_heads,
        key_dim, value_dim, qk_stride, v_stride, out_stride, out, column,
        (static_cast<int>(threadIdx.x) >> 5) & (kChunks - 1), group, lane,
        column < value_dim, full_block);
    chain_trigger();
}

struct StatePointers {
    float* state[kBatchKernelMax];
};

// One block per (head, 32-column group, sequence); the launch bound keeps a
// later register bump from silently dropping four CTAs per SM to three.
__global__ void __launch_bounds__(kBlockThreads, 4) gdn_scan_batch_kernel(
    const __grid_constant__ StatePointers states, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gate, const float* __restrict__ beta, int tokens,
    int heads, int key_heads, int key_dim, int value_dim, int qk_stride,
    int v_stride, int out_stride, float* __restrict__ out) {
    chain_wait();
    const int sequence = static_cast<int>(blockIdx.z);
    const int column = static_cast<int>(blockIdx.x) * kColumns +
                       (static_cast<int>(threadIdx.x) & 31);
    scan_head<false, 1>(states.state[sequence],
                     static_cast<std::size_t>(sequence) * tokens, q, k, v, gate, beta,
              tokens, heads, static_cast<int>(blockIdx.y),
              static_cast<int>(blockIdx.y) % key_heads, key_dim, value_dim,
              qk_stride, v_stride, out_stride, out, column,
              static_cast<int>(threadIdx.x) >> 5, 0,
              static_cast<int>(threadIdx.x) & 31, column < value_dim,
              column < value_dim);
    chain_trigger();
}

// Deployed batched decode shape (one token, 48 heads, 16 key heads, 128x128
// state, qk/v strides 10240, out stride 6144): literal dimensions let the
// stride multiplies in the unrolled scan loops constant-fold while the
// arithmetic order matches the generic batch kernel. The fixed (4,48,batch)
// grid covers columns 0..127 of the 128-wide key/value dims, so the valid and
// full-block guards fold to true, and eight 128-thread blocks fit per SM at
// the 64-register bound.
__global__ void __launch_bounds__(kBlockThreads, 8) gdn_scan_static_kernel(
    const __grid_constant__ StatePointers states, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ out) {
    chain_wait();
    const int sequence = static_cast<int>(blockIdx.z);
    const int column = static_cast<int>(blockIdx.x) * kColumns +
                       (static_cast<int>(threadIdx.x) & 31);
    scan_head<false, 1>(
        states.state[sequence], static_cast<std::size_t>(sequence), q, k, v,
        gate, beta, 1, 48, static_cast<int>(blockIdx.y),
        static_cast<int>(blockIdx.y) % 16, 128, 128, 10240, 10240, 6144, out,
        column, static_cast<int>(threadIdx.x) >> 5, 0,
        static_cast<int>(threadIdx.x) & 31, true, true);
    chain_trigger();
}
}  // namespace

Status gdn_step(float* state, const float* q, const float* k, const float* v,
                const float* gate, const float* beta, int heads, int key_heads,
                int key_dim, int value_dim, float* out) {
    return gdn_scan(state, q, k, v, gate, beta, 1, heads, key_heads, key_dim,
                    value_dim, key_heads * key_dim, heads * value_dim,
                    heads * value_dim, out);
}

Status gdn_scan(float* state, const float* q, const float* k, const float* v,
                const float* gate, const float* beta, int tokens, int heads,
                int key_heads, int key_dim, int value_dim, int qk_stride,
                int v_stride, int out_stride, float* out) {
    if (state == nullptr || q == nullptr || k == nullptr || v == nullptr ||
        gate == nullptr || beta == nullptr || out == nullptr || tokens <= 0 ||
        heads <= 0 || key_heads <= 0 || heads % key_heads != 0 || key_dim <= 0 ||
        value_dim <= 0 || qk_stride < key_heads * key_dim ||
        v_stride < heads * value_dim || out_stride < heads * value_dim) {
        return Status::Error;
    }
    // One block per kScanGroups adjacent column groups of a head, so a head's
    // value dimension is covered by ceil(column groups / kScanGroups) blocks.
    const int column_groups = (value_dim + kColumns - 1) / kColumns;
    const int blocks_per_head = (column_groups + kScanGroups - 1) / kScanGroups;
    const dim3 grid(static_cast<unsigned>(blocks_per_head),
                    static_cast<unsigned>(heads));
    // Chain every token count, not only the one-token decode: the prefill chunk
    // launches the same 96-block grid (2 blocks x 48 heads, each holding two
    // column groups) against 114 SMs at one block per SM, so the grid is 0.84 of
    // a wave and its whole duration is one partial wave. The kernel's chain_wait is the
    // correctness barrier and sits before its first global access, so a chained
    // prefill scan is result-identical to an unchained one; the trigger only
    // decides when the successor may begin, letting it start into the drain.
    // The one-token serial decode launch runs the chunked=false body (no
    // quad/pair shared arrays), so its 64-block 3070 grid fits one 46-SM wave.
    const auto launch = [&](auto kernel) {
        launch_chain(true, dim3(kScanBlockThreads), kernel, grid, state, q, k, v,
                     gate, beta, tokens, heads, key_heads, key_dim, value_dim,
                     qk_stride, v_stride, out_stride, out);
    };
    if (tokens == 1) {
        launch(gdn_scan_kernel<false>);
    } else {
        launch(gdn_scan_kernel<true>);
    }
    return finish_launch();
}

Status gdn_scan_batch(float* const* states, const float* q, const float* k,
                      const float* v, const float* gate, const float* beta,
                      int batch, int tokens, int heads, int key_heads,
                      int key_dim, int value_dim, int qk_stride, int v_stride,
                      int out_stride, float* out) {
    if (states == nullptr || q == nullptr || k == nullptr || v == nullptr ||
        gate == nullptr || beta == nullptr || out == nullptr || batch <= 0 ||
        batch > kBatchKernelMax || tokens <= 0 || heads <= 0 || key_heads <= 0 ||
        heads % key_heads != 0 || key_dim <= 0 || value_dim <= 0 ||
        qk_stride < key_heads * key_dim || v_stride < heads * value_dim ||
        out_stride < heads * value_dim) {
        return Status::Error;
    }
    StatePointers pointers{};
    for (int index = 0; index < batch; ++index) {
        pointers.state[index] = states[index];
    }
    const int blocks_per_head = (value_dim + kColumns - 1) / kColumns;
    const dim3 grid(static_cast<unsigned>(blocks_per_head),
                    static_cast<unsigned>(heads),
                    static_cast<unsigned>(batch));
    if (tokens == 1 && heads == 48 && key_heads == 16 && key_dim == 128 &&
        value_dim == 128 && qk_stride == 10240 && v_stride == 10240 &&
        out_stride == 6144) {
        const dim3 static_grid(4u, 48u, static_cast<unsigned>(batch));
        launch_chain(true, dim3(kBlockThreads), gdn_scan_static_kernel,
                     static_grid, pointers, q, k, v, gate, beta, out);
        return finish_launch();
    }
    launch_chain(true, dim3(kBlockThreads), gdn_scan_batch_kernel, grid,
                 pointers, q, k, v, gate, beta, tokens, heads, key_heads,
                 key_dim, value_dim, qk_stride, v_stride, out_stride, out);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
