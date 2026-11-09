#include "gdn_step.h"

#include "batch_limits.h"
#include "launch.cuh"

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
// Key-dim cells per lane kept across the delta-rule passes. The update needs
// the full dot product before it can rescale a cell, so the two passes are
// inherent; retaining the cells keeps the second pass off the state array.
// The cached path applies only when a lane's key slice is exactly
// kCachedCells wide; other key_dim keeps the two-pass loop.
constexpr int kCachedCells = 128 / kChunks;
static_assert(kCachedCells * kChunks >= 128, "cache must cover the 27B key_dim");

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

// Cached pass 1: load the key values and accumulate the dot product. A
// non-resident scan also loads the cells here; a resident scan (serial
// prefill) keeps them in registers across tokens.
template <bool kResident>
__device__ __forceinline__ float load_cells(float (&cells)[kCachedCells],
                                            float (&keys)[kCachedCells],
                                            const float* state, const float* key,
                                            int value_dim) {
    float partial = 0.0f;
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        if constexpr (!kResident) {
            cells[i] = state[static_cast<std::size_t>(i) * value_dim];
        }
        keys[i] = key[i];
        partial += cells[i] * keys[i];
    }
    return partial;
}

// Cached pass 2: rescale each cell and accumulate the output. A non-resident
// scan writes the cell back at once; a resident scan keeps it for the next
// token and writes the whole slice once after its token loop.
template <bool kResident>
__device__ __forceinline__ float update_cells(float (&cells)[kCachedCells],
                                              const float (&keys)[kCachedCells],
                                              float* state, const float* query,
                                              int value_dim, float decay,
                                              float scratch) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kCachedCells; ++i) {
        const float cell = delta_cell(cells[i], keys[i], decay, scratch);
        if constexpr (kResident) {
            cells[i] = cell;
        } else {
            state[static_cast<std::size_t>(i) * value_dim] = cell;
        }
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
// floating-point association of the state advance.
__device__ __forceinline__ void scan_pairs(
    float (&cells)[kCachedCells], std::size_t row_base, const float* q,
    const float* k, const float* v, const float* gate,
    const float* beta, int tokens, int heads, int head, int key_head, int begin,
    int key_dim, int value_dim, int qk_stride, int v_stride, int out_stride,
    float* out, int chunk, int column, int lane) {
    // index 0: S0^T k_0, 1: S0^T k_1, 2: k_0.k_1, 3: S0^T q_0, 4: S0^T q_1,
    // 5: k_0.q_0, 6: k_0.q_1, 7: k_1.q_1.
    __shared__ float partials[8][kChunks][kColumns];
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
        float sums[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) sums[r] = 0.0f;
#pragma unroll
        for (int i = 0; i < kCachedCells; ++i) {
            const float k0 = k[qk0 + begin + i];
            const float k1 = k[qk1 + begin + i];
            const float q0 = q[qk0 + begin + i];
            const float q1 = q[qk1 + begin + i];
            sums[0] += cells[i] * k0;
            sums[1] += cells[i] * k1;
            sums[2] += k0 * k1;
            sums[3] += cells[i] * q0;
            sums[4] += cells[i] * q1;
            sums[5] += k0 * q0;
            sums[6] += k0 * q1;
            sums[7] += k1 * q1;
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) partials[r][chunk][lane] = sums[r];
        __syncthreads();
#pragma unroll
        for (int r = 0; r < 8; ++r) sums[r] = sum4(partials[r], lane);
        const float beta0 = beta[row0 * heads + head];
        const float beta1 = beta[row1 * heads + head];
        const float b0 = beta0 * (v[v0] / p1 - sums[0]);
        const float b1 = beta1 * (v[v1] / p2 - sums[1]);
        const float g0 = b0;
        const float g1 = b1 - beta1 * sums[2] * g0;
        out[row0 * out_stride + static_cast<std::size_t>(head) * value_dim +
            column] = (p1 * scale) * (sums[3] + sums[5] * g0);
        out[row1 * out_stride + static_cast<std::size_t>(head) * value_dim +
            column] = (p2 * scale) * (sums[4] + sums[6] * g0 + sums[7] * g1);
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
        partials[0][chunk][lane] = partial;
        __syncthreads();
        const float scratch =
            (v[row * static_cast<std::size_t>(v_stride) +
               static_cast<std::size_t>(head) * value_dim + column] -
             decay * sum4(partials[0], lane)) *
            update;
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < kCachedCells; ++i) {
            cells[i] = delta_cell(cells[i], k[qk + begin + i], decay, scratch);
            sum += cells[i] * q[qk + begin + i];
        }
        partials[1][chunk][lane] = sum;
        __syncthreads();
        if (chunk == 0) {
            out[row * out_stride + static_cast<std::size_t>(head) * value_dim +
                column] = sum4(partials[1], lane) * scale;
        }
    }
}

// Delta-rule scan for one head's 32-column block over `tokens` positions;
// `row_base` is the first token's index in q/k/v/gate/beta/out (a serial scan
// passes 0, a batch sequence passes its row offset). Shared by the serial and
// batch kernels so their arithmetic cannot drift: batch-vs-single is bitwise.
// `kResident` keeps the cells in registers across tokens (a serial prefill
// chunk owns its state slice for the whole launch); a batch sequence scans one
// token, so it writes each cell back at once.
template <bool kResident>
__device__ __forceinline__ void scan_head(
    float* state, std::size_t row_base, const float* q, const float* k,
    const float* v, const float* gate, const float* beta, int tokens, int heads,
    int head, int key_head, int key_dim, int value_dim, int qk_stride,
    int v_stride, int out_stride, float* out, int column, int chunk, int lane,
    bool valid) {
    float* column_state =
        state + static_cast<std::size_t>(head) * key_dim * value_dim +
        (valid ? column : 0);
    const int chunk_size = (key_dim + kChunks - 1) / kChunks;
    const int begin = chunk * chunk_size;
    const int end = min(begin + chunk_size, key_dim);
    const bool cached = valid && end - begin == kCachedCells;
    float* const state_begin =
        column_state + static_cast<std::size_t>(begin) * value_dim;
    const float scale = 1.0f / sqrtf(static_cast<float>(key_dim));
    float cells[kCachedCells];
    float keys[kCachedCells];
    if constexpr (kResident) {
        if (cached) load_state_cells(cells, state_begin, value_dim);
    }
    if constexpr (kResident) {
        if (cached && tokens > 1) {
            scan_pairs(cells, row_base, q, k, v, gate, beta, tokens, heads, head,
                       key_head, begin, key_dim, value_dim, qk_stride, v_stride,
                       out_stride, out, chunk, column, lane);
            store_cells(cells, state_begin, value_dim);
            return;
        }
    }
    __shared__ float partials[kChunks][kColumns];
    __shared__ float sums[kChunks][kColumns];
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
            partial = load_cells<kResident>(cells, keys, state_begin,
                                            k_head + begin, value_dim);
        } else if (valid) {
            for (int i = begin; i < end; ++i) {
                partial += column_state[static_cast<std::size_t>(i) * value_dim] *
                           k_head[i];
            }
        }
        partials[chunk][lane] = partial;
        __syncthreads();
        float scratch = 0.0f;
        if (valid) {
            scratch = (v[row * v_stride +
                         static_cast<std::size_t>(head) * value_dim + column] -
                       decay * sum4(partials, lane)) *
                      update;
        }
        float sum = 0.0f;
        if (cached) {
            sum = update_cells<kResident>(cells, keys, state_begin,
                                          q_head + begin, value_dim, decay,
                                          scratch);
        } else if (valid) {
            for (int i = begin; i < end; ++i) {
                const std::size_t index = static_cast<std::size_t>(i) * value_dim;
                const float cell =
                    delta_cell(column_state[index], k_head[i], decay, scratch);
                column_state[index] = cell;
                sum += cell * q_head[i];
            }
        }
        sums[chunk][lane] = sum;
        __syncthreads();
        if (chunk == 0 && valid) {
            out[row * out_stride + static_cast<std::size_t>(head) * value_dim +
                column] = sum4(sums, lane) * scale;
        }
    }
    if constexpr (kResident) {
        if (cached) store_cells(cells, state_begin, value_dim);
    }
}

// One block per (head, 32-column group). A serial scan owns its state slice
// for the whole launch, so it keeps the cells resident (128 registers, four
// CTAs per SM).
__global__ void gdn_scan_kernel(float* __restrict__ state,
                                const float* __restrict__ q,
                                const float* __restrict__ k,
                                const float* __restrict__ v,
                                const float* __restrict__ gate,
                                const float* __restrict__ beta, int tokens,
                                int heads, int key_heads, int key_dim, int value_dim,
                                int qk_stride, int v_stride, int out_stride,
                                float* __restrict__ out) {
    const int column = static_cast<int>(blockIdx.x) * kColumns +
                       (static_cast<int>(threadIdx.x) & 31);
    scan_head<true>(state, 0, q, k, v, gate, beta, tokens, heads,
              static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.y) % key_heads,
              key_dim, value_dim, qk_stride, v_stride, out_stride, out, column,
              static_cast<int>(threadIdx.x) >> 5,
              static_cast<int>(threadIdx.x) & 31, column < value_dim);
}

struct StatePointers {
    float* state[kBatchKernelMax];
};

// One block per (head, 32-column group, sequence); the launch bound keeps a
// later register bump from silently dropping three CTAs per SM to two.
__global__ void __launch_bounds__(kBlockThreads, 3) gdn_scan_batch_kernel(
    const __grid_constant__ StatePointers states, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gate, const float* __restrict__ beta, int tokens,
    int heads, int key_heads, int key_dim, int value_dim, int qk_stride,
    int v_stride, int out_stride, float* __restrict__ out) {
    const int sequence = static_cast<int>(blockIdx.z);
    const int column = static_cast<int>(blockIdx.x) * kColumns +
                       (static_cast<int>(threadIdx.x) & 31);
    scan_head<false>(states.state[sequence],
                     static_cast<std::size_t>(sequence) * tokens, q, k, v, gate, beta,
              tokens, heads, static_cast<int>(blockIdx.y),
              static_cast<int>(blockIdx.y) % key_heads, key_dim, value_dim,
              qk_stride, v_stride, out_stride, out, column,
              static_cast<int>(threadIdx.x) >> 5,
              static_cast<int>(threadIdx.x) & 31, column < value_dim);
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
    const int blocks_per_head = (value_dim + kColumns - 1) / kColumns;
    const dim3 grid(static_cast<unsigned>(blocks_per_head),
                    static_cast<unsigned>(heads));
    gdn_scan_kernel<<<grid, kBlockThreads>>>(
        state, q, k, v, gate, beta, tokens, heads, key_heads, key_dim, value_dim,
        qk_stride, v_stride, out_stride, out);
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
    gdn_scan_batch_kernel<<<grid, kBlockThreads>>>(
        pointers, q, k, v, gate, beta, tokens, heads, key_heads, key_dim,
        value_dim, qk_stride, v_stride, out_stride, out);
    return finish_launch();
}
}  // namespace instinct::kernel::cuda
