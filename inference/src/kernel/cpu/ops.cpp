#include "kernel/ops.h"

#include "kernel/dequant.h"

#include "thread_pool.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace instinct::kernel {
namespace {
constexpr std::size_t kParallelWork = 1u << 18;

// Runs contiguous row ranges on the pool once a matrix is large enough to
// amortize the fork/join. Small matrices stay on the calling thread.
template <typename Fn>
void run_rows(const void* context, int begin, int end) {
    (*static_cast<const Fn*>(context))(begin, end);
}

template <typename Fn>
void parallel_rows(int rows, int cols, int repeat, const Fn& fn) {
    const std::size_t work = static_cast<std::size_t>(rows) *
                             static_cast<std::size_t>(cols) *
                             static_cast<std::size_t>(repeat);
    if (work >= kParallelWork) {
        ThreadPool::instance().parallel_for(rows, &fn, &run_rows<Fn>);
    } else {
        fn(0, rows);
    }
}
// Row byte size of a quantized matrix whose contiguous axis is `columns`.
bool quant_row_bytes(std::int32_t type, int columns, std::size_t* row_bytes) {
    if (columns <= 0) return false;
    const std::size_t block = dequant_block_size(type);
    if (block == 0 || static_cast<std::size_t>(columns) % block != 0) return false;
    *row_bytes = static_cast<std::size_t>(columns) / block * dequant_block_bytes(type);
    return true;
}

// Four independent partial sums keep the MACs pipelined without fast-math
// reassociation. Blocks can be accumulated one after another: every quantized
// block size is a multiple of the four lanes, so the reduction order matches a
// full-row dot.
struct DotAccumulator {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;

    void add(const float* a, const float* b, std::size_t n) {
        std::size_t i = 0;
        for (; i + 3 < n; i += 4) {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
        }
        for (; i < n; ++i) s0 += a[i] * b[i];
    }

    float sum() const { return (s0 + s1) + (s2 + s3); }
};

float dot(const float* a, const float* b, std::size_t n) {
    DotAccumulator accumulator;
    accumulator.add(a, b, n);
    return accumulator.sum();
}

// Resolved layout and entry points for a quantized weight matrix.
struct QuantMatrix {
    DequantBlockFn dequant_block = nullptr;
    std::size_t block = 0;
    std::size_t block_bytes = 0;
    std::size_t row_bytes = 0;
    int blocks = 0;
    const std::uint8_t* weight = nullptr;

    bool resolve(const void* w, std::int32_t type, int in_dim) {
        dequant_block = dequant_block_fn(type);
        block = dequant_block_size(type);
        if (dequant_block == nullptr || block == 0 || block > kMaxDequantBlock ||
            !quant_row_bytes(type, in_dim, &row_bytes)) {
            return false;
        }
        block_bytes = dequant_block_bytes(type);
        blocks = in_dim / static_cast<int>(block);
        weight = static_cast<const std::uint8_t*>(w);
        return true;
    }
};

// Single-row typed linear: each weight row is dequantized block by block and
// accumulated immediately.
bool linear_gemv(const void* w, std::int32_t w_type, const float* x, int out_dim,
                 int in_dim, float* y) {
    if (w == nullptr || x == nullptr || y == nullptr || out_dim <= 0 || in_dim <= 0) {
        return false;
    }
    if (w_type == kTypeF32) {
        linear(static_cast<const float*>(w), x, out_dim, in_dim, y);
        return true;
    }

    QuantMatrix matrix;
    if (!matrix.resolve(w, w_type, in_dim)) return false;
    auto rows = [&](int begin, int end) {
        float dequantized[kMaxDequantBlock];
        for (int o = begin; o < end; ++o) {
            const std::uint8_t* row =
                matrix.weight + static_cast<std::size_t>(o) * matrix.row_bytes;
            DotAccumulator accumulator;
            for (int b = 0; b < matrix.blocks; ++b) {
                matrix.dequant_block(
                    row + static_cast<std::size_t>(b) * matrix.block_bytes, dequantized);
                accumulator.add(x + static_cast<std::size_t>(b) * matrix.block,
                                dequantized, matrix.block);
            }
            y[o] = accumulator.sum();
        }
    };
    parallel_rows(out_dim, in_dim, 1, rows);
    return true;
}

// Each weight block is dequantized once and applied to up to kLinearTile
// sequence rows. The four lanes are carried across blocks per row, so each
// output keeps the single-row accumulation order.
constexpr int kLinearTile = 8;

bool linear_quantized_batch(const void* w, std::int32_t w_type, const float* x, int seq,
                            int out_dim, int in_dim, float* y) {
    QuantMatrix matrix;
    if (!matrix.resolve(w, w_type, in_dim)) return false;
    auto rows = [&](int begin, int end) {
        float dequantized[kMaxDequantBlock];
        for (int o = begin; o < end; ++o) {
            const std::uint8_t* row =
                matrix.weight + static_cast<std::size_t>(o) * matrix.row_bytes;
            for (int t0 = 0; t0 < seq; t0 += kLinearTile) {
                const int tile = seq - t0 < kLinearTile ? seq - t0 : kLinearTile;
                DotAccumulator accumulators[kLinearTile];
                for (int b = 0; b < matrix.blocks; ++b) {
                    matrix.dequant_block(
                        row + static_cast<std::size_t>(b) * matrix.block_bytes,
                        dequantized);
                    for (int t = 0; t < tile; ++t) {
                        const float* xb =
                            x + static_cast<std::size_t>(t0 + t) * in_dim +
                            static_cast<std::size_t>(b) * matrix.block;
                        accumulators[t].add(xb, dequantized, matrix.block);
                    }
                }
                for (int t = 0; t < tile; ++t) {
                    y[static_cast<std::size_t>(t0 + t) * out_dim + o] =
                        accumulators[t].sum();
                }
            }
        }
    };
    parallel_rows(out_dim, in_dim, seq, rows);
    return true;
}
}  // namespace

void rms_norm(const float* x, const float* weight, int size, float eps, float* out) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; ++i) sum_sq += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) out[i] = x[i] * scale * weight[i];
}

void linear(const float* w, const float* x, int out_dim, int in_dim, float* y) {
    if (out_dim <= 0 || in_dim <= 0) return;
    auto rows = [&](int begin, int end) {
        for (int o = begin; o < end; ++o) {
            const float* row =
                w + static_cast<std::size_t>(o) * static_cast<std::size_t>(in_dim);
            y[o] = dot(row, x, static_cast<std::size_t>(in_dim));
        }
    };
    parallel_rows(out_dim, in_dim, 1, rows);
}

bool linear(const void* w, std::int32_t w_type, const float* x, int out_dim, int in_dim,
            float* y) {
    return linear_gemv(w, w_type, x, out_dim, in_dim, y);
}

bool linear(const void* w, std::int32_t w_type, const float* x, int seq, int out_dim,
            int in_dim, float* y) {
    if (w == nullptr || x == nullptr || y == nullptr || seq <= 0 || out_dim <= 0 ||
        in_dim <= 0) {
        return false;
    }
    if (seq == 1) return linear_gemv(w, w_type, x, out_dim, in_dim, y);
    if (w_type == kTypeF32) {
        const auto* weights = static_cast<const float*>(w);
        auto rows = [&](int begin, int end) {
            for (int o = begin; o < end; ++o) {
                const float* row =
                    weights + static_cast<std::size_t>(o) * in_dim;
                for (int t = 0; t < seq; ++t) {
                    y[static_cast<std::size_t>(t) * out_dim + o] =
                        dot(row, x + static_cast<std::size_t>(t) * in_dim,
                            static_cast<std::size_t>(in_dim));
                }
            }
        };
        parallel_rows(out_dim, in_dim, seq, rows);
        return true;
    }
    return linear_quantized_batch(w, w_type, x, seq, out_dim, in_dim, y);
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float silu(float x) { return x * sigmoid(x); }

float softplus(float x) { return x > 20.0f ? x : std::log(1.0f + std::exp(x)); }

void residual_add(const float* a, const float* b, int size, float* out) {
    for (int i = 0; i < size; ++i) out[i] = a[i] + b[i];
}

void l2_normalize_heads(float* values, int heads, int dim, float eps) {
    for (int h = 0; h < heads; ++h) {
        float* head = values + static_cast<std::size_t>(h) * dim;
        float sum_sq = 0.0f;
        for (int i = 0; i < dim; ++i) sum_sq += head[i] * head[i];
        const float inv = 1.0f / std::sqrt(sum_sq + eps);
        for (int i = 0; i < dim; ++i) head[i] *= inv;
    }
}

bool embedding_lookup(const void* table, std::int32_t type, int token, int hidden,
                      float* out) {
    if (table == nullptr || out == nullptr || token < 0 || hidden <= 0) return false;
    std::size_t row_bytes = 0;
    if (!quant_row_bytes(type, hidden, &row_bytes)) return false;
    const auto* row = static_cast<const std::uint8_t*>(table) +
                      static_cast<std::size_t>(token) * row_bytes;
    return dequantize(type, row, static_cast<std::size_t>(hidden), out);
}

void rope_inv_freq(int rot, float freq_base, float* inv_freq) {
    const int half = rot / 2;
    for (int i = 0; i < half; ++i) {
        inv_freq[i] = std::pow(freq_base, -2.0f * static_cast<float>(i) / rot);
    }
}

void rope_tables(const float* inv_freq, int rot, int position, float* cos_table,
                 float* sin_table) {
    const int half = rot / 2;
    for (int i = 0; i < half; ++i) {
        const float angle = static_cast<float>(position) * inv_freq[i];
        cos_table[i] = std::cos(angle);
        sin_table[i] = std::sin(angle);
    }
}

void apply_rope(float* v, int rot, const float* cos_table, const float* sin_table) {
    const int half = rot / 2;
    for (int i = 0; i < half; ++i) {
        const float a = v[i];
        const float b = v[i + half];
        v[i] = a * cos_table[i] - b * sin_table[i];
        v[i + half] = a * sin_table[i] + b * cos_table[i];
    }
}

void attention(const float* q, const float* k, const float* v, int q_len, int kv_len,
               int heads, int kv_heads, int head_dim, float* scratch, float* out) {
    const int group = heads / kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int offset = kv_len - q_len;

    for (int t = 0; t < q_len; ++t) {
        const std::size_t q_offset = static_cast<std::size_t>(t) * heads * head_dim;
        const int keys = offset + t + 1;
        for (int h = 0; h < heads; ++h) {
            const int kv_head = h / group;
            const float* q_head = q + q_offset + static_cast<std::size_t>(h) * head_dim;
            for (int j = 0; j < keys; ++j) {
                const float* k_head =
                    k + (static_cast<std::size_t>(j) * kv_heads + kv_head) * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_head[d] * k_head[d];
                scratch[j] = dot * scale;
            }

            float max_score = scratch[0];
            for (int j = 1; j < keys; ++j) {
                if (scratch[j] > max_score) max_score = scratch[j];
            }
            float sum = 0.0f;
            for (int j = 0; j < keys; ++j) {
                const float weight = std::exp(scratch[j] - max_score);
                scratch[j] = weight;
                sum += weight;
            }
            const float inv_sum = 1.0f / sum;

            float* out_head = out + q_offset + static_cast<std::size_t>(h) * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                out_head[d] = (scratch[0] * inv_sum) *
                              v[static_cast<std::size_t>(kv_head) * head_dim + d];
            }
            for (int j = 1; j < keys; ++j) {
                const float weight = scratch[j] * inv_sum;
                const float* v_head =
                    v + (static_cast<std::size_t>(j) * kv_heads + kv_head) * head_dim;
                for (int d = 0; d < head_dim; ++d) out_head[d] += weight * v_head[d];
            }
        }
    }
}

void conv1d(const float* window, const float* kernel, int channels, int kernel_size, int row,
            float* out) {
    for (int c = 0; c < channels; ++c) {
        float sum = 0.0f;
        for (int j = 0; j < kernel_size; ++j) {
            const int tap_row = (row + 1 + j) % kernel_size;
            const float value =
                window[static_cast<std::size_t>(tap_row) * channels + c];
            sum += kernel[static_cast<std::size_t>(c) * kernel_size + j] * value;
        }
        out[c] = sum;
    }
}

void gdn_step(float* state, const float* q, const float* k, const float* v, float gate,
              float beta, int key_dim, int value_dim, float* scratch, float* out) {
    const float decay = std::exp(gate);
    for (int j = 0; j < value_dim; ++j) scratch[j] = 0.0f;
    for (int i = 0; i < key_dim; ++i) {
        for (int j = 0; j < value_dim; ++j) {
            scratch[j] += state[static_cast<std::size_t>(i) * value_dim + j] * decay * k[i];
        }
    }
    for (int j = 0; j < value_dim; ++j) scratch[j] = (v[j] - scratch[j]) * beta;
    for (int i = 0; i < key_dim; ++i) {
        for (int j = 0; j < value_dim; ++j) {
            float& cell = state[static_cast<std::size_t>(i) * value_dim + j];
            cell = cell * decay + k[i] * scratch[j];
        }
    }
    for (int j = 0; j < value_dim; ++j) out[j] = 0.0f;
    for (int i = 0; i < key_dim; ++i) {
        for (int j = 0; j < value_dim; ++j) {
            out[j] += state[static_cast<std::size_t>(i) * value_dim + j] * q[i];
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(key_dim));
    for (int j = 0; j < value_dim; ++j) out[j] *= scale;
}
}  // namespace instinct::kernel
