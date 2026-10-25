#include "kernel/ops.h"

#include <cmath>
#include <cstddef>

namespace instinct::kernel {
void rms_norm(const float* x, const float* weight, int size, float eps, float* out) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; ++i) sum_sq += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(size) + eps);
    for (int i = 0; i < size; ++i) out[i] = x[i] * scale * weight[i];
}

// Independent partial sums keep the MACs pipelined without fast-math reassociation.
void linear(const float* w, const float* x, int out_dim, int in_dim, float* y) {
    for (int o = 0; o < out_dim; ++o) {
        const float* row = w + static_cast<std::size_t>(o) * static_cast<std::size_t>(in_dim);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int i = 0;
        for (; i + 3 < in_dim; i += 4) {
            s0 += row[i] * x[i];
            s1 += row[i + 1] * x[i + 1];
            s2 += row[i + 2] * x[i + 2];
            s3 += row[i + 3] * x[i + 3];
        }
        for (; i < in_dim; ++i) s0 += row[i] * x[i];
        y[o] = (s0 + s1) + (s2 + s3);
    }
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

void attention(const float* q, const float* k, const float* v, int seq, int heads,
               int kv_heads, int head_dim, float* scores, float* out) {
    const int group = heads / kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (int t = 0; t < seq; ++t) {
        const std::size_t q_offset = static_cast<std::size_t>(t) * heads * head_dim;
        for (int h = 0; h < heads; ++h) {
            const int kv_head = h / group;
            const float* q_head = q + q_offset + static_cast<std::size_t>(h) * head_dim;
            for (int j = 0; j <= t; ++j) {
                const float* k_head = k + (static_cast<std::size_t>(j) * kv_heads + kv_head) *
                                              head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q_head[d] * k_head[d];
                scores[static_cast<std::size_t>(j)] = dot * scale;
            }

            float max_score = scores[0];
            for (int j = 1; j <= t; ++j) {
                if (scores[j] > max_score) max_score = scores[j];
            }
            float sum = 0.0f;
            for (int j = 0; j <= t; ++j) {
                const float weight = std::exp(scores[j] - max_score);
                scores[j] = weight;
                sum += weight;
            }
            const float inv_sum = 1.0f / sum;

            float* out_head = out + q_offset + static_cast<std::size_t>(h) * head_dim;
            for (int d = 0; d < head_dim; ++d) out_head[d] = 0.0f;
            for (int j = 0; j <= t; ++j) {
                const float weight = scores[j] * inv_sum;
                const float* v_head =
                    v + (static_cast<std::size_t>(j) * kv_heads + kv_head) * head_dim;
                for (int d = 0; d < head_dim; ++d) out_head[d] += weight * v_head[d];
            }
        }
    }
}

void conv1d(const float* input, const float* history, const float* kernel, int channels,
            int kernel_size, int seq, float* out) {
    for (int t = 0; t < seq; ++t) {
        for (int c = 0; c < channels; ++c) {
            float sum = 0.0f;
            for (int j = 0; j < kernel_size; ++j) {
                const int source = t - (kernel_size - 1) + j;
                float value = 0.0f;
                if (source < 0) {
                    if (history != nullptr) {
                        value = history[static_cast<std::size_t>(kernel_size - 1 + source) *
                                            channels + c];
                    }
                } else {
                    value = input[static_cast<std::size_t>(source) * channels + c];
                }
                sum += kernel[static_cast<std::size_t>(c) * kernel_size + j] * value;
            }
            out[static_cast<std::size_t>(t) * channels + c] = sum;
        }
    }
}

void gdn_step(float* state, const float* q, const float* k, const float* v, float decay,
              float beta, int key_dim, int value_dim, float* out) {
    // out doubles as the delta scratch: sk -> delta -> final output.
    for (int j = 0; j < value_dim; ++j) out[j] = 0.0f;
    for (int i = 0; i < key_dim; ++i) {
        for (int j = 0; j < value_dim; ++j) {
            out[j] += state[static_cast<std::size_t>(i) * value_dim + j] * decay * k[i];
        }
    }
    for (int j = 0; j < value_dim; ++j) out[j] = (v[j] - out[j]) * beta;
    for (int i = 0; i < key_dim; ++i) {
        for (int j = 0; j < value_dim; ++j) {
            float& cell = state[static_cast<std::size_t>(i) * value_dim + j];
            cell = cell * decay + k[i] * out[j];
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
