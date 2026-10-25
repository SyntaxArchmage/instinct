#include "benchmark/reference.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace benchmark {
namespace {

// Tensor metadata, graph nodes and alignment live in the ggml context; tensor
// payloads come from the backend allocator because tensors are no_alloc.
constexpr std::size_t kMetadataBytes = 1024 * 1024;
constexpr std::size_t kGraphNodes = 64;

using GgmlType = ::ggml_type;

bool type_supported(int type) {
    if (type < 0 || type >= GGML_TYPE_COUNT) return false;
    const ggml_type_traits* traits = ggml_get_type_traits(static_cast<GgmlType>(type));
    return traits != nullptr && traits->blck_size > 0 && traits->type_size > 0;
}

// ggml_get_rows and ggml_mul_mat abort on types outside their CPU dispatch, so
// reject them before building a graph. This covers every Qwen3.8-27B weight
// type plus the standard K-quants.
bool type_compute_supported(int type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

bool type_fits_rows(int type, int columns) {
    if (!type_compute_supported(type) || columns <= 0) return false;
    const ggml_type_traits* traits = ggml_get_type_traits(static_cast<GgmlType>(type));
    return static_cast<std::int64_t>(columns) % traits->blck_size == 0;
}

// One ggml context, graph and CPU backend per operator call. Tensors are
// created with no_alloc and backed by a single CPU buffer, so inputs are set
// through ggml_backend_tensor_set and results read back through
// ggml_backend_tensor_get.
struct Session {
    ggml_context* ctx = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    Session() {
        ggml_init_params params{};
        params.mem_size = kMetadataBytes;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ctx = ggml_init(params);
        if (ctx == nullptr) return;
        graph = ggml_new_graph_custom(ctx, kGraphNodes, false);
        backend = ggml_backend_cpu_init();
        if (backend != nullptr) ggml_backend_cpu_set_n_threads(backend, 1);
    }

    ~Session() {
        if (buffer != nullptr) ggml_backend_buffer_free(buffer);
        if (backend != nullptr) ggml_backend_free(backend);
        if (ctx != nullptr) ggml_free(ctx);
    }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    bool ok() const { return ctx != nullptr && graph != nullptr && backend != nullptr; }

    bool alloc() {
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        return buffer != nullptr;
    }

    void set(ggml_tensor* tensor, const void* data) {
        ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
    }

    void get(const ggml_tensor* tensor, void* data) {
        ggml_backend_tensor_get(tensor, data, 0, ggml_nbytes(tensor));
    }

    bool compute(ggml_tensor* output) {
        ggml_build_forward_expand(graph, output);
        return ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    }
};

using UnaryFn = ggml_tensor* (*)(ggml_context*, ggml_tensor*);

bool unary(UnaryFn fn, const float* x, int n, float* out) {
    if (x == nullptr || out == nullptr || n <= 0) return false;

    Session session;
    if (!session.ok()) return false;

    ggml_tensor* input = ggml_new_tensor_2d(session.ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor* result = fn(session.ctx, input);
    if (result == nullptr || !session.alloc()) return false;

    session.set(input, x);
    if (!session.compute(result)) return false;
    session.get(result, out);
    return true;
}

}  // namespace

bool dequantize(int ggml_type, const void* src, std::size_t elements, float* dst) {
    if (src == nullptr || dst == nullptr) return false;
    if (!type_supported(ggml_type)) return false;

    const auto type = static_cast<GgmlType>(ggml_type);
    const ggml_type_traits* traits = ggml_get_type_traits(type);
    if (elements % static_cast<std::size_t>(traits->blck_size) != 0) return false;
    if (elements == 0) return true;

    if (type == GGML_TYPE_F32) {
        std::memcpy(dst, src, elements * sizeof(float));
        return true;
    }
    if (traits->to_float == nullptr) return false;
    traits->to_float(src, dst, static_cast<std::int64_t>(elements));
    return true;
}

bool embedding_lookup(const void* table, int ggml_type, int token, int hidden, float* out) {
    if (table == nullptr || out == nullptr || token < 0) return false;
    if (!type_fits_rows(ggml_type, hidden)) return false;

    const auto type = static_cast<GgmlType>(ggml_type);
    const std::size_t row_bytes = ggml_row_size(type, hidden);

    Session session;
    if (!session.ok()) return false;

    ggml_tensor* rows = ggml_new_tensor_2d(session.ctx, type, hidden, 1);
    ggml_tensor* index = ggml_new_tensor_1d(session.ctx, GGML_TYPE_I32, 1);
    ggml_tensor* result = ggml_get_rows(session.ctx, rows, index);
    if (result == nullptr || !session.alloc()) return false;

    const auto* row = static_cast<const unsigned char*>(table) +
                      static_cast<std::size_t>(token) * row_bytes;
    session.set(rows, row);
    const std::int32_t row_index = 0;
    ggml_backend_tensor_set(index, &row_index, 0, sizeof row_index);
    if (!session.compute(result)) return false;
    session.get(result, out);
    return true;
}

bool rms_norm(const float* x, const float* weight, int n, float eps, float* out) {
    if (x == nullptr || weight == nullptr || out == nullptr || n <= 0 || !(eps >= 0.0f)) {
        return false;
    }

    Session session;
    if (!session.ok()) return false;

    ggml_tensor* input = ggml_new_tensor_2d(session.ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor* scale = ggml_new_tensor_2d(session.ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor* result = ggml_mul(session.ctx, ggml_rms_norm(session.ctx, input, eps), scale);
    if (result == nullptr || !session.alloc()) return false;

    session.set(input, x);
    session.set(scale, weight);
    if (!session.compute(result)) return false;
    session.get(result, out);
    return true;
}

bool l2_normalize_heads(const float* x, int heads, int dim, float eps, float* out) {
    if (x == nullptr || out == nullptr || heads <= 0 || dim <= 0 || !(eps >= 0.0f)) {
        return false;
    }

    Session session;
    if (!session.ok()) return false;

    ggml_tensor* input = ggml_new_tensor_2d(session.ctx, GGML_TYPE_F32, dim, heads);
    ggml_tensor* result = ggml_scale(
        session.ctx,
        ggml_rms_norm(session.ctx, input, static_cast<float>(eps) / static_cast<float>(dim)),
        1.0f / std::sqrt(static_cast<float>(dim)));
    if (result == nullptr || !session.alloc()) return false;

    session.set(input, x);
    if (!session.compute(result)) return false;
    session.get(result, out);
    return true;
}

bool linear(const void* w, int w_type, const float* x, int out_dim, int in_dim, float* y) {
    if (w == nullptr || x == nullptr || y == nullptr || out_dim <= 0) return false;
    if (!type_fits_rows(w_type, in_dim)) return false;

    const auto type = static_cast<GgmlType>(w_type);

    Session session;
    if (!session.ok()) return false;

    ggml_tensor* weight = ggml_new_tensor_2d(session.ctx, type, in_dim, out_dim);
    ggml_tensor* input = ggml_new_tensor_2d(session.ctx, GGML_TYPE_F32, in_dim, 1);
    ggml_tensor* result = ggml_mul_mat(session.ctx, weight, input);
    if (result == nullptr || !session.alloc()) return false;

    session.set(weight, w);
    session.set(input, x);
    if (!session.compute(result)) return false;
    session.get(result, y);
    return true;
}

bool sigmoid(const float* x, int n, float* out) { return unary(ggml_sigmoid, x, n, out); }

bool silu(const float* x, int n, float* out) { return unary(ggml_silu, x, n, out); }

bool softplus(const float* x, int n, float* out) { return unary(ggml_softplus, x, n, out); }

bool residual_add(const float* a, const float* b, int n, float* out) {
    if (a == nullptr || b == nullptr || out == nullptr || n <= 0) return false;

    Session session;
    if (!session.ok()) return false;

    ggml_tensor* left = ggml_new_tensor_2d(session.ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor* right = ggml_new_tensor_2d(session.ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor* result = ggml_add(session.ctx, left, right);
    if (result == nullptr || !session.alloc()) return false;

    session.set(left, a);
    session.set(right, b);
    if (!session.compute(result)) return false;
    session.get(result, out);
    return true;
}

bool rope(float* v, int rot, float freq_base, int position, float* out) {
    if (v == nullptr || out == nullptr || rot <= 0 || rot % 2 != 0 || position < 0 ||
        !(freq_base > 0.0f)) {
        return false;
    }

    Session session;
    if (!session.ok()) return false;

    ggml_tensor* input = ggml_new_tensor_3d(session.ctx, GGML_TYPE_F32, rot, 1, 1);
    ggml_tensor* positions = ggml_new_tensor_1d(session.ctx, GGML_TYPE_I32, 1);
    int sections[GGML_MROPE_SECTIONS] = {0, 0, 0, 0};
    ggml_tensor* result = ggml_rope_multi(session.ctx, input, positions, nullptr, rot, sections,
                                          GGML_ROPE_TYPE_NEOX, 0, freq_base, 1.0f, 0.0f, 1.0f,
                                          0.0f, 0.0f);
    if (result == nullptr || !session.alloc()) return false;

    session.set(input, v);
    const std::int32_t pos = position;
    ggml_backend_tensor_set(positions, &pos, 0, sizeof pos);
    if (!session.compute(result)) return false;
    session.get(result, out);
    return true;
}

bool attention(const float* q, const float* k, const float* v, int seq, int heads, int kv_heads,
               int head_dim, float* out) {
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr) return false;
    if (seq <= 0 || heads <= 0 || kv_heads <= 0 || head_dim <= 0 || heads % kv_heads != 0) {
        return false;
    }

    Session session;
    if (!session.ok()) return false;

    ggml_context* ctx = session.ctx;
    ggml_tensor* q_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, heads, seq, 1);
    ggml_tensor* k_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, kv_heads, seq, 1);
    ggml_tensor* v_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, kv_heads, seq, 1);

    // GQA repeat: head h attends to kv head h / group. Reshape to
    // [head_dim, 1, kv_heads, seq], repeat the head axis `group` times, then
    // flatten [group, kv_heads] so the head order is kv-major.
    const int group = heads / kv_heads;
    ggml_tensor* k_rep = ggml_reshape_4d(
        ctx,
        ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, k_t, head_dim, 1, kv_heads, seq), head_dim,
                       group, kv_heads, seq),
        head_dim, heads, seq, 1);
    ggml_tensor* v_rep = ggml_reshape_4d(
        ctx,
        ggml_repeat_4d(ctx, ggml_reshape_4d(ctx, v_t, head_dim, 1, kv_heads, seq), head_dim,
                       group, kv_heads, seq),
        head_dim, heads, seq, 1);

    ggml_tensor* q_p = ggml_permute(ctx, q_t, 0, 2, 1, 3);  // [head_dim, seq, heads]
    ggml_tensor* k_p = ggml_permute(ctx, k_rep, 0, 2, 1, 3);
    ggml_tensor* v_p = ggml_permute(ctx, v_rep, 0, 2, 1, 3);

    ggml_tensor* scores = ggml_mul_mat(ctx, k_p, q_p);  // [seq_kv, seq_q, heads]
    scores = ggml_scale_inplace(ctx, scores, 1.0f / std::sqrt(static_cast<float>(head_dim)));
    scores = ggml_diag_mask_inf_inplace(ctx, scores, 0);
    scores = ggml_soft_max_inplace(ctx, scores);

    // mul_mat contracts over ne0, so V must be transposed to [seq, head_dim, heads].
    ggml_tensor* v_cont = ggml_cont(ctx, ggml_transpose(ctx, v_p));
    ggml_tensor* attended = ggml_mul_mat(ctx, v_cont, scores);  // [head_dim, seq, heads]
    ggml_tensor* result = ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3));
    if (result == nullptr || !session.alloc()) return false;

    session.set(q_t, q);
    session.set(k_t, k);
    session.set(v_t, v);
    if (!session.compute(result)) return false;
    session.get(result, out);
    return true;
}

bool conv1d(const float* input, const float* kernel, int channels, int kernel_size, int seq,
            float* out) {
    if (input == nullptr || kernel == nullptr || out == nullptr) return false;
    if (channels <= 0 || kernel_size <= 0 || seq <= 0) return false;

    const int padded_rows = kernel_size - 1 + seq;
    const std::size_t input_bytes =
        static_cast<std::size_t>(padded_rows) * channels * sizeof(float);
    const std::size_t output_bytes = static_cast<std::size_t>(channels) * seq * sizeof(float);

    Session session;
    if (!session.ok()) return false;

    ggml_tensor* padded = ggml_new_tensor_3d(session.ctx, GGML_TYPE_F32, padded_rows, channels, 1);
    ggml_tensor* taps = ggml_new_tensor_2d(session.ctx, GGML_TYPE_F32, kernel_size, channels);
    ggml_tensor* result = ggml_ssm_conv(session.ctx, padded, taps);
    if (result == nullptr || !session.alloc()) return false;

    // ggml_ssm_conv slides K taps over the ne0 axis; leading zero rows provide
    // the causal history, matching out[t] = sum_j w[c][j] * input[t-K+1+j][c].
    std::vector<float> window(input_bytes / sizeof(float), 0.0f);
    for (int c = 0; c < channels; ++c) {
        for (int t = 0; t < seq; ++t) {
            window[static_cast<std::size_t>(c) * padded_rows + kernel_size - 1 + t] =
                input[static_cast<std::size_t>(t) * channels + c];
        }
    }
    session.set(padded, window.data());
    session.set(taps, kernel);
    if (!session.compute(result)) return false;

    std::vector<float> flat(output_bytes / sizeof(float));
    session.get(result, flat.data());
    for (int t = 0; t < seq; ++t) {
        for (int c = 0; c < channels; ++c) {
            out[static_cast<std::size_t>(t) * channels + c] =
                flat[static_cast<std::size_t>(c) + static_cast<std::size_t>(channels) * t];
        }
    }
    return true;
}

bool gdn(const float* q, const float* k, const float* v, const float* gate, const float* beta,
         int seq, int k_heads, int v_heads, int state_dim, float* out, float* state) {
    if (q == nullptr || k == nullptr || v == nullptr || gate == nullptr || beta == nullptr ||
        out == nullptr || state == nullptr) {
        return false;
    }
    if (seq <= 0 || k_heads <= 0 || v_heads <= 0 || state_dim <= 0) return false;
    if (v_heads % k_heads != 0) return false;

    const std::size_t dim = static_cast<std::size_t>(state_dim);
    const std::size_t state_bytes = static_cast<std::size_t>(v_heads) * dim * dim * sizeof(float);
    const std::size_t output_bytes = static_cast<std::size_t>(seq) * v_heads * dim * sizeof(float);

    Session session;
    if (!session.ok()) return false;

    ggml_context* ctx = session.ctx;
    ggml_tensor* q_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, state_dim, k_heads, seq, 1);
    ggml_tensor* k_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, state_dim, k_heads, seq, 1);
    ggml_tensor* v_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, state_dim, v_heads, seq, 1);
    ggml_tensor* gate_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, v_heads, seq, 1);
    ggml_tensor* beta_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, v_heads, seq, 1);
    ggml_tensor* state_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, state_dim, state_dim, v_heads, 1);

    ggml_tensor* result = ggml_gated_delta_net(ctx, q_t, k_t, v_t, gate_t, beta_t, state_t, 1);
    if (result == nullptr || !session.alloc()) return false;

    // ggml stores the recurrent state transposed: raw[j*S + i] = S[i][j], while
    // the public layout here is row-major S[i][j].
    std::vector<float> state_raw(state_bytes / sizeof(float));
    for (int h = 0; h < v_heads; ++h) {
        for (int i = 0; i < state_dim; ++i) {
            for (int j = 0; j < state_dim; ++j) {
                state_raw[(static_cast<std::size_t>(h) * dim + j) * dim + i] =
                    state[(static_cast<std::size_t>(h) * dim + i) * dim + j];
            }
        }
    }

    session.set(q_t, q);
    session.set(k_t, k);
    session.set(v_t, v);
    session.set(gate_t, gate);
    session.set(beta_t, beta);
    session.set(state_t, state_raw.data());
    if (!session.compute(result)) return false;

    ggml_backend_tensor_get(result, out, 0, output_bytes);

    std::vector<float> final_raw(state_bytes / sizeof(float));
    ggml_backend_tensor_get(result, final_raw.data(), output_bytes, state_bytes);
    for (int h = 0; h < v_heads; ++h) {
        for (int i = 0; i < state_dim; ++i) {
            for (int j = 0; j < state_dim; ++j) {
                state[(static_cast<std::size_t>(h) * dim + i) * dim + j] =
                    final_raw[(static_cast<std::size_t>(h) * dim + j) * dim + i];
            }
        }
    }
    return true;
}

}  // namespace benchmark
