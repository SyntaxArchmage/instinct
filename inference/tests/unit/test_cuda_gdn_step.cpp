#include "kernel/cuda/gdn_step.h"

#include "kernel/cuda/launch.cuh"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {
void check_case(int heads, int key_heads, int key_dim, int value_dim,
                const char* name) {
    const std::size_t state_values =
        static_cast<std::size_t>(heads) * key_dim * value_dim;
    std::vector<float> state = instinct::test::pattern(state_values, 5, 7, 13);
    const std::vector<float> q =
        instinct::test::pattern(static_cast<std::size_t>(key_heads) * key_dim, 3, 1, 11);
    const std::vector<float> k =
        instinct::test::pattern(static_cast<std::size_t>(key_heads) * key_dim, 7, 5, 17);
    const std::vector<float> v =
        instinct::test::pattern(static_cast<std::size_t>(heads) * value_dim, 2, 9, 19);
    const std::vector<float> gate =
        instinct::test::pattern(static_cast<std::size_t>(heads), 1, 3, 7);
    const std::vector<float> beta =
        instinct::test::pattern(static_cast<std::size_t>(heads), 3, 2, 5);

    std::vector<float> expected_state = state;
    std::vector<float> expected_out(static_cast<std::size_t>(heads) * value_dim);
    std::vector<float> scratch(static_cast<std::size_t>(value_dim));
    for (int h = 0; h < heads; ++h) {
        const int kh = h % key_heads;
        instinct::kernel::gdn_step(
            expected_state.data() + static_cast<std::size_t>(h) * key_dim * value_dim,
            q.data() + static_cast<std::size_t>(kh) * key_dim,
            k.data() + static_cast<std::size_t>(kh) * key_dim,
            v.data() + static_cast<std::size_t>(h) * value_dim, gate[h], beta[h],
            key_dim, value_dim, scratch.data(),
            expected_out.data() + static_cast<std::size_t>(h) * value_dim);
    }

    instinct::test::DeviceBuffer device_state;
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_beta;
    instinct::test::DeviceBuffer device_out;
    const std::size_t state_bytes = state.size() * sizeof(float);
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t v_bytes = v.size() * sizeof(float);
    const std::size_t scalar_bytes = gate.size() * sizeof(float);
    CHECK(device_state.allocate(state_bytes));
    CHECK(device_q.allocate(q_bytes));
    CHECK(device_k.allocate(q_bytes));
    CHECK(device_v.allocate(v_bytes));
    CHECK(device_gate.allocate(scalar_bytes));
    CHECK(device_beta.allocate(scalar_bytes));
    CHECK(device_out.allocate(v_bytes));
    CHECK(device_state.upload(state.data(), state_bytes));
    CHECK(device_q.upload(q.data(), q_bytes));
    CHECK(device_k.upload(k.data(), q_bytes));
    CHECK(device_v.upload(v.data(), v_bytes));
    CHECK(device_gate.upload(gate.data(), scalar_bytes));
    CHECK(device_beta.upload(beta.data(), scalar_bytes));

    CHECK(instinct::kernel::cuda::gdn_step(
              static_cast<float*>(device_state.data()),
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()),
              static_cast<const float*>(device_gate.data()),
              static_cast<const float*>(device_beta.data()), heads, key_heads, key_dim,
              value_dim, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);

    std::vector<float> actual_state(state.size());
    std::vector<float> actual_out(expected_out.size());
    CHECK(device_state.download(actual_state.data(), state_bytes));
    CHECK(device_out.download(actual_out.data(), v_bytes));
    instinct::test::expect_close(actual_state, expected_state,
                                 (std::string(name) + " state").c_str(), 1e-5, 1e-5);
    instinct::test::expect_close(actual_out, expected_out,
                                 (std::string(name) + " out").c_str(), 1e-5, 1e-5);
}

// Prints the scan's CPU-vs-GPU error envelope. The chunked WY form changes the
// floating-point association by construction, so it has to converge inside these
// measured numbers instead of having the tolerances loosened for it; the table is
// recorded in 08 section 10.
bool report_envelope(const std::vector<float>& actual,
                     const std::vector<float>& expected, const char* label) {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
            finite = false;
        }
        const double diff = std::fabs(static_cast<double>(actual[i]) - expected[i]);
        if (diff > max_abs) max_abs = diff;
        const double denom = std::fabs(static_cast<double>(expected[i]));
        if (denom > 0.0 && diff / denom > max_rel) max_rel = diff / denom;
    }
    std::printf("scan envelope %-30s max_abs=%.3e max_rel=%.3e finite=%s\n", label,
                max_abs, max_rel, finite ? "yes" : "no");
    return finite;
}

// The serial scan over `tokens` steps on the shape families the chunked form must
// cover, against the CPU reference applied once per token.
void check_scan_envelope(int heads, int key_heads, int key_dim, int value_dim,
                         int tokens, const char* name, bool assert_close,
                         bool deployed_inputs = false) {
    const std::size_t state_values =
        static_cast<std::size_t>(heads) * key_dim * value_dim;
    const std::size_t qk_values =
        static_cast<std::size_t>(tokens) * key_heads * key_dim;
    const std::size_t v_values =
        static_cast<std::size_t>(tokens) * heads * value_dim;
    std::vector<float> state = instinct::test::pattern(state_values, 5, 7, 13);
    const std::vector<float> q = instinct::test::pattern(qk_values, 3, 1, 11);
    std::vector<float> k = instinct::test::pattern(qk_values, 7, 5, 17);
    const std::vector<float> v = instinct::test::pattern(v_values, 2, 9, 19);
    std::vector<float> gate = instinct::test::pattern(
        static_cast<std::size_t>(tokens) * heads, 1, 3, 7);
    std::vector<float> beta =
        instinct::test::pattern(static_cast<std::size_t>(tokens) * heads, 3, 2, 5);
    if (deployed_inputs) {
        // The deployed GDN l2-normalizes k per key head, gates with positive
        // sigmoid beta, and keeps state across the window. Mirror that here so
        // the long audit is stable and measures accumulation, not a sawtooth
        // pattern's anti-contractive stress trajectory.
        for (int t = 0; t < tokens; ++t) {
            instinct::kernel::l2_normalize_heads(
                k.data() + static_cast<std::size_t>(t) * key_heads * key_dim,
                key_heads, key_dim, 1e-6f);
        }
        for (float& value : beta) value = 0.25f - 0.25f * value;
        for (float& value : gate) value *= 0.1f;
    }

    std::vector<float> expected_state = state;
    std::vector<float> expected_out(v_values);
    std::vector<float> scratch(static_cast<std::size_t>(value_dim));
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int kh = h % key_heads;
            const std::size_t qk_row =
                (static_cast<std::size_t>(t) * key_heads + kh) * key_dim;
            const std::size_t v_row =
                (static_cast<std::size_t>(t) * heads + h) * value_dim;
            instinct::kernel::gdn_step(
                expected_state.data() +
                    static_cast<std::size_t>(h) * key_dim * value_dim,
                q.data() + qk_row, k.data() + qk_row, v.data() + v_row,
                gate[static_cast<std::size_t>(t) * heads + h],
                beta[static_cast<std::size_t>(t) * heads + h], key_dim, value_dim,
                scratch.data(), expected_out.data() + v_row);
        }
    }

    instinct::test::DeviceBuffer device_state;
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_beta;
    instinct::test::DeviceBuffer device_out;
    CHECK(device_state.allocate(state.size() * sizeof(float)));
    CHECK(device_q.allocate(q.size() * sizeof(float)));
    CHECK(device_k.allocate(k.size() * sizeof(float)));
    CHECK(device_v.allocate(v.size() * sizeof(float)));
    CHECK(device_gate.allocate(gate.size() * sizeof(float)));
    CHECK(device_beta.allocate(beta.size() * sizeof(float)));
    CHECK(device_out.allocate(v.size() * sizeof(float)));
    CHECK(device_state.upload(state.data(), state.size() * sizeof(float)));
    CHECK(device_q.upload(q.data(), q.size() * sizeof(float)));
    CHECK(device_k.upload(k.data(), k.size() * sizeof(float)));
    CHECK(device_v.upload(v.data(), v.size() * sizeof(float)));
    CHECK(device_gate.upload(gate.data(), gate.size() * sizeof(float)));
    CHECK(device_beta.upload(beta.data(), beta.size() * sizeof(float)));
    CHECK(instinct::kernel::cuda::gdn_scan(
              static_cast<float*>(device_state.data()),
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()),
              static_cast<const float*>(device_gate.data()),
              static_cast<const float*>(device_beta.data()), tokens, heads,
              key_heads, key_dim, value_dim, key_heads * key_dim,
              heads * value_dim, heads * value_dim,
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual_state(state.size());
    std::vector<float> actual_out(v_values);
    CHECK(device_state.download(actual_state.data(), state.size() * sizeof(float)));
    CHECK(device_out.download(actual_out.data(), v_values * sizeof(float)));
    CHECK(report_envelope(actual_state, expected_state,
                          (std::string(name) + " state").c_str()));
    CHECK(report_envelope(actual_out, expected_out,
                          (std::string(name) + " out").c_str()));
    // The small shapes hold the tight envelope (the 27B shape has no tight
    // target, so it is only reported and generation parity decides it).
    if (assert_close) {
        instinct::test::expect_close(actual_state, expected_state,
                                     (std::string(name) + " state").c_str(), 1e-5,
                                     1e-5);
        instinct::test::expect_close(actual_out, expected_out,
                                     (std::string(name) + " out").c_str(), 1e-5,
                                     1e-5);
    }
}

// The chunked WY form of the same recurrence, written as executable algebra so
// the CUDA slice has a validated target rather than a prose description. For one
// head over C tokens, with P_t the cumulative decay (P_0 = 1) and sv_t = v_t/P_t,
// the normalised state Sh_t = S_t/P_t follows the decay-free delta rule
//   Sh_t = Sh_{t-1} + k_t g_t^T,   g_t = beta_t (sv_t - Sh_{t-1}^T k_t),
// so the chunk solves one C x C unit-lower-triangular system
//   (I + L) g = b,  L[t][s] = beta_t (k_s . k_t),  b_t = beta_t (sv_t - S0^T k_t),
// and then
//   out_t = (P_t / sqrt(K)) (S0^T q_t + sum_{s<=t} (k_s . q_t) g_s),
//   S_C   = P_C (S0 + sum_t k_t g_t^T).
// L and the coefficient matrix are column-independent, which is why the kernel
// slices can solve them once per (head, chunk) and run every column through them.
void check_chunked_reference() {
    constexpr int kKeyDim = 4;
    constexpr int kValueDim = 8;
    constexpr int kTokens = 4;
    const std::size_t state_values =
        static_cast<std::size_t>(kKeyDim) * kValueDim;
    std::vector<float> state = instinct::test::pattern(state_values, 5, 7, 13);
    const std::vector<float> q =
        instinct::test::pattern(static_cast<std::size_t>(kTokens) * kKeyDim, 3, 1, 11);
    const std::vector<float> k =
        instinct::test::pattern(static_cast<std::size_t>(kTokens) * kKeyDim, 7, 5, 17);
    const std::vector<float> v =
        instinct::test::pattern(static_cast<std::size_t>(kTokens) * kValueDim, 2, 9, 19);
    const std::vector<float> gate = instinct::test::pattern(kTokens, 1, 3, 7);
    const std::vector<float> beta = instinct::test::pattern(kTokens, 3, 2, 5);

    // Reference: the per-token CPU recurrence, one call per token.
    std::vector<float> ref_state = state;
    std::vector<float> ref_out(static_cast<std::size_t>(kTokens) * kValueDim);
    std::vector<float> scratch(kValueDim);
    for (int t = 0; t < kTokens; ++t) {
        instinct::kernel::gdn_step(
            ref_state.data(), q.data() + static_cast<std::size_t>(t) * kKeyDim,
            k.data() + static_cast<std::size_t>(t) * kKeyDim,
            v.data() + static_cast<std::size_t>(t) * kValueDim, gate[t], beta[t],
            kKeyDim, kValueDim, scratch.data(),
            ref_out.data() + static_cast<std::size_t>(t) * kValueDim);
    }

    // Chunked: cumulative decay, the triangular solve, then outputs and state.
    std::vector<float> P(kTokens);
    std::vector<float> sv(static_cast<std::size_t>(kTokens) * kValueDim);
    float running = 1.0f;
    for (int t = 0; t < kTokens; ++t) {
        running *= std::exp(gate[t]);
        P[t] = running;
    }
    std::vector<float> g(static_cast<std::size_t>(kTokens) * kValueDim, 0.0f);
    std::vector<float> chunk_state = state;
    std::vector<float> chunk_out(static_cast<std::size_t>(kTokens) * kValueDim);
    for (int j = 0; j < kValueDim; ++j) {
        for (int t = 0; t < kTokens; ++t) sv[t * kValueDim + j] = v[t * kValueDim + j] / P[t];
        float rhs[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            float u = 0.0f;
            for (int i = 0; i < kKeyDim; ++i) u += state[i * kValueDim + j] * k[t * kKeyDim + i];
            rhs[t] = beta[t] * (sv[t * kValueDim + j] - u);
        }
        float solution[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            float value = rhs[t];
            for (int s = 0; s < t; ++s) {
                float dot = 0.0f;
                for (int i = 0; i < kKeyDim; ++i) {
                    dot += k[s * kKeyDim + i] * k[t * kKeyDim + i];
                }
                value -= beta[t] * dot * solution[s];
            }
            solution[t] = value;
        }
        for (int t = 0; t < kTokens; ++t) g[t * kValueDim + j] = solution[t];
    }
    for (int t = 0; t < kTokens; ++t) {
        const float scale =
            P[t] / std::sqrt(static_cast<float>(kKeyDim));
        for (int j = 0; j < kValueDim; ++j) {
            float acc = 0.0f;
            for (int i = 0; i < kKeyDim; ++i) acc += state[i * kValueDim + j] * q[t * kKeyDim + i];
            for (int s = 0; s <= t; ++s) {
                float dot = 0.0f;
                for (int i = 0; i < kKeyDim; ++i) {
                    dot += k[s * kKeyDim + i] * q[t * kKeyDim + i];
                }
                acc += dot * g[s * kValueDim + j];
            }
            chunk_out[t * kValueDim + j] = acc * scale;
        }
    }
    for (int i = 0; i < kKeyDim; ++i) {
        for (int j = 0; j < kValueDim; ++j) {
            float acc = state[i * kValueDim + j];
            for (int t = 0; t < kTokens; ++t) {
                acc += k[t * kKeyDim + i] * g[t * kValueDim + j];
            }
            chunk_state[i * kValueDim + j] = acc * P[kTokens - 1];
        }
    }

    // Compare the chunked form with the per-token reference: this is the numeric
    // contract the CUDA slice will be held to on the small shapes.
    instinct::test::expect_close(chunk_state, ref_state, "chunked wy state", 2e-5,
                                 2e-5);
    instinct::test::expect_close(chunk_out, ref_out, "chunked wy out", 2e-5, 2e-5);
}

// One-token grouped decode scan must be the serial scan's bitwise drop-in for
// every sequence: the key-reload non-resident path keeps the same per-cell
// update order, and the full/partial column groups and grouped key heads keep
// the same state/out values as gdn_scan(tokens = 1).
void check_scan_batch_case(int batch, int heads, int key_heads, int key_dim,
                           int value_dim, const char* name) {
    const std::size_t state_values =
        static_cast<std::size_t>(batch) * heads * key_dim * value_dim;
    const std::size_t qk_row = static_cast<std::size_t>(key_heads) * key_dim;
    const std::size_t v_row = static_cast<std::size_t>(heads) * value_dim;
    const std::size_t scalar_row = static_cast<std::size_t>(heads);
    const std::vector<float> initial_state =
        instinct::test::pattern(state_values, 5, 7, 13);
    const std::vector<float> q =
        instinct::test::pattern(static_cast<std::size_t>(batch) * qk_row, 3, 1,
                                11);
    const std::vector<float> k =
        instinct::test::pattern(static_cast<std::size_t>(batch) * qk_row, 7, 5,
                                17);
    const std::vector<float> v =
        instinct::test::pattern(static_cast<std::size_t>(batch) * v_row, 2, 9,
                                19);
    const std::vector<float> gate =
        instinct::test::pattern(static_cast<std::size_t>(batch) * scalar_row, 1,
                                3, 7);
    const std::vector<float> beta =
        instinct::test::pattern(static_cast<std::size_t>(batch) * scalar_row, 3,
                                2, 5);
    const std::size_t sequence_state = state_values / batch;
    const std::size_t state_bytes = sequence_state * sizeof(float);
    const std::size_t out_bytes = static_cast<std::size_t>(batch) * v_row *
                                  sizeof(float);
    const std::size_t row_bytes = v_row * sizeof(float);

    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_beta;
    instinct::test::DeviceBuffer device_out;
    instinct::test::DeviceBuffer device_batch_state[batch];
    instinct::test::DeviceBuffer device_serial_state;
    instinct::test::DeviceBuffer device_serial_out;
    CHECK(device_q.allocate(q.size() * sizeof(float)));
    CHECK(device_k.allocate(k.size() * sizeof(float)));
    CHECK(device_v.allocate(v.size() * sizeof(float)));
    CHECK(device_gate.allocate(gate.size() * sizeof(float)));
    CHECK(device_beta.allocate(beta.size() * sizeof(float)));
    CHECK(device_out.allocate(out_bytes));
    CHECK(device_serial_state.allocate(v_row * key_dim * sizeof(float)));
    CHECK(device_serial_out.allocate(row_bytes));
    CHECK(device_q.upload(q.data(), q.size() * sizeof(float)));
    CHECK(device_k.upload(k.data(), k.size() * sizeof(float)));
    CHECK(device_v.upload(v.data(), v.size() * sizeof(float)));
    CHECK(device_gate.upload(gate.data(), gate.size() * sizeof(float)));
    CHECK(device_beta.upload(beta.data(), beta.size() * sizeof(float)));
    float* state_ptrs[batch];
    for (int index = 0; index < batch; ++index) {
        CHECK(device_batch_state[index].allocate(state_bytes));
        CHECK(device_batch_state[index].upload(
            initial_state.data() + static_cast<std::size_t>(index) *
                                       sequence_state,
            state_bytes));
        state_ptrs[index] =
            static_cast<float*>(device_batch_state[index].data());
    }
    const auto* q_ptr = static_cast<const float*>(device_q.data());
    const auto* k_ptr = static_cast<const float*>(device_k.data());
    const auto* v_ptr = static_cast<const float*>(device_v.data());
    const auto* gate_ptr = static_cast<const float*>(device_gate.data());
    const auto* beta_ptr = static_cast<const float*>(device_beta.data());
    auto* batch_out = static_cast<float*>(device_out.data());
    CHECK(instinct::kernel::cuda::gdn_scan_batch(
              state_ptrs, q_ptr, k_ptr, v_ptr, gate_ptr, beta_ptr, batch, 1,
              heads, key_heads, key_dim, value_dim, key_heads * key_dim,
              heads * value_dim, heads * value_dim, batch_out) ==
          instinct::kernel::cuda::Status::Ok);

    std::vector<float> expected_state(sequence_state);
    std::vector<float> expected_out(v_row);
    std::vector<float> batch_out_values(
        static_cast<std::size_t>(batch) * v_row);
    CHECK(device_out.download(batch_out_values.data(), out_bytes));
    for (int index = 0; index < batch; ++index) {
        const std::size_t state_offset =
            static_cast<std::size_t>(index) * sequence_state;
        CHECK(device_serial_state.upload(initial_state.data() + state_offset,
                                         sequence_state * sizeof(float)));
        const std::size_t qk_offset = static_cast<std::size_t>(index) * qk_row;
        const std::size_t v_offset = static_cast<std::size_t>(index) * v_row;
        const std::size_t scalar_offset =
            static_cast<std::size_t>(index) * scalar_row;
        CHECK(instinct::kernel::cuda::gdn_scan(
                  static_cast<float*>(device_serial_state.data()),
                  q_ptr + qk_offset, k_ptr + qk_offset, v_ptr + v_offset,
                  gate_ptr + scalar_offset, beta_ptr + scalar_offset, 1, heads,
                  key_heads, key_dim, value_dim, key_heads * key_dim,
                  heads * value_dim, heads * value_dim,
                  static_cast<float*>(device_serial_out.data())) ==
              instinct::kernel::cuda::Status::Ok);
        CHECK(device_serial_state.download(expected_state.data(),
                                           sequence_state * sizeof(float)));
        CHECK(device_serial_out.download(expected_out.data(), row_bytes));
        std::vector<float> actual_state(sequence_state);
        std::vector<float> actual_out(v_row);
        CHECK(device_batch_state[index].download(actual_state.data(),
                                                 sequence_state * sizeof(float)));
        for (std::size_t i = 0; i < v_row; ++i) {
            actual_out[i] = batch_out_values[v_offset + i];
        }
        std::size_t state_bad = 0;
        for (std::size_t i = 0; i < sequence_state; ++i) {
            if (actual_state[i] != expected_state[i]) ++state_bad;
        }
        std::size_t out_bad = 0;
        for (std::size_t i = 0; i < v_row; ++i) {
            if (actual_out[i] != expected_out[i]) ++out_bad;
        }
        if (state_bad != 0 || out_bad != 0) {
            std::printf("%s sequence %d bitwise mismatch: state=%zu out=%zu\n",
                        name, index, state_bad, out_bad);
        }
        CHECK(state_bad == 0);
        CHECK(out_bad == 0);
    }
}

// The 9B deployed one-token decode scan (32 value heads, 16 key heads, 128x128
// state, qk/v strides 8192 = conv_channels, out stride 4096 = d_inner): the
// tokens == 1 launch runs the chunked=false body (2 KB shared partials/sums, no
// quad/pair arrays), so it must stay bitwise with the contiguous-stride
// gdn_scan(tokens = 1) on the same values.
void check_scan_9b_strided() {
    constexpr int kHeads = 32;
    constexpr int kKeyHeads = 16;
    constexpr int kKeyDim = 128;
    constexpr int kValueDim = 128;
    constexpr int kQkStride = 8192;   // conv_channels
    constexpr int kVStride = 8192;
    constexpr int kOutStride = 4096;  // d_inner
    const std::size_t state_values =
        static_cast<std::size_t>(kHeads) * kKeyDim * kValueDim;
    const std::vector<float> state =
        instinct::test::pattern(state_values, 5, 7, 13);
    const std::vector<float> q =
        instinct::test::pattern(static_cast<std::size_t>(kKeyHeads) * kKeyDim,
                                3, 1, 11);
    const std::vector<float> k =
        instinct::test::pattern(static_cast<std::size_t>(kKeyHeads) * kKeyDim,
                                7, 5, 17);
    const std::vector<float> v =
        instinct::test::pattern(static_cast<std::size_t>(kHeads) * kValueDim,
                                2, 9, 19);
    const std::vector<float> gate =
        instinct::test::pattern(static_cast<std::size_t>(kHeads), 1, 3, 7);
    const std::vector<float> beta =
        instinct::test::pattern(static_cast<std::size_t>(kHeads), 3, 2, 5);
    // Strided q/k/v rows with a padding tail; the out row is padded to 4096.
    std::vector<float> q_strided(static_cast<std::size_t>(kQkStride), 0.0f);
    std::vector<float> k_strided(static_cast<std::size_t>(kQkStride), 0.0f);
    std::vector<float> v_strided(static_cast<std::size_t>(kVStride), 0.0f);
    std::copy(q.begin(), q.end(), q_strided.begin());
    std::copy(k.begin(), k.end(), k_strided.begin());
    std::copy(v.begin(), v.end(), v_strided.begin());
    instinct::test::DeviceBuffer device_q_strided;
    instinct::test::DeviceBuffer device_k_strided;
    instinct::test::DeviceBuffer device_v_strided;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_beta;
    instinct::test::DeviceBuffer device_state[2];
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_out[2];
    CHECK(device_q_strided.allocate(q_strided.size() * sizeof(float)));
    CHECK(device_k_strided.allocate(k_strided.size() * sizeof(float)));
    CHECK(device_v_strided.allocate(v_strided.size() * sizeof(float)));
    CHECK(device_q.allocate(q.size() * sizeof(float)));
    CHECK(device_k.allocate(k.size() * sizeof(float)));
    CHECK(device_v.allocate(v.size() * sizeof(float)));
    CHECK(device_gate.allocate(gate.size() * sizeof(float)));
    CHECK(device_beta.allocate(beta.size() * sizeof(float)));
    CHECK(device_out[0].allocate(static_cast<std::size_t>(kOutStride) *
                                 sizeof(float)));
    CHECK(device_out[1].allocate(v.size() * sizeof(float)));
    CHECK(device_q_strided.upload(q_strided.data(),
                                  q_strided.size() * sizeof(float)));
    CHECK(device_k_strided.upload(k_strided.data(),
                                  k_strided.size() * sizeof(float)));
    CHECK(device_v_strided.upload(v_strided.data(),
                                  v_strided.size() * sizeof(float)));
    CHECK(device_q.upload(q.data(), q.size() * sizeof(float)));
    CHECK(device_k.upload(k.data(), k.size() * sizeof(float)));
    CHECK(device_v.upload(v.data(), v.size() * sizeof(float)));
    CHECK(device_gate.upload(gate.data(), gate.size() * sizeof(float)));
    CHECK(device_beta.upload(beta.data(), beta.size() * sizeof(float)));
    for (int index = 0; index < 2; ++index) {
        CHECK(device_state[index].allocate(state.size() * sizeof(float)));
        CHECK(device_state[index].upload(state.data(),
                                         state.size() * sizeof(float)));
    }
    const auto* q_s = static_cast<const float*>(device_q_strided.data());
    const auto* k_s = static_cast<const float*>(device_k_strided.data());
    const auto* v_s = static_cast<const float*>(device_v_strided.data());
    CHECK(instinct::kernel::cuda::gdn_scan(
              static_cast<float*>(device_state[0].data()), q_s, k_s, v_s,
              static_cast<const float*>(device_gate.data()),
              static_cast<const float*>(device_beta.data()), 1, kHeads,
              kKeyHeads, kKeyDim, kValueDim, kQkStride, kVStride, kOutStride,
              static_cast<float*>(device_out[0].data())) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(instinct::kernel::cuda::gdn_scan(
              static_cast<float*>(device_state[1].data()),
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()),
              static_cast<const float*>(device_gate.data()),
              static_cast<const float*>(device_beta.data()), 1, kHeads,
              kKeyHeads, kKeyDim, kValueDim, kKeyHeads * kKeyDim,
              kHeads * kValueDim, kHeads * kValueDim,
              static_cast<float*>(device_out[1].data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> state_strided(state.size());
    std::vector<float> state_contiguous(state.size());
    std::vector<float> out_strided(kOutStride);
    std::vector<float> out_contiguous(v.size());
    CHECK(device_state[0].download(state_strided.data(),
                                   state.size() * sizeof(float)));
    CHECK(device_state[1].download(state_contiguous.data(),
                                   state.size() * sizeof(float)));
    CHECK(device_out[0].download(out_strided.data(),
                                 out_strided.size() * sizeof(float)));
    CHECK(device_out[1].download(out_contiguous.data(),
                                 out_contiguous.size() * sizeof(float)));
    const bool state_bitwise = std::memcmp(state_strided.data(),
                                           state_contiguous.data(),
                                           state.size() * sizeof(float)) == 0;
    const bool out_bitwise =
        std::memcmp(out_strided.data(), out_contiguous.data(),
                    v.size() * sizeof(float)) == 0;
    std::printf("gdn scan 9B strided decode: state=%s out=%s\n",
                state_bitwise ? "bitwise" : "DIFF",
                out_bitwise ? "bitwise" : "DIFF");
    CHECK(state_bitwise);
    CHECK(out_bitwise);
}

void check_gdn_step() {
    check_case(2, 2, 4, 8, "cuda gdn_step partial block");
    check_case(6, 2, 4, 8, "cuda gdn_step grouped key heads");
    check_case(2, 2, 2, 512, "cuda gdn_step value_dim cap");
    check_case(2, 2, 8, 100, "cuda gdn_step partial column group");
    check_case(48, 16, 128, 128, "cuda gdn_step 27B shape");
    check_case(32, 16, 128, 128, "cuda gdn_step 9B shape");
    check_scan_9b_strided();
    for (int batch : {1, 2, 3, 4, 8}) {
        check_scan_batch_case(batch, 48, 16, 128, 128,
                              "cuda gdn_scan_batch 27B shape");
    }
    check_scan_batch_case(1, 32, 16, 128, 128,
                          "cuda gdn_scan_batch 9B shape");
    check_scan_batch_case(4, 4, 2, 128, 100,
                          "cuda gdn_scan_batch partial column group");
    check_scan_batch_case(4, 6, 2, 4, 8,
                          "cuda gdn_scan_batch grouped key heads");

    // Token matrix: 2 and 8 are pure pairs, 3/5/7 exercise the odd tail the
    // chunked path hands to its serial step (and the pair/tail interleaving).
    const int audit_tokens[] = {2, 3, 5, 7, 8};
    struct AuditShape {
        int heads;
        int key_heads;
        int key_dim;
        int value_dim;
        const char* name;
    };
    const AuditShape shapes[] = {
        {2, 2, 4, 8, "partial block"},
        {6, 2, 4, 8, "grouped key heads"},
        {2, 2, 2, 512, "value_dim cap"},
        {2, 2, 8, 100, "partial column group"},
    };
    for (const auto& shape : shapes) {
        for (const int tokens : audit_tokens) {
            check_scan_envelope(shape.heads, shape.key_heads, shape.key_dim,
                                shape.value_dim, tokens,
                                (std::string(shape.name) + " tokens " +
                                 std::to_string(tokens)).c_str(), true);
        }
    }
    // The 27B shape reports both a pure-pair run and one that ends in the odd
    // tail; its envelope is recorded, not asserted.
    check_scan_envelope(48, 16, 128, 128, 8, "27B shape tokens 8", false);
    check_scan_envelope(48, 16, 128, 128, 3, "27B shape tokens 3", false);
    // Deployed-regime audit: normalized k, positive beta and long state memory
    // over the whole 128-token prefill chunk; the report must stay finite.
    check_scan_envelope(48, 16, 128, 128, 128, "27B shape tokens 128", false,
                        /*deployed_inputs=*/true);

    // The executable chunked-WY reference the CUDA slice will be held to.
    check_chunked_reference();

    instinct::test::DeviceBuffer device;
    CHECK(device.allocate(32 * sizeof(float)));
    const float* pointer = static_cast<const float*>(device.data());
    float* state = static_cast<float*>(device.data());
    float* out = static_cast<float*>(device.data());
    using instinct::kernel::cuda::Status;
    auto expect_error = [&](float* s, const float* q, const float* k, const float* v,
                            const float* gate, const float* beta, int heads,
                            int key_heads, int key_dim, int value_dim, float* o) {
        CHECK(instinct::kernel::cuda::gdn_step(s, q, k, v, gate, beta, heads, key_heads,
                                               key_dim, value_dim, o) == Status::Error);
    };
    expect_error(nullptr, pointer, pointer, pointer, pointer, pointer, 1, 1, 4, 8, out);
    expect_error(state, nullptr, pointer, pointer, pointer, pointer, 1, 1, 4, 8, out);
    expect_error(state, pointer, nullptr, pointer, pointer, pointer, 1, 1, 4, 8, out);
    expect_error(state, pointer, pointer, nullptr, pointer, pointer, 1, 1, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, nullptr, pointer, 1, 1, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, nullptr, 1, 1, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 1, 1, 4, 8, nullptr);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 0, 1, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 1, 0, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 3, 2, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 1, 1, 0, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 1, 1, 4, 0, out);
}

// Warm-cache scan timing at the 27B shape (48 value heads, 16 key heads,
// key_dim/value_dim 128): batch > 1 times the group decode kernel (one token
// per sequence); batch == 1 times the serial kernel, tokens=1 being B=1 decode
// and tokens>1 a prefill chunk.
void time_gdn_scan(int tokens, int batch) {
    constexpr int heads = 48;
    constexpr int key_heads = 16;
    constexpr int key_dim = 128;
    constexpr int value_dim = 128;
    const std::size_t rows = static_cast<std::size_t>(batch) * tokens;
    const auto q = instinct::test::pattern(rows * key_heads * key_dim, 3, 1, 11);
    const auto k = instinct::test::pattern(rows * key_heads * key_dim, 7, 5, 17);
    const auto v = instinct::test::pattern(rows * heads * value_dim, 2, 9, 19);
    const auto gate = instinct::test::pattern(rows * heads, 1, 3, 7);
    const auto beta = instinct::test::pattern(rows * heads, 3, 2, 5);
    const auto state =
        instinct::test::pattern(static_cast<std::size_t>(heads) * key_dim * value_dim,
                                5, 7, 13);
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_beta;
    instinct::test::DeviceBuffer device_out;
    instinct::test::DeviceBuffer device_state[batch];
    float* state_ptrs[batch];
    CHECK(device_q.allocate(q.size() * sizeof(float)));
    CHECK(device_k.allocate(k.size() * sizeof(float)));
    CHECK(device_v.allocate(v.size() * sizeof(float)));
    CHECK(device_gate.allocate(gate.size() * sizeof(float)));
    CHECK(device_beta.allocate(beta.size() * sizeof(float)));
    CHECK(device_out.allocate(v.size() * sizeof(float)));
    CHECK(device_q.upload(q.data(), q.size() * sizeof(float)));
    CHECK(device_k.upload(k.data(), k.size() * sizeof(float)));
    CHECK(device_v.upload(v.data(), v.size() * sizeof(float)));
    CHECK(device_gate.upload(gate.data(), gate.size() * sizeof(float)));
    CHECK(device_beta.upload(beta.data(), beta.size() * sizeof(float)));
    for (int index = 0; index < batch; ++index) {
        CHECK(device_state[index].allocate(state.size() * sizeof(float)));
        CHECK(device_state[index].upload(state.data(), state.size() * sizeof(float)));
        state_ptrs[index] = static_cast<float*>(device_state[index].data());
    }
    const auto* q_ptr = static_cast<const float*>(device_q.data());
    const auto* k_ptr = static_cast<const float*>(device_k.data());
    const auto* v_ptr = static_cast<const float*>(device_v.data());
    const auto* gate_ptr = static_cast<const float*>(device_gate.data());
    const auto* beta_ptr = static_cast<const float*>(device_beta.data());
    auto* out_ptr = static_cast<float*>(device_out.data());
    const auto run = [&] {
        if (batch > 1) {
            return instinct::kernel::cuda::gdn_scan_batch(
                state_ptrs, q_ptr, k_ptr, v_ptr, gate_ptr, beta_ptr, batch,
                tokens, heads, key_heads, key_dim, value_dim,
                key_heads * key_dim, heads * value_dim, heads * value_dim,
                out_ptr);
        }
        return instinct::kernel::cuda::gdn_scan(
            state_ptrs[0], q_ptr, k_ptr, v_ptr, gate_ptr, beta_ptr, tokens,
            heads, key_heads, key_dim, value_dim, key_heads * key_dim,
            heads * value_dim, heads * value_dim, out_ptr);
    };
    // DeferSync: the shim otherwise synchronizes inside the timed window.
    instinct::kernel::cuda::DeferSync defer;
    for (int warmup = 0; warmup < 2; ++warmup) {
        CHECK(run() == instinct::kernel::cuda::Status::Ok);
    }
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start) == cudaSuccess);
    CHECK(cudaEventCreate(&stop) == cudaSuccess);
    CHECK(cudaEventRecord(start) == cudaSuccess);
    constexpr int kReps = 10;
    for (int rep = 0; rep < kReps; ++rep) {
        CHECK(run() == instinct::kernel::cuda::Status::Ok);
    }
    CHECK(cudaEventRecord(stop) == cudaSuccess);
    CHECK(cudaEventSynchronize(stop) == cudaSuccess);
    CHECK(defer.finish(instinct::kernel::cuda::Status::Ok) ==
          instinct::kernel::cuda::Status::Ok);
    float elapsed_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop) == cudaSuccess);
    std::printf("gdn scan 27B tokens=%d batch=%d: %.1f us/call\n", tokens, batch,
                elapsed_ms * 1000.0f / kReps);
    CHECK(cudaEventDestroy(start) == cudaSuccess);
    CHECK(cudaEventDestroy(stop) == cudaSuccess);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA gdn_step", [] {
        check_gdn_step();
        time_gdn_scan(1, 8);
        time_gdn_scan(1, 1);
        time_gdn_scan(32, 1);
        time_gdn_scan(128, 1);
    });
}
