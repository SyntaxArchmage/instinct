#include "kernel/cuda/attention.h"

#include "kernel/cuda/batch_limits.h"

#include "kernel/cuda/elementwise.h"
#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/q8_workspace.cuh"
#include "kernel/cuda/rms_norm.h"
#include "kernel/cuda/rope.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
struct Case {
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> expected;
};

Case make_case(int q_len, int kv_len, int heads, int kv_heads, int head_dim) {
    const std::size_t q_values =
        static_cast<std::size_t>(q_len) * heads * head_dim;
    const std::size_t kv_values =
        static_cast<std::size_t>(kv_len) * kv_heads * head_dim;
    Case result;
    result.q = instinct::test::pattern(q_values, 5, 7, 13);
    result.k = instinct::test::pattern(kv_values, 3, 11, 17);
    result.v = instinct::test::pattern(kv_values, 7, 2, 19);
    result.expected.resize(q_values);
    std::vector<float> scratch(static_cast<std::size_t>(kv_len));
    instinct::kernel::attention(result.q.data(), result.k.data(), result.v.data(),
                                q_len, kv_len, heads, kv_heads, head_dim,
                                scratch.data(), result.expected.data());
    return result;
}

void expect_out(instinct::test::DeviceBuffer& device_out,
                const std::vector<float>& expected, const char* name) {
    std::vector<float> actual(expected.size());
    const std::size_t bytes = expected.size() * sizeof(float);
    CHECK(device_out.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name);
}

void check_case(int q_len, int kv_len, int heads, int kv_heads, int head_dim,
                const char* name, instinct::test::DeviceBuffer& device_q,
                instinct::test::DeviceBuffer& device_k,
                instinct::test::DeviceBuffer& device_v,
                instinct::test::DeviceBuffer& device_out) {
    const Case c = make_case(q_len, kv_len, heads, kv_heads, head_dim);
    const std::size_t q_bytes = c.q.size() * sizeof(float);
    const std::size_t kv_bytes = c.k.size() * sizeof(float);
    CHECK(device_q.upload(c.q.data(), q_bytes));
    CHECK(device_k.upload(c.k.data(), kv_bytes));
    CHECK(device_v.upload(c.v.data(), kv_bytes));
    CHECK(instinct::kernel::cuda::attention(
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()), q_len, kv_len, heads,
              kv_heads, head_dim, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    expect_out(device_out, c.expected, name);
}

void check_split(int kv_len, int heads, int kv_heads, int head_dim, int splits,
                 const char* name) {
    const Case c = make_case(1, kv_len, heads, kv_heads, head_dim);
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_out;
    instinct::test::DeviceBuffer device_partials;
    const std::size_t q_bytes = c.q.size() * sizeof(float);
    const std::size_t kv_bytes = c.k.size() * sizeof(float);
    const std::size_t partial_bytes =
        instinct::kernel::cuda::attention_split_scratch(heads, splits, head_dim) *
        sizeof(float);
    CHECK(device_q.allocate(q_bytes));
    CHECK(device_k.allocate(kv_bytes));
    CHECK(device_v.allocate(kv_bytes));
    CHECK(device_out.allocate(q_bytes));
    CHECK(device_partials.allocate(partial_bytes));
    CHECK(device_q.upload(c.q.data(), q_bytes));
    CHECK(device_k.upload(c.k.data(), kv_bytes));
    CHECK(device_v.upload(c.v.data(), kv_bytes));
    CHECK(instinct::kernel::cuda::attention_split(
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()), kv_len, heads, kv_heads,
              head_dim, splits, static_cast<float*>(device_partials.data()),
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    expect_out(device_out, c.expected, name);
}

// The gated q8 combine path must produce the same gated attn row and q8
// workspace values/scales bitwise with attention_split followed by
// sigmoid_mul_strided_q8.
void check_split_q8(int kv_len, int heads, int kv_heads, int head_dim, int splits,
                    const char* name) {
    using Status = instinct::kernel::cuda::Status;
    const auto q = instinct::test::pattern(
        static_cast<std::size_t>(heads) * head_dim, 5, 7, 13);
    const auto k = instinct::test::pattern(
        static_cast<std::size_t>(kv_len) * kv_heads * head_dim, 3, 11, 17);
    const auto v = instinct::test::pattern(
        static_cast<std::size_t>(kv_len) * kv_heads * head_dim, 7, 2, 19);
    const int gate_stride = 2 * head_dim;
    const auto gate_plane = instinct::test::pattern(
        static_cast<std::size_t>(heads) * gate_stride, 9, 4, 23);
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t partial_bytes =
        instinct::kernel::cuda::attention_split_scratch(heads, splits, head_dim) *
        sizeof(float);
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_partials;
    instinct::test::DeviceBuffer device_ref;
    instinct::test::DeviceBuffer device_fused;
    CHECK(device_q.allocate(q_bytes));
    CHECK(device_k.allocate(k.size() * sizeof(float)));
    CHECK(device_v.allocate(v.size() * sizeof(float)));
    CHECK(device_gate.allocate(gate_plane.size() * sizeof(float)));
    CHECK(device_partials.allocate(partial_bytes));
    CHECK(device_ref.allocate(q_bytes));
    CHECK(device_fused.allocate(q_bytes));
    CHECK(device_q.upload(q.data(), q_bytes));
    CHECK(device_k.upload(k.data(), k.size() * sizeof(float)));
    CHECK(device_v.upload(v.data(), v.size() * sizeof(float)));
    CHECK(device_gate.upload(gate_plane.data(),
                             gate_plane.size() * sizeof(float)));
    const auto* q_ptr = static_cast<const float*>(device_q.data());
    const auto* k_ptr = static_cast<const float*>(device_k.data());
    const auto* v_ptr = static_cast<const float*>(device_v.data());
    const auto* gate_ptr =
        static_cast<const float*>(device_gate.data()) + head_dim;
    float* partials = static_cast<float*>(device_partials.data());
    float* ref_ptr = static_cast<float*>(device_ref.data());
    CHECK(instinct::kernel::cuda::attention_split(
              q_ptr, k_ptr, v_ptr, kv_len, heads, kv_heads, head_dim, splits,
              partials, ref_ptr) == Status::Ok);
    std::uint64_t ref_generation = 0;
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              ref_ptr, gate_ptr, heads, head_dim, gate_stride, ref_ptr,
              &ref_generation) == Status::Ok);
    CHECK(ref_generation != 0);
    const std::size_t q8_values = static_cast<std::size_t>(heads) * head_dim;
    const std::size_t q8_scales = q8_values / instinct::kernel::cuda::kQ8BlockValues;
    std::vector<std::int8_t> ref_q8(q8_values);
    std::vector<float> ref_scales(q8_scales);
    instinct::test::check_cuda(
        cudaMemcpy(ref_q8.data(), instinct::kernel::cuda::q8_workspace.values,
                   q8_values * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
        "cudaMemcpy ref q8 values");
    instinct::test::check_cuda(
        cudaMemcpy(ref_scales.data(), instinct::kernel::cuda::q8_workspace.scales,
                   q8_scales * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy ref q8 scales");
    std::uint64_t fused_generation = 0;
    CHECK(instinct::kernel::cuda::attention_split_q8(
              q_ptr, k_ptr, v_ptr, kv_len, heads, kv_heads, head_dim, splits,
              partials, static_cast<float*>(device_fused.data()), gate_ptr,
              gate_stride, &fused_generation) == Status::Ok);
    CHECK(fused_generation != 0);
    std::vector<float> ref_out(q.size());
    std::vector<float> fused_out(q.size());
    std::vector<std::int8_t> fused_q8(q8_values);
    std::vector<float> fused_scales(q8_scales);
    CHECK(device_ref.download(ref_out.data(), q_bytes));
    CHECK(device_fused.download(fused_out.data(), q_bytes));
    instinct::test::check_cuda(
        cudaMemcpy(fused_q8.data(), instinct::kernel::cuda::q8_workspace.values,
                   q8_values * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
        "cudaMemcpy fused q8 values");
    instinct::test::check_cuda(
        cudaMemcpy(fused_scales.data(), instinct::kernel::cuda::q8_workspace.scales,
                   q8_scales * sizeof(float), cudaMemcpyDeviceToHost),
        "cudaMemcpy fused q8 scales");
    std::printf("decode split q8 %s: attn=%s values=%s scales=%s\n", name,
                ref_out == fused_out ? "bitwise" : "DIFF",
                ref_q8 == fused_q8 ? "bitwise" : "DIFF",
                ref_scales == fused_scales ? "bitwise" : "DIFF");
    CHECK(ref_out == fused_out);
    CHECK(ref_q8 == fused_q8);
    CHECK(ref_scales == fused_scales);
}

// The multi-head split kernel must agree bitwise with the single-head kernel:
// every head runs the same per-head update sequence over the same (head,
// split) chunk. The cases below cross both tier gates with shared q/k/v, and
// the policy assertions keep the crossings observable, including a cell below
// the aggregate triple-warp gate (32 splits at batch 1 stays below 1024).
void check_split_group_parity() {
    constexpr int kHeads = 24;
    constexpr int kKvHeads = 4;
    constexpr int kHeadDim = 256;
    constexpr int kKvLen = 1024;
    constexpr int kMaxSplits = 128;
    constexpr int kMaxBatch = instinct::kernel::cuda::kBatchKernelMax;
    struct GroupCase {
        int batch;
        int splits;
        int heads_per_warp;
        int kv_len;
    };
    const GroupCase cases[] = {
        {1, 32, 1, kKvLen},
        {4, 32, 3, kKvLen},
        {kMaxBatch, 32, 3, kKvLen},
        {kMaxBatch, 64, 3, kKvLen},
        {kMaxBatch, 128, 3, kKvLen},
        // 9 keys over 64 splits leaves most chunks empty: the unit-minor warp
        // mapping must still write the empty online-softmax partial.
        {kMaxBatch, 64, 3, 9}};

    const auto q = instinct::test::pattern(kHeads * kHeadDim, 5, 7, 13);
    const auto k = instinct::test::pattern(kKvLen * kKvHeads * kHeadDim, 3, 11, 17);
    const auto v = instinct::test::pattern(kKvLen * kKvHeads * kHeadDim, 7, 2, 19);
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t kv_bytes = k.size() * sizeof(float);
    const std::size_t partial_bytes =
        instinct::kernel::cuda::attention_split_scratch(kHeads, kMaxSplits,
                                                        kHeadDim) *
        sizeof(float);

    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    CHECK(device_q.allocate(q_bytes));
    CHECK(device_k.allocate(kv_bytes));
    CHECK(device_v.allocate(kv_bytes));
    CHECK(device_q.upload(q.data(), q_bytes));
    CHECK(device_k.upload(k.data(), kv_bytes));
    CHECK(device_v.upload(v.data(), kv_bytes));
    const auto* q_ptr = static_cast<const float*>(device_q.data());
    const auto* k_ptr = static_cast<const float*>(device_k.data());
    const auto* v_ptr = static_cast<const float*>(device_v.data());

    // Single-sequence references, one per split count the group cases use.
    instinct::test::DeviceBuffer single_partials;
    instinct::test::DeviceBuffer single_out;
    CHECK(single_partials.allocate(partial_bytes));
    CHECK(single_out.allocate(q_bytes));

    // Every group sequence shares the same input, so each must reproduce the
    // single-sequence run exactly.
    instinct::test::DeviceBuffer group_partials[kMaxBatch];
    instinct::test::DeviceBuffer group_out[kMaxBatch];
    const float* q_ptrs[kMaxBatch];
    const float* k_ptrs[kMaxBatch];
    const float* v_ptrs[kMaxBatch];
    float* partial_ptrs[kMaxBatch];
    float* out_ptrs[kMaxBatch];
    int lens[kMaxBatch];
    int splits[kMaxBatch];
    for (int index = 0; index < kMaxBatch; ++index) {
        CHECK(group_partials[index].allocate(partial_bytes));
        CHECK(group_out[index].allocate(q_bytes));
        q_ptrs[index] = q_ptr;
        k_ptrs[index] = k_ptr;
        v_ptrs[index] = v_ptr;
        partial_ptrs[index] = static_cast<float*>(group_partials[index].data());
        out_ptrs[index] = static_cast<float*>(group_out[index].data());
    }
    std::vector<float> single_values(q.size());
    std::vector<float> group_values(q.size());
    for (const GroupCase& probe : cases) {
        const long long single_warps =
            static_cast<long long>(kHeads) * probe.splits * probe.batch;
        CHECK(instinct::kernel::cuda::attention_split_heads_per_warp(
                  kHeads, kKvHeads, single_warps, probe.splits) ==
              probe.heads_per_warp);
        if (probe.batch == 1) continue;
        // Same split partition as the group, so the combine order is the same.
        CHECK(instinct::kernel::cuda::attention_split(
                  q_ptr, k_ptr, v_ptr, probe.kv_len, kHeads, kKvHeads, kHeadDim,
                  probe.splits, static_cast<float*>(single_partials.data()),
                  static_cast<float*>(single_out.data())) ==
              instinct::kernel::cuda::Status::Ok);
        CHECK(single_out.download(single_values.data(), q_bytes));
        for (int index = 0; index < kMaxBatch; ++index) {
            splits[index] = probe.splits;
            lens[index] = probe.kv_len;
        }
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_ptrs, k_ptrs, v_ptrs, lens, splits, partial_ptrs, out_ptrs,
                  probe.batch, kHeads, kKvHeads, kHeadDim) ==
              instinct::kernel::cuda::Status::Ok);
        for (int index = 0; index < probe.batch; ++index) {
            CHECK(group_out[index].download(group_values.data(), q_bytes));
            CHECK(single_values == group_values);
        }
    }
}

// The tier gate pinned at its thresholds: the triple gate needs 16 splits per
// sequence (8 units x 16 = 128 triple warps) and 3072 single-head warps in the
// group (1024 triple), the pair gate needs 1536 single-head warps (768 pair).
// One step below each threshold must fall to the shallower tier, so a later
// re-constant cannot silently re-tier a deployed cell.
void check_split_policy_table() {
    using instinct::kernel::cuda::attention_split_heads_per_warp;
    constexpr int kHeads = 24;
    constexpr int kKvHeads = 4;
    struct GatePin {
        int splits;
        long long single_warps;
        int heads_per_warp;
    };
    const GatePin gates[] = {
        // Pair gate: 1536 single-head warps is 768 pair warps.
        {16, 1535, 1}, {16, 1536, 2}, {16, 1537, 2},
        // Triple gate, aggregate side: 3072 single-head warps is 1024 triple.
        {16, 3071, 2}, {16, 3072, 3}, {16, 3073, 3},
        // Triple gate, per-sequence side: 15 splits give 120 triple warps.
        {15, 8192, 2}, {16, 8192, 3}, {17, 8192, 3},
        // The deployed cells the record measured.
        {16, 3072, 3}, {32, 6144, 3}, {64, 12288, 3}, {64, 1536, 2},
        {128, 3072, 3}};
    for (const GatePin& gate : gates) {
        CHECK(attention_split_heads_per_warp(kHeads, kKvHeads, gate.single_warps,
                                             gate.splits) ==
              gate.heads_per_warp);
    }
}

// The fused decode prologue must be the four-launch sequence's exact drop-in:
// one block per head row runs the same block_sum at the rms_norm width for that
// head_dim and the same RoPE pair expressions, so every value matches bitwise.
void check_qk_norm_rope_at(int heads, int kv_heads, int head_dim, int rot,
                           const int* positions, int count) {
    using instinct::kernel::cuda::Status;
    constexpr int kContext = 128;
    constexpr float kEps = 1e-6f;
    const int half = rot / 2;
    const std::size_t qg_values = static_cast<std::size_t>(heads) * 2 * head_dim;
    const std::size_t q_values = static_cast<std::size_t>(heads) * head_dim;
    const std::size_t k_values = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::size_t qg_bytes = qg_values * sizeof(float);
    const std::size_t q_bytes = q_values * sizeof(float);
    const std::size_t k_bytes = k_values * sizeof(float);
    const std::size_t weight_bytes =
        static_cast<std::size_t>(head_dim) * sizeof(float);

    const auto qg = instinct::test::pattern(qg_values, 5, 7, 13);
    const auto k = instinct::test::pattern(k_values, 3, 11, 17);
    const auto q_weight = instinct::test::pattern(head_dim, 7, 2, 19);
    const auto k_weight = instinct::test::pattern(head_dim, 11, 3, 23);
    std::vector<float> cos_table;
    std::vector<float> sin_table;
    if (rot > 0) {
        std::vector<float> inv(static_cast<std::size_t>(half));
        cos_table.resize(static_cast<std::size_t>(kContext) * half);
        sin_table.resize(cos_table.size());
        instinct::kernel::rope_inv_freq(rot, 10000.0f, inv.data());
        for (int p = 0; p < kContext; ++p) {
            instinct::kernel::rope_tables(inv.data(), rot, p,
                                          cos_table.data() + p * half,
                                          sin_table.data() + p * half);
        }
    }

    instinct::test::DeviceBuffer device_qg;
    instinct::test::DeviceBuffer device_q_ref;
    instinct::test::DeviceBuffer device_q_fused;
    instinct::test::DeviceBuffer device_k_ref;
    instinct::test::DeviceBuffer device_k_fused;
    instinct::test::DeviceBuffer device_q_weight;
    instinct::test::DeviceBuffer device_k_weight;
    instinct::test::DeviceBuffer device_cos;
    instinct::test::DeviceBuffer device_sin;
    CHECK(device_qg.allocate(qg_bytes));
    CHECK(device_q_ref.allocate(q_bytes));
    CHECK(device_q_fused.allocate(q_bytes));
    CHECK(device_k_ref.allocate(k_bytes));
    CHECK(device_k_fused.allocate(k_bytes));
    CHECK(device_q_weight.allocate(weight_bytes));
    CHECK(device_k_weight.allocate(weight_bytes));
    CHECK(device_qg.upload(qg.data(), qg_bytes));
    CHECK(device_q_weight.upload(q_weight.data(), weight_bytes));
    CHECK(device_k_weight.upload(k_weight.data(), weight_bytes));
    const float* cos_ptr = nullptr;
    const float* sin_ptr = nullptr;
    if (rot > 0) {
        const std::size_t table_bytes = cos_table.size() * sizeof(float);
        CHECK(device_cos.allocate(table_bytes));
        CHECK(device_sin.allocate(table_bytes));
        CHECK(device_cos.upload(cos_table.data(), table_bytes));
        CHECK(device_sin.upload(sin_table.data(), table_bytes));
        cos_ptr = static_cast<const float*>(device_cos.data());
        sin_ptr = static_cast<const float*>(device_sin.data());
    }
    const auto* qg_ptr = static_cast<const float*>(device_qg.data());
    const auto* q_weight_ptr = static_cast<const float*>(device_q_weight.data());
    const auto* k_weight_ptr = static_cast<const float*>(device_k_weight.data());
    std::vector<float> reference(q_values);
    std::vector<float> actual(q_values);
    std::vector<float> reference_k(k_values);
    std::vector<float> actual_k(k_values);
    for (int index = 0; index < count; ++index) {
        CHECK(device_k_ref.upload(k.data(), k_bytes));
        CHECK(device_k_fused.upload(k.data(), k_bytes));
        // The reference is the four-launch sequence the model ran before the
        // fusion, at the same stride, weight, rot and position.
        CHECK(instinct::kernel::cuda::rms_norm_strided(
                  qg_ptr, q_weight_ptr, heads, head_dim, 2 * head_dim, head_dim,
                  kEps, static_cast<float*>(device_q_ref.data())) == Status::Ok);
        CHECK(instinct::kernel::cuda::rms_norm(
                  static_cast<float*>(device_k_ref.data()), k_weight_ptr,
                  kv_heads, head_dim, kEps,
                  static_cast<float*>(device_k_ref.data())) == Status::Ok);
        CHECK(instinct::kernel::cuda::rope_positioned(
                  static_cast<float*>(device_q_ref.data()), 1, heads, head_dim,
                  rot, cos_ptr, sin_ptr, positions[index]) == Status::Ok);
        CHECK(instinct::kernel::cuda::rope_positioned(
                  static_cast<float*>(device_k_ref.data()), 1, kv_heads,
                  head_dim, rot, cos_ptr, sin_ptr, positions[index]) ==
              Status::Ok);
        CHECK(instinct::kernel::cuda::attention_qk_norm_rope(
                  qg_ptr, static_cast<float*>(device_k_fused.data()),
                  static_cast<float*>(device_q_fused.data()), q_weight_ptr,
                  k_weight_ptr, heads, kv_heads, head_dim, rot, cos_ptr,
                  sin_ptr, positions[index], kEps) == Status::Ok);
        CHECK(device_q_ref.download(reference.data(), q_bytes));
        CHECK(device_q_fused.download(actual.data(), q_bytes));
        CHECK(device_k_ref.download(reference_k.data(), k_bytes));
        CHECK(device_k_fused.download(actual_k.data(), k_bytes));
        CHECK(actual == reference);
        CHECK(actual_k == reference_k);
    }
}

// The grouped-decode variant with per-row positions must be the four-launch
// sequence's bitwise drop-in: qg and k rows are normalized with the same
// block_sum width and then RoPE-updated with each row's own absolute position.
void check_qk_norm_rope_rows_at(int heads, int kv_heads, int head_dim, int rot,
                                const int* positions, int rows, const char* name) {
    using Status = instinct::kernel::cuda::Status;
    constexpr int kContext = 128;
    constexpr float kEps = 1e-6f;
    const int half = rot / 2;
    const std::size_t qg_values =
        static_cast<std::size_t>(rows) * heads * 2 * head_dim;
    const std::size_t q_values =
        static_cast<std::size_t>(rows) * heads * head_dim;
    const std::size_t k_values =
        static_cast<std::size_t>(rows) * kv_heads * head_dim;
    const std::size_t qg_bytes = qg_values * sizeof(float);
    const std::size_t q_bytes = q_values * sizeof(float);
    const std::size_t k_bytes = k_values * sizeof(float);
    const std::size_t weight_bytes =
        static_cast<std::size_t>(head_dim) * sizeof(float);

    const auto qg = instinct::test::pattern(qg_values, 5, 7, 13);
    const auto k = instinct::test::pattern(k_values, 3, 11, 17);
    const auto q_weight = instinct::test::pattern(head_dim, 7, 2, 19);
    const auto k_weight = instinct::test::pattern(head_dim, 11, 3, 23);
    std::vector<float> cos_table;
    std::vector<float> sin_table;
    if (rot > 0) {
        std::vector<float> inv(static_cast<std::size_t>(half));
        cos_table.resize(static_cast<std::size_t>(kContext) * half);
        sin_table.resize(cos_table.size());
        instinct::kernel::rope_inv_freq(rot, 10000.0f, inv.data());
        for (int p = 0; p < kContext; ++p) {
            instinct::kernel::rope_tables(inv.data(), rot, p,
                                          cos_table.data() + p * half,
                                          sin_table.data() + p * half);
        }
    }
    instinct::kernel::cuda::RopeBatchPositions batch{};
    for (int row = 0; row < rows; ++row) {
        batch.value[row] = positions[row];
    }

    instinct::test::DeviceBuffer device_qg;
    instinct::test::DeviceBuffer device_q_ref;
    instinct::test::DeviceBuffer device_q_fused;
    instinct::test::DeviceBuffer device_k_ref;
    instinct::test::DeviceBuffer device_k_fused;
    instinct::test::DeviceBuffer device_q_weight;
    instinct::test::DeviceBuffer device_k_weight;
    instinct::test::DeviceBuffer device_cos;
    instinct::test::DeviceBuffer device_sin;
    CHECK(device_qg.allocate(qg_bytes));
    CHECK(device_q_ref.allocate(q_bytes));
    CHECK(device_q_fused.allocate(q_bytes));
    CHECK(device_k_ref.allocate(k_bytes));
    CHECK(device_k_fused.allocate(k_bytes));
    CHECK(device_q_weight.allocate(weight_bytes));
    CHECK(device_k_weight.allocate(weight_bytes));
    CHECK(device_qg.upload(qg.data(), qg_bytes));
    CHECK(device_q_weight.upload(q_weight.data(), weight_bytes));
    CHECK(device_k_weight.upload(k_weight.data(), weight_bytes));
    CHECK(device_k_ref.upload(k.data(), k_bytes));
    CHECK(device_k_fused.upload(k.data(), k_bytes));
    const float* cos_ptr = nullptr;
    const float* sin_ptr = nullptr;
    if (rot > 0) {
        const std::size_t table_bytes = cos_table.size() * sizeof(float);
        CHECK(device_cos.allocate(table_bytes));
        CHECK(device_sin.allocate(table_bytes));
        CHECK(device_cos.upload(cos_table.data(), table_bytes));
        CHECK(device_sin.upload(sin_table.data(), table_bytes));
        cos_ptr = static_cast<const float*>(device_cos.data());
        sin_ptr = static_cast<const float*>(device_sin.data());
    }
    const auto* qg_ptr = static_cast<const float*>(device_qg.data());
    const auto* q_weight_ptr = static_cast<const float*>(device_q_weight.data());
    const auto* k_weight_ptr = static_cast<const float*>(device_k_weight.data());
    CHECK(instinct::kernel::cuda::rms_norm_strided(
              qg_ptr, q_weight_ptr, rows * heads, head_dim, 2 * head_dim,
              head_dim, kEps,
              static_cast<float*>(device_q_ref.data())) == Status::Ok);
    CHECK(instinct::kernel::cuda::rms_norm(
              static_cast<float*>(device_k_ref.data()), k_weight_ptr,
              rows * kv_heads, head_dim, kEps,
              static_cast<float*>(device_k_ref.data())) == Status::Ok);
    CHECK(instinct::kernel::cuda::rope_positioned_rows(
              static_cast<float*>(device_q_ref.data()), rows, heads, head_dim,
              rot, cos_ptr, sin_ptr, batch) == Status::Ok);
    CHECK(instinct::kernel::cuda::rope_positioned_rows(
              static_cast<float*>(device_k_ref.data()), rows, kv_heads,
              head_dim, rot, cos_ptr, sin_ptr, batch) == Status::Ok);
    CHECK(instinct::kernel::cuda::attention_qk_norm_rope_rows(
              qg_ptr, static_cast<float*>(device_k_fused.data()),
              static_cast<float*>(device_q_fused.data()), q_weight_ptr,
              k_weight_ptr, heads, kv_heads, head_dim, rot, cos_ptr, sin_ptr,
              batch, kEps, rows) == Status::Ok);
    std::vector<float> reference(q_values);
    std::vector<float> actual(q_values);
    std::vector<float> reference_k(k_values);
    std::vector<float> actual_k(k_values);
    CHECK(device_q_ref.download(reference.data(), q_bytes));
    CHECK(device_q_fused.download(actual.data(), q_bytes));
    CHECK(device_k_ref.download(reference_k.data(), k_bytes));
    CHECK(device_k_fused.download(actual_k.data(), k_bytes));
    std::printf("qk norm rope rows %s rows=%d: q=%s k=%s\n", name, rows,
                actual == reference ? "bitwise" : "DIFF",
                actual_k == reference_k ? "bitwise" : "DIFF");
    CHECK(actual == reference);
    CHECK(actual_k == reference_k);
}

// The prefill key-split rung cut the tiled row's key range into contiguous
// chunks and folds them back in split order, so one split must reproduce the
// unsplit tiled kernel bitwise and four splits only regroup the accumulation.
// The reference is the tiled kernel itself (the parity reference every other
// shape keeps); a CPU reference at these depths would dominate the test.
// `envelope` is the split-vs-unsplit max_abs bound: 1e-5 at 8K and below, and
// wider at the deeper rows because there the unsplit reference is the less
// accurate side -- at 32K it is ~1.9e-5 from an f64 softmax on its worst
// element while every split count lands within ~3e-6 of exact (the split
// round's diagnostic, 2026-11-24).
void check_prefill_split(int q_len, int kv_len, int heads, int kv_heads,
                         int head_dim, int splits, double envelope) {
    using instinct::kernel::cuda::Status;
    const auto q = instinct::test::pattern(
        static_cast<std::size_t>(q_len) * heads * head_dim, 5, 7, 13);
    const auto k = instinct::test::pattern(
        static_cast<std::size_t>(kv_len) * kv_heads * head_dim, 3, 11, 17);
    const auto v = instinct::test::pattern(
        static_cast<std::size_t>(kv_len) * kv_heads * head_dim, 7, 2, 19);
    const std::size_t q_values = q.size();
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t kv_bytes = k.size() * sizeof(float);
    const std::size_t partial_bytes =
        instinct::kernel::cuda::attention_prefill_split_scratch(q_len, heads,
                                                                splits, head_dim) *
        sizeof(float);
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_ref;
    instinct::test::DeviceBuffer device_single;
    instinct::test::DeviceBuffer device_split;
    instinct::test::DeviceBuffer device_again;
    instinct::test::DeviceBuffer device_routed;
    instinct::test::DeviceBuffer device_partials;
    CHECK(device_q.allocate(q_bytes));
    CHECK(device_k.allocate(kv_bytes));
    CHECK(device_v.allocate(kv_bytes));
    CHECK(device_ref.allocate(q_bytes));
    CHECK(device_single.allocate(q_bytes));
    CHECK(device_split.allocate(q_bytes));
    CHECK(device_again.allocate(q_bytes));
    CHECK(device_routed.allocate(q_bytes));
    CHECK(device_partials.allocate(partial_bytes));
    CHECK(device_q.upload(q.data(), q_bytes));
    CHECK(device_k.upload(k.data(), kv_bytes));
    CHECK(device_v.upload(v.data(), kv_bytes));
    const auto* q_ptr = static_cast<const float*>(device_q.data());
    const auto* k_ptr = static_cast<const float*>(device_k.data());
    const auto* v_ptr = static_cast<const float*>(device_v.data());
    float* partials = static_cast<float*>(device_partials.data());
    // No scratch keeps the unsplit tiled kernel, which is the reference.
    CHECK(instinct::kernel::cuda::attention(
              q_ptr, k_ptr, v_ptr, q_len, kv_len, heads, kv_heads, head_dim,
              static_cast<float*>(device_ref.data())) == Status::Ok);
    CHECK(instinct::kernel::cuda::attention_prefill_split(
              q_ptr, k_ptr, v_ptr, q_len, kv_len, heads, kv_heads, head_dim, 1,
              partials, static_cast<float*>(device_single.data())) == Status::Ok);
    CHECK(instinct::kernel::cuda::attention_prefill_split(
              q_ptr, k_ptr, v_ptr, q_len, kv_len, heads, kv_heads, head_dim,
              splits, partials,
              static_cast<float*>(device_split.data())) == Status::Ok);
    CHECK(instinct::kernel::cuda::attention_prefill_split(
              q_ptr, k_ptr, v_ptr, q_len, kv_len, heads, kv_heads, head_dim,
              splits, partials,
              static_cast<float*>(device_again.data())) == Status::Ok);
    std::vector<float> reference(q_values);
    std::vector<float> single(q_values);
    std::vector<float> split(q_values);
    std::vector<float> again(q_values);
    CHECK(device_ref.download(reference.data(), q_bytes));
    CHECK(device_single.download(single.data(), q_bytes));
    CHECK(device_split.download(split.data(), q_bytes));
    CHECK(device_again.download(again.data(), q_bytes));
    // One chunk covers the tile's whole range and the combine's single weight
    // is exp2f(0) == 1, so the split path must be the tiled kernel bitwise.
    const std::size_t first_diff = [&] {
        std::size_t index = 0;
        while (index < single.size() && single[index] == reference[index]) ++index;
        return index;
    }();
    std::printf("prefill split q_len=%d kv_len=%d splits=%d: one-split %s\n",
                q_len, kv_len, splits,
                first_diff == single.size() ? "bitwise" : "DIFF");
    CHECK(single == reference);
    const double max_abs = instinct::test::max_abs_diff(split, reference);
    std::printf("prefill split q_len=%d kv_len=%d splits=%d: max_abs=%.9g\n",
                q_len, kv_len, splits, max_abs);
    CHECK(max_abs <= envelope);
    CHECK(split == again);
    if (instinct::kernel::cuda::attention_prefill_splits(q_len, kv_len, heads) ==
        splits) {
        // The routed entry must land on the same kernel the direct call runs.
        CHECK(instinct::kernel::cuda::attention(
                  q_ptr, k_ptr, v_ptr, q_len, kv_len, heads, kv_heads, head_dim,
                  static_cast<float*>(device_routed.data()), partials) ==
              Status::Ok);
        std::vector<float> routed(q_values);
        CHECK(device_routed.download(routed.data(), q_bytes));
        CHECK(routed == split);
    }
}

// The gated combine path must produce the same gated attn rows and f16 wo tile
// bitwise with the ungated split combine followed by sigmoid_mul_strided_f16.
void check_prefill_split_gated(int q_len, int kv_len, int heads, int kv_heads,
                               int head_dim, int splits) {
  using Status = instinct::kernel::cuda::Status;
  const auto q = instinct::test::pattern(
      static_cast<std::size_t>(q_len) * heads * head_dim, 5, 7, 13);
  const auto k = instinct::test::pattern(
      static_cast<std::size_t>(kv_len) * kv_heads * head_dim, 3, 11, 17);
  const auto v = instinct::test::pattern(
      static_cast<std::size_t>(kv_len) * kv_heads * head_dim, 7, 2, 19);
  const int rows = q_len * heads;
  const int gate_stride = 2 * head_dim;
  const auto gate_plane = instinct::test::pattern(
      static_cast<std::size_t>(rows) * gate_stride, 9, 4, 23);
  const std::size_t out_bytes = q.size() * sizeof(float);
  const std::size_t tile_bytes =
      static_cast<std::size_t>(rows) * head_dim * sizeof(std::uint16_t);
  const std::size_t partial_bytes =
      instinct::kernel::cuda::attention_prefill_split_scratch(q_len, heads,
                                                              splits, head_dim) *
      sizeof(float);
  instinct::test::DeviceBuffer device_q;
  instinct::test::DeviceBuffer device_k;
  instinct::test::DeviceBuffer device_v;
  instinct::test::DeviceBuffer device_gate;
  instinct::test::DeviceBuffer device_partials;
  instinct::test::DeviceBuffer device_ref;
  instinct::test::DeviceBuffer device_gated;
  instinct::test::DeviceBuffer tile_ref;
  instinct::test::DeviceBuffer tile_gated;
  CHECK(device_q.allocate(out_bytes));
  CHECK(device_k.allocate(k.size() * sizeof(float)));
  CHECK(device_v.allocate(v.size() * sizeof(float)));
  CHECK(device_gate.allocate(gate_plane.size() * sizeof(float)));
  CHECK(device_partials.allocate(partial_bytes));
  CHECK(device_ref.allocate(out_bytes));
  CHECK(device_gated.allocate(out_bytes));
  CHECK(tile_ref.allocate(tile_bytes));
  CHECK(tile_gated.allocate(tile_bytes));
  CHECK(device_q.upload(q.data(), out_bytes));
  CHECK(device_k.upload(k.data(), k.size() * sizeof(float)));
  CHECK(device_v.upload(v.data(), v.size() * sizeof(float)));
  CHECK(device_gate.upload(gate_plane.data(), gate_plane.size() * sizeof(float)));
  const auto* q_ptr = static_cast<const float*>(device_q.data());
  const auto* k_ptr = static_cast<const float*>(device_k.data());
  const auto* v_ptr = static_cast<const float*>(device_v.data());
  const auto* gate_ptr =
      static_cast<const float*>(device_gate.data()) + head_dim;
  float* partials = static_cast<float*>(device_partials.data());
  float* ref_ptr = static_cast<float*>(device_ref.data());
  CHECK(instinct::kernel::cuda::attention_prefill_split(
            q_ptr, k_ptr, v_ptr, q_len, kv_len, heads, kv_heads, head_dim,
            splits, partials, ref_ptr) == Status::Ok);
  CHECK(instinct::kernel::cuda::sigmoid_mul_strided_f16_supported(
      rows, head_dim, gate_stride));
  CHECK(instinct::kernel::cuda::sigmoid_mul_strided_f16(
            ref_ptr, gate_ptr, rows, head_dim, gate_stride, ref_ptr,
            tile_ref.data()) == Status::Ok);
  CHECK(instinct::kernel::cuda::attention_prefill_split(
            q_ptr, k_ptr, v_ptr, q_len, kv_len, heads, kv_heads, head_dim,
            splits, partials, static_cast<float*>(device_gated.data()),
            gate_ptr, gate_stride, tile_gated.data()) == Status::Ok);
  std::vector<float> ref_out(q.size());
  std::vector<float> gated_out(q.size());
  std::vector<std::uint16_t> ref_tile(static_cast<std::size_t>(rows) * head_dim);
  std::vector<std::uint16_t> gated_tile(ref_tile.size());
  CHECK(device_ref.download(ref_out.data(), out_bytes));
  CHECK(device_gated.download(gated_out.data(), out_bytes));
  CHECK(tile_ref.download(ref_tile.data(), tile_bytes));
  CHECK(tile_gated.download(gated_tile.data(), tile_bytes));
  std::printf("prefill split gated q_len=%d kv_len=%d head_dim=%d: attn=%s tile=%s\n",
              q_len, kv_len, head_dim,
              ref_out == gated_out ? "bitwise" : "DIFF",
              ref_tile == gated_tile ? "bitwise" : "DIFF");
  CHECK(ref_out == gated_out);
  CHECK(ref_tile == gated_tile);
}

// The rung's route is a pure shape predicate: only the 256-32768 key bucket,
// only above the tiled fill gate, and never the q_len 1 decode shape.
void check_prefill_split_route() {
    using instinct::kernel::cuda::attention_prefill_splits;
    constexpr int kSplits = instinct::kernel::cuda::kAttentionPrefillSplits;
    constexpr int kMidSplits = instinct::kernel::cuda::kAttentionPrefillMidSplits;
    constexpr int kMidKeys = instinct::kernel::cuda::kAttentionPrefillMidKeys;
    constexpr int kDeepSplits = instinct::kernel::cuda::kAttentionPrefillDeepSplits;
    constexpr int kDeepKeys = instinct::kernel::cuda::kAttentionPrefillDeepKeys;
    // The 128-token cell's single 128-key chunk and the depth just below the
    // floor stay unsplit; 256 (the floor) and up route.
    CHECK(attention_prefill_splits(128, 128, 24) == 0);
    CHECK(attention_prefill_splits(128, 255, 24) == 0);
    CHECK(attention_prefill_splits(128, 256, 24) == kSplits);
    CHECK(attention_prefill_splits(128, 512, 24) == kSplits);
    CHECK(attention_prefill_splits(128, 1024, 24) == kSplits);
    // The narrow rung ends at its measured crossover: 2047 still runs 4-way and
    // 2048, the crossover itself, already runs the wider rung.
    CHECK(attention_prefill_splits(128, kMidKeys - 1, 24) == kSplits);
    CHECK(attention_prefill_splits(128, kMidKeys, 24) == kMidSplits);
    CHECK(attention_prefill_splits(128, 3072, 24) == kMidSplits);
    CHECK(attention_prefill_splits(128, 4096, 24) == kMidSplits);
    CHECK(attention_prefill_splits(128, 6144, 24) == kMidSplits);
    CHECK(attention_prefill_splits(128, 8191, 24) == kMidSplits);
    CHECK(attention_prefill_splits(128, kDeepKeys, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 12288, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 16383, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 16384, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 24575, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 24576, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 28671, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 28672, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 30719, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 30720, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 31872, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 32000, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 32768, 24) == kDeepSplits);
    CHECK(attention_prefill_splits(128, 32769, 24) == 0);
    // 2 rows x 24 heads is 24 tiled warps, below the 768-warp fill gate.
    CHECK(attention_prefill_splits(2, 8192, 24) == 0);
    // 16 rows x 96 heads is exactly the 768-warp floor.
    CHECK(attention_prefill_splits(16, 8192, 96) == kDeepSplits);
    CHECK(attention_prefill_splits(14, 8192, 96) == 0);
    // The routed width is the deployed prefill chunk and no wider.
    CHECK(attention_prefill_splits(129, 8192, 24) == 0);
    // The serial single-token decode shape never takes the prefill rung.
    CHECK(attention_prefill_splits(1, 8192, 24) == 0);
}

void check_qk_norm_rope() {
    using instinct::kernel::cuda::Status;
    constexpr int kHeads = 24;
    constexpr int kKvHeads = 4;
    constexpr int kHeadDim = 256;
    constexpr int kRot = 128;
    // Deployed decode geometry: a 128-wide rotated prefix on a 256-wide row at
    // several absolute positions.
    const int positions[] = {0, 1, 7, 100, 127};
    check_qk_norm_rope_at(kHeads, kKvHeads, kHeadDim, kRot, positions, 5);
    // A narrower row: the fused block is exactly head_dim wide and rot spans
    // the whole row, so the head-dim tail and the second-half lanes differ.
    const int narrow_positions[] = {0, 3, 31};
    check_qk_norm_rope_at(8, 2, 64, 64, narrow_positions, 3);
    // rot == 0 keeps both norms and skips RoPE without tables.
    const int plain_position[] = {5};
    check_qk_norm_rope_at(4, 2, 32, 0, plain_position, 1);
    // Grouped decode: distinct per-row absolute positions at the deployed,
    // narrow and unrotated shapes, bitwise with the four-launch sequence.
    const int deployed_rows[] = {0, 5, 63, 127};
    check_qk_norm_rope_rows_at(24, 4, 256, 128, deployed_rows, 4, "deployed");
    const int narrow_rows[] = {2, 9, 31};
    check_qk_norm_rope_rows_at(8, 2, 64, 64, narrow_rows, 3, "narrow");
    const int plain_rows[] = {5, 7};
    check_qk_norm_rope_rows_at(4, 2, 32, 0, plain_rows, 2, "plain");

    // The fused entry only covers widths the rms_norm launch runs as a single
    // head_dim-wide block; everything else must fall back.
    CHECK(instinct::kernel::cuda::attention_qk_norm_rope_supported(32));
    CHECK(instinct::kernel::cuda::attention_qk_norm_rope_supported(64));
    CHECK(instinct::kernel::cuda::attention_qk_norm_rope_supported(256));
    CHECK(!instinct::kernel::cuda::attention_qk_norm_rope_supported(0));
    CHECK(!instinct::kernel::cuda::attention_qk_norm_rope_supported(31));
    CHECK(!instinct::kernel::cuda::attention_qk_norm_rope_supported(33));
    CHECK(!instinct::kernel::cuda::attention_qk_norm_rope_supported(288));

    // Invalid arguments fail closed before any launch.
    instinct::test::DeviceBuffer scratch;
    CHECK(scratch.allocate(1024 * sizeof(float)));
    const auto* ptr = static_cast<const float*>(scratch.data());
    float* out = static_cast<float*>(scratch.data());
    const auto expect_error = [&](const float* qg, float* k, float* q_out,
                                  const float* q_weight, const float* k_weight,
                                  int heads, int kv_heads, int head_dim, int rot,
                                  const float* cos, const float* sin,
                                  int position) {
        CHECK(instinct::kernel::cuda::attention_qk_norm_rope(
                  qg, k, q_out, q_weight, k_weight, heads, kv_heads, head_dim,
                  rot, cos, sin, position, 1e-6f) == Status::Error);
    };
    expect_error(nullptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                 ptr, ptr, 0);
    expect_error(ptr, nullptr, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                 ptr, ptr, 0);
    expect_error(ptr, out, nullptr, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                 ptr, ptr, 0);
    expect_error(ptr, out, out, nullptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                 ptr, ptr, 0);
    expect_error(ptr, out, out, ptr, nullptr, kHeads, kKvHeads, kHeadDim, kRot,
                 ptr, ptr, 0);
    expect_error(ptr, out, out, ptr, ptr, 0, kKvHeads, kHeadDim, kRot, ptr, ptr,
                 0);
    expect_error(ptr, out, out, ptr, ptr, kHeads, 0, kHeadDim, kRot, ptr, ptr, 0);
    expect_error(ptr, out, out, ptr, ptr, 3, 2, kHeadDim, kRot, ptr, ptr, 0);
    expect_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot, ptr,
                 ptr, -1);
    expect_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, -2, ptr,
                 ptr, 0);
    expect_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, 33, ptr,
                 ptr, 0);
    expect_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, 32, 34, ptr, ptr, 0);
    expect_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                 nullptr, ptr, 0);
    expect_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot, ptr,
                 nullptr, 0);
    CHECK(instinct::kernel::cuda::attention_qk_norm_rope(
              ptr, out, out, ptr, ptr, kHeads, kKvHeads, 33, 0, nullptr, nullptr,
              0, 1e-6f) == Status::Unsupported);
    CHECK(instinct::kernel::cuda::attention_qk_norm_rope(
              ptr, out, out, ptr, ptr, kHeads, kKvHeads, 288, 0, nullptr,
              nullptr, 0, 1e-6f) == Status::Unsupported);
    // The per-row-position wrapper fails closed on bad rows, positions and
    // tables, and rejects shapes the scalar gate rejects.
    instinct::kernel::cuda::RopeBatchPositions good_rows{};
    good_rows.value[0] = 0;
    good_rows.value[1] = 3;
    instinct::kernel::cuda::RopeBatchPositions bad_rows = good_rows;
    bad_rows.value[1] = -1;
    const auto expect_rows_error = [&](const float* qg, float* k,
                                       float* q_out, const float* q_weight,
                                       const float* k_weight, int heads,
                                       int kv_heads, int head_dim, int rot,
                                       const float* cos, const float* sin,
                                       instinct::kernel::cuda::RopeBatchPositions
                                           positions,
                                       int rows) {
        CHECK(instinct::kernel::cuda::attention_qk_norm_rope_rows(
                  qg, k, q_out, q_weight, k_weight, heads, kv_heads, head_dim,
                  rot, cos, sin, positions, 1e-6f, rows) == Status::Error);
    };
    expect_rows_error(nullptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim,
                      kRot, ptr, ptr, good_rows, 2);
    expect_rows_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                      ptr, ptr, good_rows, 0);
    expect_rows_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                      ptr, ptr, good_rows, 17);
    expect_rows_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                      ptr, ptr, bad_rows, 2);
    expect_rows_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, 33,
                      ptr, ptr, good_rows, 2);
    expect_rows_error(ptr, out, out, ptr, ptr, kHeads, kKvHeads, kHeadDim, kRot,
                      nullptr, ptr, good_rows, 2);
    CHECK(instinct::kernel::cuda::attention_qk_norm_rope_rows(
              ptr, out, out, ptr, ptr, kHeads, kKvHeads, 33, 0, nullptr,
              nullptr, good_rows, 1e-6f, 2) == Status::Unsupported);
    CHECK(instinct::kernel::cuda::attention_qk_norm_rope_rows(
              ptr, out, out, ptr, ptr, kHeads, kKvHeads, 288, 0, nullptr,
              nullptr, good_rows, 1e-6f, 2) == Status::Unsupported);
}

void check_batch(bool split) {
    constexpr int kBatch = 3;
    constexpr int kHeads = 4;
    constexpr int kKvHeads = 2;
    const int kv_lens[kBatch] = {2, 5, 9};
    const int splits[kBatch] = {4, 3, 2};
    using instinct::kernel::cuda::Status;
    for (int values = 1; values <= 8; ++values) {
        const int head_dim = 32 * values;
        instinct::test::DeviceBuffer device_q[kBatch];
        instinct::test::DeviceBuffer device_k[kBatch];
        instinct::test::DeviceBuffer device_v[kBatch];
        instinct::test::DeviceBuffer device_out[kBatch];
        instinct::test::DeviceBuffer device_partials[kBatch];
        const float* q_ptrs[kBatch];
        const float* k_ptrs[kBatch];
        const float* v_ptrs[kBatch];
        float* out_ptrs[kBatch];
        float* partial_ptrs[kBatch] = {};
        std::vector<float> expected[kBatch];
        for (int index = 0; index < kBatch; ++index) {
            const Case c = make_case(1, kv_lens[index], kHeads, kKvHeads, head_dim);
            const std::size_t q_bytes = c.q.size() * sizeof(float);
            const std::size_t kv_bytes = c.k.size() * sizeof(float);
            CHECK(device_q[index].allocate(q_bytes));
            CHECK(device_k[index].allocate(kv_bytes));
            CHECK(device_v[index].allocate(kv_bytes));
            CHECK(device_out[index].allocate(q_bytes));
            CHECK(device_q[index].upload(c.q.data(), q_bytes));
            CHECK(device_k[index].upload(c.k.data(), kv_bytes));
            CHECK(device_v[index].upload(c.v.data(), kv_bytes));
            if (split) {
                const std::size_t partial_bytes =
                    instinct::kernel::cuda::attention_split_scratch(
                        kHeads, splits[index], head_dim) *
                    sizeof(float);
                CHECK(device_partials[index].allocate(partial_bytes));
                partial_ptrs[index] =
                    static_cast<float*>(device_partials[index].data());
            }
            q_ptrs[index] = static_cast<const float*>(device_q[index].data());
            k_ptrs[index] = static_cast<const float*>(device_k[index].data());
            v_ptrs[index] = static_cast<const float*>(device_v[index].data());
            out_ptrs[index] = static_cast<float*>(device_out[index].data());
            expected[index] = c.expected;
        }
        const Status status =
            split ? instinct::kernel::cuda::attention_split_batch(
                        q_ptrs, k_ptrs, v_ptrs, kv_lens, splits, partial_ptrs,
                        out_ptrs, kBatch, kHeads, kKvHeads, head_dim)
                  : instinct::kernel::cuda::attention_batch(
                        q_ptrs, k_ptrs, v_ptrs, kv_lens, out_ptrs, kBatch, kHeads,
                        kKvHeads, head_dim);
        CHECK(status == Status::Ok);
        for (int index = 0; index < kBatch; ++index) {
            expect_out(device_out[index], expected[index],
                       split ? "cuda attention split batch"
                             : "cuda attention batch head_dim sweep");
        }
    }

    instinct::test::DeviceBuffer device_q_once;
    instinct::test::DeviceBuffer device_out_once;
    CHECK(device_q_once.allocate(4 * sizeof(float)));
    CHECK(device_out_once.allocate(4 * sizeof(float)));
    const float* pointer = static_cast<const float*>(device_q_once.data());
    float* out = static_cast<float*>(device_out_once.data());
    const float* q_one[1] = {pointer};
    const float* k_one[1] = {pointer};
    const float* v_one[1] = {pointer};
    const float* null_one[1] = {nullptr};
    float* out_one[1] = {out};
    const int len_one[1] = {4};
    const int len_zero[1] = {0};
    const int splits_one[1] = {2};
    const int splits_zero[1] = {0};
    if (split) {
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  nullptr, k_one, v_one, len_one, splits_one, out_one, out_one, 1,
                  1, 1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, nullptr, out_one, out_one, 1, 1, 1,
                  32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, nullptr, out_one, 1, 1,
                  1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, out_one, out_one, 0, 1,
                  1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, out_one, out_one, 17,
                  1, 1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_zero, splits_one, out_one, out_one, 1,
                  1, 1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_zero, out_one, out_one, 1,
                  1, 1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, out_one, out_one, 1,
                  3, 2, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, out_one, out_one, 1,
                  1, 1, 33) == Status::Unsupported);
        // The split kernel stages K/V with 16-byte cp.async copies.
        const float* k_misaligned[1] = {reinterpret_cast<const float*>(
            reinterpret_cast<const char*>(pointer) + 4)};
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_misaligned, v_one, len_one, splits_one, out_one,
                  out_one, 1, 1, 1, 32) == Status::Unsupported);
    } else {
        CHECK(instinct::kernel::cuda::attention_batch(
                  nullptr, k_one, v_one, len_one, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, nullptr, v_one, len_one, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, nullptr, len_one, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, nullptr, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, nullptr, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, out_one, 0, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, out_one, 17, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_zero, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  null_one, k_one, v_one, len_one, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, out_one, 1, 3, 2, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, out_one, 1, 1, 1, 33) ==
              Status::Unsupported);
    }
}

// The decode-range D-slot register prefetch must be bitwise with the
// single-sequence row-at-a-time attention path across key lengths that hit the
// prime, full chunks and every tail residue, including the deployed shallow
// depth band (33..63 keys at the 27B shape).
void check_batch_prefetch_bitwise() {
    using Status = instinct::kernel::cuda::Status;
    constexpr int kMaxBatch = instinct::kernel::cuda::kBatchKernelMax;
    struct Shape {
        const char* name;
        int heads;
        int kv_heads;
        int head_dim;
        std::vector<int> lens;
    };
    const std::vector<Shape> shapes = {
        {"values1", 4, 2, 32, {1, 5, 6}},
        {"values4", 4, 2, 128, {7, 11, 12}},
        {"values8", 4, 2, 256, {13, 31, 33}},
        {"deployed shallow", 24, 4, 256, {33, 47, 63}},
    };
    for (const Shape& shape : shapes) {
        const int batch = static_cast<int>(shape.lens.size());
        const int q_dim = shape.heads * shape.head_dim;
        const std::size_t q_bytes =
            static_cast<std::size_t>(q_dim) * sizeof(float);
        instinct::test::DeviceBuffer device_q[kMaxBatch];
        instinct::test::DeviceBuffer device_k[kMaxBatch];
        instinct::test::DeviceBuffer device_v[kMaxBatch];
        instinct::test::DeviceBuffer device_batch_out[kMaxBatch];
        instinct::test::DeviceBuffer device_serial_out[kMaxBatch];
        const float* q_ptrs[kMaxBatch];
        const float* k_ptrs[kMaxBatch];
        const float* v_ptrs[kMaxBatch];
        float* batch_out_ptrs[kMaxBatch];
        for (int index = 0; index < batch; ++index) {
            const int kv_len = shape.lens[index];
            const auto q = instinct::test::pattern(
                static_cast<std::size_t>(q_dim), 5 + index, 7, 13);
            const auto k = instinct::test::pattern(
                static_cast<std::size_t>(kv_len) * shape.kv_heads *
                    shape.head_dim,
                3 + index, 11, 17);
            const auto v = instinct::test::pattern(
                static_cast<std::size_t>(kv_len) * shape.kv_heads *
                    shape.head_dim,
                7 + index, 2, 19);
            const std::size_t kv_bytes = k.size() * sizeof(float);
            CHECK(device_q[index].allocate(q_bytes));
            CHECK(device_k[index].allocate(kv_bytes));
            CHECK(device_v[index].allocate(kv_bytes));
            CHECK(device_batch_out[index].allocate(q_bytes));
            CHECK(device_serial_out[index].allocate(q_bytes));
            CHECK(device_q[index].upload(q.data(), q_bytes));
            CHECK(device_k[index].upload(k.data(), kv_bytes));
            CHECK(device_v[index].upload(v.data(), kv_bytes));
            q_ptrs[index] = static_cast<const float*>(device_q[index].data());
            k_ptrs[index] = static_cast<const float*>(device_k[index].data());
            v_ptrs[index] = static_cast<const float*>(device_v[index].data());
            batch_out_ptrs[index] =
                static_cast<float*>(device_batch_out[index].data());
            CHECK(instinct::kernel::cuda::attention(
                      q_ptrs[index], k_ptrs[index], v_ptrs[index], 1, kv_len,
                      shape.heads, shape.kv_heads, shape.head_dim,
                      static_cast<float*>(device_serial_out[index].data())) ==
                  Status::Ok);
        }
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_ptrs, k_ptrs, v_ptrs, shape.lens.data(), batch_out_ptrs,
                  batch, shape.heads, shape.kv_heads, shape.head_dim) ==
              Status::Ok);
        double max_abs = 0.0;
        bool bitwise = true;
        for (int index = 0; index < batch; ++index) {
            std::vector<float> actual(q_dim);
            std::vector<float> expected(q_dim);
            CHECK(device_batch_out[index].download(actual.data(), q_bytes));
            CHECK(device_serial_out[index].download(expected.data(), q_bytes));
            if (std::memcmp(actual.data(), expected.data(), q_bytes) != 0) {
                bitwise = false;
            }
            max_abs = std::max(
                max_abs, instinct::test::max_abs_diff(actual, expected));
        }
        std::printf("attention batch prefetch %s: %s max_abs=%.9g\n",
                    shape.name, bitwise ? "bitwise" : "DIFF", max_abs);
        CHECK(bitwise);
    }
}

void check_kv_append() {
    using instinct::kernel::cuda::Status;
    constexpr int kBatch = 3;
    constexpr int kCapacity = 8;
    const int positions[kBatch] = {2, 5, 0};
    for (const int kv_dim : {96, 30}) {
        const auto k = instinct::test::pattern(
            static_cast<std::size_t>(kBatch) * kv_dim, 5, 7, 13);
        const auto v = instinct::test::pattern(
            static_cast<std::size_t>(kBatch) * kv_dim, 7, 2, 19);
        const std::vector<float> sentinel(
            static_cast<std::size_t>(kCapacity) * kv_dim, -12345.0f);
        instinct::test::DeviceBuffer device_k;
        instinct::test::DeviceBuffer device_v;
        instinct::test::DeviceBuffer k_caches[kBatch];
        instinct::test::DeviceBuffer v_caches[kBatch];
        float* k_ptrs[kBatch];
        float* v_ptrs[kBatch];
        CHECK(device_k.allocate(k.size() * sizeof(float)));
        CHECK(device_v.allocate(v.size() * sizeof(float)));
        CHECK(device_k.upload(k.data(), k.size() * sizeof(float)));
        CHECK(device_v.upload(v.data(), v.size() * sizeof(float)));
        for (int index = 0; index < kBatch; ++index) {
            CHECK(k_caches[index].allocate(sentinel.size() * sizeof(float)));
            CHECK(v_caches[index].allocate(sentinel.size() * sizeof(float)));
            CHECK(k_caches[index].upload(sentinel.data(),
                                         sentinel.size() * sizeof(float)));
            CHECK(v_caches[index].upload(sentinel.data(),
                                         sentinel.size() * sizeof(float)));
            k_ptrs[index] = static_cast<float*>(k_caches[index].data());
            v_ptrs[index] = static_cast<float*>(v_caches[index].data());
        }
        CHECK(instinct::kernel::cuda::attention_kv_append(
                  static_cast<const float*>(device_k.data()),
                  static_cast<const float*>(device_v.data()), k_ptrs, v_ptrs,
                  positions, kBatch, kv_dim) == Status::Ok);
        for (int index = 0; index < kBatch; ++index) {
            const auto row_begin = static_cast<std::ptrdiff_t>(index) * kv_dim;
            std::vector<float> expected = sentinel;
            std::copy_n(k.begin() + row_begin, kv_dim,
                        expected.begin() +
                            static_cast<std::ptrdiff_t>(positions[index]) * kv_dim);
            expect_out(k_caches[index], expected, "cuda attention kv append k");
            expected = sentinel;
            std::copy_n(v.begin() + row_begin, kv_dim,
                        expected.begin() +
                            static_cast<std::ptrdiff_t>(positions[index]) * kv_dim);
            expect_out(v_caches[index], expected, "cuda attention kv append v");
        }
    }

    instinct::test::DeviceBuffer device_once;
    CHECK(device_once.allocate(4 * sizeof(float)));
    float* pointer = static_cast<float*>(device_once.data());
    float* caches_one[1] = {pointer};
    float* null_cache[1] = {nullptr};
    const int position_one[1] = {1};
    const int position_negative[1] = {-1};
    const auto expect_error = [&](const float* k, const float* v,
                                  float** k_caches, float** v_caches,
                                  const int* positions, int batch, int kv_dim) {
        CHECK(instinct::kernel::cuda::attention_kv_append(
                  k, v, k_caches, v_caches, positions, batch, kv_dim) ==
              Status::Error);
    };
    expect_error(nullptr, pointer, caches_one, caches_one, position_one, 1, 4);
    expect_error(pointer, pointer, nullptr, caches_one, position_one, 1, 4);
    expect_error(pointer, pointer, caches_one, nullptr, position_one, 1, 4);
    expect_error(pointer, pointer, caches_one, caches_one, nullptr, 1, 4);
    expect_error(pointer, pointer, null_cache, caches_one, position_one, 1, 4);
    expect_error(pointer, pointer, caches_one, caches_one, position_negative, 1,
                 4);
    expect_error(pointer, pointer, caches_one, caches_one, position_one, 0, 4);
    expect_error(pointer, pointer, caches_one, caches_one, position_one, 17, 4);
    expect_error(pointer, pointer, caches_one, caches_one, position_one, 1, 0);
}

void check_attention() {
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_out;
    constexpr std::size_t max_values = 1024;  // 2*2*256 for the largest case
    CHECK(device_q.allocate(max_values * sizeof(float)));
    CHECK(device_k.allocate(max_values * sizeof(float)));
    CHECK(device_v.allocate(max_values * sizeof(float)));
    CHECK(device_out.allocate(max_values * sizeof(float)));

    for (int values = 1; values <= 8; ++values) {
        check_case(1, 2, 1, 1, 32 * values, "cuda attention head_dim sweep",
                   device_q, device_k, device_v, device_out);
    }
    check_case(3, 5, 4, 2, 64, "cuda attention prefill+past", device_q, device_k,
               device_v, device_out);
    // The tiled prefill must be bitwise with the row-at-a-time path it replaced,
    // in both span layouts: head dim 32 keeps the lane-strided one, and head dim
    // 256 (a multiple of the 128-float half) is the wide one the tiled kernel and
    // the prefill rows of the row-at-a-time kernel move float4 spans with.
    for (const int head_dim : {32, 256}) {
        constexpr int kRows = 4;
        // Enough warps that the tile's fill gate selects the tiled path
        // (17*96/2 = 816 tiled warps >= 768), and not a multiple of the tile so
        // the partial tail is covered too.
        constexpr int kQ = 4 * kRows + 1;
        constexpr int kKv = kQ + 7;
        const Case c = make_case(kQ, kKv, 96, 1, head_dim);
        const std::size_t bytes = c.q.size() * sizeof(float);
        instinct::test::DeviceBuffer tiled;
        instinct::test::DeviceBuffer rowwise;
        instinct::test::DeviceBuffer big_q;
        instinct::test::DeviceBuffer big_k;
        instinct::test::DeviceBuffer big_v;
        CHECK(tiled.allocate(bytes));
        CHECK(rowwise.allocate(bytes));
        CHECK(big_q.allocate(bytes));
        CHECK(big_k.allocate(c.k.size() * sizeof(float)));
        CHECK(big_v.allocate(c.v.size() * sizeof(float)));
        CHECK(big_q.upload(c.q.data(), bytes));
        CHECK(big_k.upload(c.k.data(), c.k.size() * sizeof(float)));
        CHECK(big_v.upload(c.v.data(), c.v.size() * sizeof(float)));
        const auto* q_ptr = static_cast<const float*>(big_q.data());
        const auto* k_ptr = static_cast<const float*>(big_k.data());
        const auto* v_ptr = static_cast<const float*>(big_v.data());
        CHECK(instinct::kernel::cuda::attention(
                  q_ptr, k_ptr, v_ptr, kQ, kKv, 96, 1, head_dim,
                  static_cast<float*>(tiled.data())) ==
              instinct::kernel::cuda::Status::Ok);
        CHECK(instinct::kernel::cuda::attention_rows(
                  q_ptr, k_ptr, v_ptr, kQ, kKv, 96, 1, head_dim,
                  static_cast<float*>(rowwise.data())) ==
              instinct::kernel::cuda::Status::Ok);
        // The tiled path against the float reference as well: it is the deployed
        // prefill kernel, and the wide layout regroups each lane's dot partial.
        std::vector<float> a(c.q.size());
        std::vector<float> b(c.q.size());
        CHECK(tiled.download(a.data(), bytes));
        CHECK(rowwise.download(b.data(), bytes));
        expect_out(tiled, c.expected, "cuda attention tiled prefill");
        std::size_t first_diff = a.size();
        double max_abs = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double diff = std::fabs(static_cast<double>(a[i]) - b[i]);
            if (diff > 0.0 && first_diff == a.size()) first_diff = i;
            if (diff > max_abs) max_abs = diff;
        }
        std::printf("tiled-vs-rowwise head_dim=%d: %s first_diff=%zu max_abs=%.9g\n",
                    head_dim, first_diff == a.size() ? "bitwise" : "DIFF",
                    first_diff, max_abs);
        CHECK(a == b);
    }
    check_case(1, 4, 4, 1, 32, "cuda attention decode", device_q, device_k, device_v,
               device_out);
    check_case(2, 2, 2, 2, 256, "cuda attention full head_dim", device_q, device_k,
               device_v, device_out);
    check_split(67, 4, 2, 64, 4, "cuda attention split 4");
    check_split(4096, 4, 2, 64, 32, "cuda attention split 32 deep");
    check_split(130, 2, 2, 256, 3, "cuda attention split 3 wide");
    check_split(5, 2, 1, 32, 4, "cuda attention split short");
    // The deep rung's exact deployed tier: the 27B shape at 128 splits selects
    // heads-per-warp 3 (3072 single-head warps is the triple gate's floor).
    check_split(4096, 24, 4, 256, 128, "cuda attention split 128 deep");
    check_split_group_parity();
    for (int values = 1; values <= 8; ++values) {
        check_split(9, 1, 1, 32 * values, 2, "cuda attention split head_dim sweep");
    }
    check_split_q8(4096, 24, 4, 256, 128, "deployed");
    check_split_q8(67, 4, 2, 64, 4, "narrow");
    check_split_q8(130, 2, 2, 256, 3, "wide");
    check_split_policy_table();
    check_prefill_split_route();
    // The 27B prefill shape at the bucket's shallow floor and inside the
    // bucket (256/512/1024 on the narrow rung, 2048/4096 on the mid rung, then
    // 8K/16K/24K/28K/30K/31872 on the deep rung), the bucket's inclusive deep
    // end (32000 and 32768), and a narrow head dim that keeps the lane-strided
    // span layout.
    check_prefill_split(128, 256, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillSplits, 1e-5);
    check_prefill_split(128, 512, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillSplits, 1e-5);
    check_prefill_split(128, 1024, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillSplits, 1e-5);
    check_prefill_split(128, 2048, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillMidSplits, 1e-5);
    check_prefill_split(128, 4096, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillMidSplits, 1e-5);
    check_prefill_split(128, 8192, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 1e-5);
    check_prefill_split(128, 16384, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 5e-5);
    check_prefill_split(128, 24576, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 5e-5);
    check_prefill_split(128, 28672, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 5e-5);
    check_prefill_split(128, 30720, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 5e-5);
    check_prefill_split(128, 31872, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 5e-5);
    check_prefill_split(128, 32000, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 5e-5);
    check_prefill_split(128, 32768, 24, 4, 256,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 5e-5);
    check_prefill_split(16, 8192, 96, 8, 64,
                        instinct::kernel::cuda::kAttentionPrefillDeepSplits, 1e-5);
    check_prefill_split_gated(128, 512, 24, 4, 256,
                              instinct::kernel::cuda::kAttentionPrefillSplits);
    check_prefill_split_gated(16, 256, 96, 8, 64,
                              instinct::kernel::cuda::kAttentionPrefillSplits);
    check_batch(false);
    check_batch(true);
    check_batch_prefetch_bitwise();
    check_qk_norm_rope();
    check_kv_append();

    const float* pointer = static_cast<const float*>(device_q.data());
    float* out = static_cast<float*>(device_out.data());
    using instinct::kernel::cuda::Status;
    auto expect_error = [&](const float* q, const float* k, const float* v, int q_len,
                            int kv_len, int heads, int kv_heads, int head_dim) {
        CHECK(instinct::kernel::cuda::attention(q, k, v, q_len, kv_len, heads,
                                                kv_heads, head_dim, out) ==
              Status::Error);
    };
    auto expect_unsupported = [&](int head_dim) {
        CHECK(instinct::kernel::cuda::attention(pointer, pointer, pointer, 1, 1, 1, 1,
                                                head_dim, out) == Status::Unsupported);
    };
    expect_error(nullptr, pointer, pointer, 1, 1, 1, 1, 32);
    expect_error(pointer, nullptr, pointer, 1, 1, 1, 1, 32);
    expect_error(pointer, pointer, nullptr, 1, 1, 1, 1, 32);
    expect_error(pointer, pointer, pointer, 0, 1, 1, 1, 32);
    expect_error(pointer, pointer, pointer, 2, 1, 1, 1, 32);
    expect_error(pointer, pointer, pointer, 1, 1, 0, 1, 32);
    expect_error(pointer, pointer, pointer, 1, 1, 1, 0, 32);
    expect_error(pointer, pointer, pointer, 1, 1, 3, 2, 32);
    expect_error(pointer, pointer, pointer, 1, 1, 1, 1, 0);
    expect_unsupported(33);
    expect_unsupported(288);
    CHECK(instinct::kernel::cuda::attention_split(pointer, pointer, pointer, 4, 1, 1,
                                                  32, 0, out, out) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_split(pointer, pointer, pointer, 4, 1, 1,
                                                  32, 2, nullptr, out) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_split(pointer, pointer, pointer, 4, 1, 1,
                                                  33, 2, out, out) ==
          Status::Unsupported);
}

// Warm-cache group-decode timing at the 27B shape: 24 heads, 4 KV heads,
// head_dim 256, 8 sequences. One warp per (sequence, head) walks keys in
// order, so the per-warp latency chain bounds the kernel; `splits` > 0 times
// the deployed split-KV path (split + combine) used from depth 64 on.
void time_attention_group(int kv_len, int splits, int batch = 8,
                          bool unique_kv = false) {
    CHECK(batch <= instinct::kernel::cuda::kBatchKernelMax);
    constexpr int heads = 24;
    constexpr int kv_heads = 4;
    constexpr int head_dim = 256;
    const auto q = instinct::test::pattern(heads * head_dim, 5, 7, 13);
    const auto k =
        instinct::test::pattern(kv_len * kv_heads * head_dim, 3, 11, 17);
    const auto v =
        instinct::test::pattern(kv_len * kv_heads * head_dim, 7, 2, 19);
    const std::size_t partial_values =
        splits > 0 ? instinct::kernel::cuda::attention_split_scratch(
                         heads, splits, head_dim)
                   : 0;
    // q/k/v are read-only: one shared allocation each keeps the setup small;
    // only out (and the split scratch) differ per sequence.
    instinct::test::DeviceBuffer shared_q;
    instinct::test::DeviceBuffer shared_k;
    instinct::test::DeviceBuffer shared_v;
    CHECK(shared_q.allocate(q.size() * sizeof(float)));
    CHECK(shared_k.allocate(k.size() * sizeof(float)));
    CHECK(shared_v.allocate(v.size() * sizeof(float)));
    CHECK(shared_q.upload(q.data(), q.size() * sizeof(float)));
    CHECK(shared_k.upload(k.data(), k.size() * sizeof(float)));
    CHECK(shared_v.upload(v.data(), v.size() * sizeof(float)));
    const auto* shared_q_ptr = static_cast<const float*>(shared_q.data());
    const auto* shared_k_ptr = static_cast<const float*>(shared_k.data());
    const auto* shared_v_ptr = static_cast<const float*>(shared_v.data());
    instinct::test::DeviceBuffer device_out[instinct::kernel::cuda::kBatchKernelMax];
    instinct::test::DeviceBuffer device_partials[instinct::kernel::cuda::kBatchKernelMax];
    instinct::test::DeviceBuffer device_k[instinct::kernel::cuda::kBatchKernelMax];
    instinct::test::DeviceBuffer device_v[instinct::kernel::cuda::kBatchKernelMax];
    const float* q_ptrs[instinct::kernel::cuda::kBatchKernelMax];
    const float* k_ptrs[instinct::kernel::cuda::kBatchKernelMax];
    const float* v_ptrs[instinct::kernel::cuda::kBatchKernelMax];
    float* out_ptrs[instinct::kernel::cuda::kBatchKernelMax];
    float* partial_ptrs[instinct::kernel::cuda::kBatchKernelMax];
    int lens[instinct::kernel::cuda::kBatchKernelMax];
    int split_counts[instinct::kernel::cuda::kBatchKernelMax];
    for (int index = 0; index < batch; ++index) {
        CHECK(device_out[index].allocate(q.size() * sizeof(float)));
        if (partial_values > 0) {
            CHECK(device_partials[index].allocate(partial_values * sizeof(float)));
        }
        q_ptrs[index] = shared_q_ptr;
        if (unique_kv) {
            // Serving gives every sequence its own KV cache; the shared-KV
            // rows above let L2 dedupe the reads, so this mode is the
            // bandwidth-bound regime the gate's benefit must survive.
            CHECK(device_k[index].allocate(k.size() * sizeof(float)));
            CHECK(device_v[index].allocate(v.size() * sizeof(float)));
            CHECK(device_k[index].upload(k.data(), k.size() * sizeof(float)));
            CHECK(device_v[index].upload(v.data(), v.size() * sizeof(float)));
            k_ptrs[index] = static_cast<const float*>(device_k[index].data());
            v_ptrs[index] = static_cast<const float*>(device_v[index].data());
        } else {
            k_ptrs[index] = shared_k_ptr;
            v_ptrs[index] = shared_v_ptr;
        }
        out_ptrs[index] = static_cast<float*>(device_out[index].data());
        partial_ptrs[index] = static_cast<float*>(device_partials[index].data());
        lens[index] = kv_len;
        split_counts[index] = splits;
    }
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start) == cudaSuccess);
    CHECK(cudaEventCreate(&stop) == cudaSuccess);
    const auto run = [&] {
        if (splits > 0) {
            return instinct::kernel::cuda::attention_split_batch(
                q_ptrs, k_ptrs, v_ptrs, lens, split_counts, partial_ptrs,
                out_ptrs, batch, heads, kv_heads, head_dim);
        }
        return instinct::kernel::cuda::attention_batch(
            q_ptrs, k_ptrs, v_ptrs, lens, out_ptrs, batch, heads, kv_heads,
            head_dim);
    };
    // The shims synchronize the stream on return unless a DeferSync is live;
    // defer so the event window measures the kernel, not the host round-trip.
    instinct::kernel::cuda::DeferSync defer;
    instinct::kernel::cuda::Status status = instinct::kernel::cuda::Status::Ok;
    for (int warmup = 0; warmup < 2; ++warmup) {
        status = run();
    }
    CHECK(cudaEventRecord(start) == cudaSuccess);
    constexpr int kReps = 10;
    for (int rep = 0; rep < kReps; ++rep) {
        status = run();
    }
    CHECK(cudaEventRecord(stop) == cudaSuccess);
    CHECK(cudaEventSynchronize(stop) == cudaSuccess);
    CHECK(defer.finish(status) == instinct::kernel::cuda::Status::Ok);
    float elapsed_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop) == cudaSuccess);
    const int heads_per_warp =
        splits > 0 ? instinct::kernel::cuda::attention_split_heads_per_warp(
                         heads, kv_heads,
                         static_cast<long long>(heads) * splits * batch, splits)
                   : 1;
    std::printf(
        "attention group kv_len=%d splits=%d batch=%d heads_per_warp=%d"
        "%s: %.1f us/call\n",
        kv_len, splits, batch, heads_per_warp, unique_kv ? " unique_kv" : "",
        elapsed_ms * 1000.0f / kReps);
    CHECK(cudaEventDestroy(start) == cudaSuccess);
    CHECK(cudaEventDestroy(stop) == cudaSuccess);
}
}  // namespace

// Prefill attention: q_len query rows over kv_len keys at the 27B shape, one
// layer. The deployed kernel runs one warp per (query, head) and re-reads the
// whole key prefix per query row; the key-split rung's bucket routes its chunk
// range through the split/combine pair, so those rows pass the scratch the
// engine's workspace would. `probe_splits > 0` calls the split entry directly
// at a shape the route does not take, which paired with the routed row at the
// same shape is the rung's mechanism measurement.
void time_attention_prefill(int q_len, int kv_len, int probe_splits = 0) {
    constexpr int heads = 24;
    constexpr int kv_heads = 4;
    constexpr int head_dim = 256;
    const auto q = instinct::test::pattern(q_len * heads * head_dim, 5, 7, 13);
    const auto k = instinct::test::pattern(kv_len * kv_heads * head_dim, 3, 11, 17);
    const auto v = instinct::test::pattern(kv_len * kv_heads * head_dim, 7, 2, 19);
    const int splits =
        probe_splits > 0
            ? probe_splits
            : instinct::kernel::cuda::attention_prefill_splits(q_len, kv_len, heads);
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_out;
    instinct::test::DeviceBuffer device_partials;
    CHECK(device_q.allocate(q.size() * sizeof(float)));
    CHECK(device_k.allocate(k.size() * sizeof(float)));
    CHECK(device_v.allocate(v.size() * sizeof(float)));
    CHECK(device_out.allocate(q.size() * sizeof(float)));
    CHECK(device_q.upload(q.data(), q.size() * sizeof(float)));
    CHECK(device_k.upload(k.data(), k.size() * sizeof(float)));
    CHECK(device_v.upload(v.data(), v.size() * sizeof(float)));
    float* partials = nullptr;
    if (splits > 0) {
        const std::size_t partial_bytes =
            instinct::kernel::cuda::attention_prefill_split_scratch(
                q_len, heads, splits, head_dim) *
            sizeof(float);
        CHECK(device_partials.allocate(partial_bytes));
        partials = static_cast<float*>(device_partials.data());
    }
    const auto run = [&] {
        const float* q_ptr = static_cast<const float*>(device_q.data());
        const float* k_ptr = static_cast<const float*>(device_k.data());
        const float* v_ptr = static_cast<const float*>(device_v.data());
        float* out_ptr = static_cast<float*>(device_out.data());
        if (probe_splits > 0) {
            return instinct::kernel::cuda::attention_prefill_split(
                q_ptr, k_ptr, v_ptr, q_len, kv_len, heads, kv_heads, head_dim,
                probe_splits, partials, out_ptr);
        }
        return instinct::kernel::cuda::attention(q_ptr, k_ptr, v_ptr, q_len, kv_len,
                                                 heads, kv_heads, head_dim, out_ptr,
                                                 partials);
    };
    instinct::kernel::cuda::DeferSync defer;
    instinct::kernel::cuda::Status status = instinct::kernel::cuda::Status::Ok;
    for (int warmup = 0; warmup < 1; ++warmup) status = run();
    cudaEvent_t start;
    cudaEvent_t stop;
    CHECK(cudaEventCreate(&start) == cudaSuccess);
    CHECK(cudaEventCreate(&stop) == cudaSuccess);
    CHECK(cudaEventRecord(start) == cudaSuccess);
    constexpr int kReps = 3;
    for (int rep = 0; rep < kReps; ++rep) status = run();
    CHECK(cudaEventRecord(stop) == cudaSuccess);
    CHECK(cudaEventSynchronize(stop) == cudaSuccess);
    CHECK(defer.finish(status) == instinct::kernel::cuda::Status::Ok);
    float elapsed_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop) == cudaSuccess);
    char route[16] = "";
    if (splits > 0) std::snprintf(route, sizeof(route), " splits=%d", splits);
    std::printf("attention prefill q_len=%d kv_len=%d%s: %.1f us/call\n", q_len,
                kv_len, route, elapsed_ms * 1000.0f / kReps);
    CHECK(cudaEventDestroy(start) == cudaSuccess);
    CHECK(cudaEventDestroy(stop) == cudaSuccess);
}

int main() {
    return instinct::test::run_cuda_test("CUDA attention", [] {
        check_attention();
        // Baseline (non-split) and the split ladder: {kv_len, splits}. Each
        // depth keeps the chosen rung plus its fastest adjacent alternatives;
        // 32K/16 was dropped once 64 won there (16 is neither the pick nor an
        // adjacent rung). The 16K/32K rows carry the deep 128 rung, its 64
        // neighbour and the 32 rung below, and 16K is the first depth that
        // routes to 128.
        const int cases[][2] = {
            {32, 0},   {256, 0},  {128, 4},  {256, 8},  {256, 16},
            {512, 8},  {512, 16}, {1024, 16}, {1024, 32}, {2048, 16},
            {2048, 32}, {2048, 64}, {4096, 16}, {4096, 32}, {4096, 64},
            {8192, 16}, {8192, 32}, {8192, 64}, {16384, 32}, {16384, 64},
            {16384, 128}, {32768, 32}, {32768, 64}, {32768, 128},
        };
        for (const auto& entry : cases) {
            time_attention_group(entry[0], entry[1]);
        }
        // Serving-shaped groups: c=1..4 at 1K-32K. The pair gate turns on at
        // 768 pair warps, so these rows exercise both split kernels (the
        // batch tier's 32-token bursts stay below it). The 16K/32K rows carry
        // the deep rung's 128 splits next to the shipped 64, so the deployed
        // single-request rows show the rung's mechanism door.
        const int serving_cases[][2] = {
            {1024, 16},   {1024, 32},   {2048, 32},   {8192, 64},   {8192, 32},
            {16384, 64},  {16384, 128}, {32768, 64},  {32768, 32},  {32768, 128}};
        for (int batch = 1; batch <= 4; ++batch) {
            for (const auto& entry : serving_cases) {
                time_attention_group(entry[0], entry[1], batch);
            }
        }
        // Serving-like traffic: every sequence owns its KV cache, so the
        // kernel reads 8x the unique bytes the shared-KV rows above touch.
        // The deep rung's 128 rows measure the group tier the ladder now
        // selects at these depths; the 32 rows keep the rung below visible.
        const int unique_cases[][2] = {{8192, 64},  {8192, 32},
                                       {16384, 128}, {16384, 64}, {16384, 32},
                                       {32768, 128}, {32768, 64}, {32768, 32}};
        for (const auto& entry : unique_cases) {
            time_attention_group(entry[0], entry[1], 8, true);
        }
        // Prefill chunks: 128-token chunks (the server default) against the
        // key prefixes a long prompt actually reaches. Every row at or above
        // the key-split bucket's 256-key floor carries the split route, with
        // 255 just below it as the unsplit control; 32000 is its first
        // unsplit row, so the direct split probe after the table repeats that
        // shape through the split/combine pair against the table's unsplit row.
        // The last row is the serial single-token decode shape: it shares the
        // prefill launcher, so the block-width change must not regress it.
        const int prefill_cases[][2] = {{32, 512},   {128, 255},  {128, 256},
                                        {128, 512},  {128, 1024}, {128, 2048},
                                        {128, 3072}, {128, 4096}, {128, 6144},
                                        {128, 8192}, {128, 12288}, {128, 16384},
                                        {128, 24576}, {128, 28672}, {128, 30720},
                                        {128, 31872}, {128, 32000}, {128, 32768},
                                        {1, 8192}};
        for (const auto& entry : prefill_cases) {
            time_attention_prefill(entry[0], entry[1]);
        }
        time_attention_prefill(128, 32000,
                               instinct::kernel::cuda::kAttentionPrefillSplits);
    });
}
