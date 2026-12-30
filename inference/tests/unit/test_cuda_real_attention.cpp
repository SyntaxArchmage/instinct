#include "qwen3.8-27b/cuda/attention.h"

#include "cuda_fixture.h"
#include "kernel/cuda/attention.h"
#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/full_attention.h"
#include "qwen3.8-27b/weights.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// The group and serial paths must agree bit for bit, so compare the encodings
// rather than a tolerance: a signed-zero flip or a different NaN payload still
// means two different kernels ran.
void expect_bitwise(const std::vector<float>& actual,
                    const std::vector<float>& expected, const char* name) {
    CHECK(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (std::memcmp(&actual[i], &expected[i], sizeof(float)) == 0) continue;
        throw std::runtime_error(std::string(name) + ": not bitwise at " +
                                 std::to_string(i) + ": " +
                                 std::to_string(actual[i]) + " vs " +
                                 std::to_string(expected[i]));
    }
}

// The deployed decode cells: eight sequences taking one decode step over `past`
// keys. The 8K cell (8191 past keys) runs the 128-split rung for both shapes;
// the 4K cell (4096 past keys) runs the 16-head 96-split rung and the 24-head
// 128-split rung. Both paths start from identical pattern-filled caches, and
// the group seam (project + core_batch + out) must reproduce eight serial
// full_attention_block decodes bitwise, so a tier, partition or co-location
// change cannot move the deployed rows without this test noticing.
void check_deep_group_decode(
    const instinct::models::qwen38::Config& config,
    const instinct::models::qwen38::cuda::DeviceAttentionWeights& weights,
    const instinct::models::qwen38::cuda::DeviceRopeTables& rope, int kPast) {
    using instinct::kernel::cuda::Status;
    using instinct::models::qwen38::cuda::DeviceAttentionState;
    using instinct::models::qwen38::cuda::DeviceAttentionWorkspace;
    constexpr int kSequences = 8;
    const int hidden = static_cast<int>(config.embedding_length);
    const int heads = static_cast<int>(config.head_count);
    const int kv_heads = static_cast<int>(config.head_count_kv);
    const int head_dim = static_cast<int>(config.key_length);
    // decode_splits(kPast + 1, heads): the rung the model ladder picks at this
    // depth and shape (128 for both shapes at 8K, 96 for the 16-head 4K cell);
    // the batch split cases in test_cuda_attention cover the kernel itself.
    const int kSplits =
        instinct::models::qwen38::cuda::decode_splits(kPast + 1, heads);
    const int q_dim = heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const std::size_t out_values =
        static_cast<std::size_t>(kSequences) * hidden;

    const std::vector<float> k_rows = instinct::test::pattern(
        static_cast<std::size_t>(kPast) * kv_dim, 3, 11, 17);
    const std::vector<float> v_rows = instinct::test::pattern(
        static_cast<std::size_t>(kPast) * kv_dim, 7, 2, 19);
    const std::vector<float> x = instinct::test::pattern(out_values, 5, 7, 13);
    const std::size_t kv_bytes = k_rows.size() * sizeof(float);

    // One cache set per path, filled identically: the parity claim is about the
    // decode step, so the past rows must not differ between the two runs.
    DeviceAttentionState group_states[kSequences];
    DeviceAttentionState serial_states[kSequences];
    for (int index = 0; index < kSequences; ++index) {
        for (DeviceAttentionState* state :
             {&group_states[index], &serial_states[index]}) {
            CHECK(state->reserve(kPast + 1, kv_dim, kPast));
            CHECK(state->k.upload(k_rows.data(), kv_bytes));
            CHECK(state->v.upload(v_rows.data(), kv_bytes));
        }
    }

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_expected;
    instinct::test::DeviceBuffer device_actual;
    CHECK(device_x.allocate(out_values * sizeof(float)));
    CHECK(device_expected.allocate(out_values * sizeof(float)));
    CHECK(device_actual.allocate(out_values * sizeof(float)));
    CHECK(device_x.upload(x.data(), out_values * sizeof(float)));
    const float* x_device = static_cast<const float*>(device_x.data());

    // Reference: eight serial block decodes, one sequence each.
    DeviceAttentionWorkspace serial_workspace;
    float* expected = static_cast<float*>(device_expected.data());
    for (int index = 0; index < kSequences; ++index) {
        const std::size_t offset = static_cast<std::size_t>(index) * hidden;
        CHECK(instinct::models::qwen38::cuda::full_attention_block(
                  config, weights, rope, x_device + offset, 1, kPast,
                  &serial_states[index], &serial_workspace,
                  expected + offset) == Status::Ok);
    }

    // The group path a serving decode step takes: one projection launch, one
    // core launch, one output launch for the whole group.
    DeviceAttentionWorkspace group_workspace;
    CHECK(group_workspace.reserve(kSequences, hidden, q_dim));
    instinct::test::DeviceBuffer row_k;
    instinct::test::DeviceBuffer row_v;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kSequences) * kv_dim * sizeof(float);
    CHECK(row_k.allocate(row_bytes));
    CHECK(row_v.allocate(row_bytes));
    DeviceAttentionState* states[kSequences];
    int positions[kSequences];
    for (int index = 0; index < kSequences; ++index) {
        states[index] = &group_states[index];
        positions[index] = kPast;
    }
    CHECK(instinct::models::qwen38::cuda::attention_project(
              config, weights, x_device, kSequences, &group_workspace,
              static_cast<float*>(row_k.data()),
              static_cast<float*>(row_v.data())) == Status::Ok);
    CHECK(instinct::models::qwen38::cuda::attention_core_batch(
              config, weights, rope,
              static_cast<const float*>(group_workspace.qg.data()),
              static_cast<float*>(row_k.data()),
              static_cast<const float*>(row_v.data()), states, positions,
              kSequences, &group_workspace) == Status::Ok);
    CHECK(instinct::models::qwen38::cuda::attention_out(
              config, weights,
              static_cast<const float*>(group_workspace.attn.data()),
              kSequences, x_device,
              static_cast<float*>(device_actual.data())) == Status::Ok);

    const int group_heads_per_warp =
        instinct::kernel::cuda::attention_split_heads_per_warp(
            heads, kv_heads,
            static_cast<long long>(heads) * kSplits * kSequences, kSplits);
    const int serial_heads_per_warp =
        instinct::kernel::cuda::attention_split_heads_per_warp(
            heads, kv_heads, static_cast<long long>(heads) * kSplits, kSplits);
    std::printf("real CUDA full_attention group decode: sequences=%d past=%d "
                "splits=%d group heads_per_warp=%d serial heads_per_warp=%d\n",
                kSequences, kPast, kSplits, group_heads_per_warp,
                serial_heads_per_warp);
    // The 27B (ratio 6) reaches the triple tier and the 9B (ratio 4) the pair
    // tier, and the serial reference reaches the same tier one sequence at a
    // time; batch and serial still have to agree bit for bit. At the 9B's 4K
    // cell 96 splits keeps 16 * 96 / 2 = 768 pair warps on the pair gate.
    const int ratio = heads / kv_heads;
    CHECK(ratio == 6 || ratio == 4);
    const int expected_heads_per_warp = ratio == 6 ? 3 : 2;
    CHECK(group_heads_per_warp == expected_heads_per_warp);
    CHECK(serial_heads_per_warp == expected_heads_per_warp);

    std::vector<float> group_out(out_values);
    std::vector<float> serial_out(out_values);
    CHECK(device_actual.download(group_out.data(), out_values * sizeof(float)));
    CHECK(device_expected.download(serial_out.data(),
                                   out_values * sizeof(float)));
    expect_bitwise(group_out, serial_out,
                   "cuda real full_attention group decode");
}

// The shallow grouped decode cell: four sequences at distinct depth totals
// below the split-KV rung (32/46/53/63 keys, the burst's grouped range), so
// attention_core_batch runs the prefetched attention_batch kernel. The group
// seam (project + core_batch + out) must reproduce four serial
// full_attention_block decodes bitwise.
void check_shallow_group_decode(
    const instinct::models::qwen38::Config& config,
    const instinct::models::qwen38::cuda::DeviceAttentionWeights& weights,
    const instinct::models::qwen38::cuda::DeviceRopeTables& rope) {
    using instinct::kernel::cuda::Status;
    using instinct::models::qwen38::cuda::DeviceAttentionState;
    using instinct::models::qwen38::cuda::DeviceAttentionWorkspace;
    constexpr int kSequences = 4;
    const int positions[kSequences] = {31, 45, 52, 62};
    constexpr int kMaxPast = 62;
    const int hidden = static_cast<int>(config.embedding_length);
    const int heads = static_cast<int>(config.head_count);
    const int kv_heads = static_cast<int>(config.head_count_kv);
    const int head_dim = static_cast<int>(config.key_length);
    const int q_dim = heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const std::size_t out_values =
        static_cast<std::size_t>(kSequences) * hidden;

    const std::vector<float> k_rows = instinct::test::pattern(
        static_cast<std::size_t>(kMaxPast) * kv_dim, 3, 11, 17);
    const std::vector<float> v_rows = instinct::test::pattern(
        static_cast<std::size_t>(kMaxPast) * kv_dim, 7, 2, 19);
    const std::vector<float> x = instinct::test::pattern(out_values, 5, 7, 13);

    DeviceAttentionState group_states[kSequences];
    DeviceAttentionState serial_states[kSequences];
    DeviceAttentionState* state_ptrs[kSequences];
    for (int index = 0; index < kSequences; ++index) {
        const std::size_t prefix_bytes =
            static_cast<std::size_t>(positions[index]) * kv_dim * sizeof(float);
        for (DeviceAttentionState* state :
             {&group_states[index], &serial_states[index]}) {
            CHECK(state->reserve(positions[index] + 1, kv_dim,
                                 positions[index]));
            CHECK(state->k.upload(k_rows.data(), prefix_bytes));
            CHECK(state->v.upload(v_rows.data(), prefix_bytes));
        }
        state_ptrs[index] = &group_states[index];
    }

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_expected;
    instinct::test::DeviceBuffer device_actual;
    CHECK(device_x.allocate(out_values * sizeof(float)));
    CHECK(device_expected.allocate(out_values * sizeof(float)));
    CHECK(device_actual.allocate(out_values * sizeof(float)));
    CHECK(device_x.upload(x.data(), out_values * sizeof(float)));
    const float* x_device = static_cast<const float*>(device_x.data());

    // Reference: four serial block decodes, one sequence each.
    DeviceAttentionWorkspace serial_workspace;
    float* expected = static_cast<float*>(device_expected.data());
    for (int index = 0; index < kSequences; ++index) {
        const std::size_t offset = static_cast<std::size_t>(index) * hidden;
        CHECK(instinct::models::qwen38::cuda::full_attention_block(
                  config, weights, rope, x_device + offset, 1, positions[index],
                  &serial_states[index], &serial_workspace,
                  expected + offset) == Status::Ok);
    }

    // The group path a serving decode step takes: one projection launch, one
    // grouped attention launch for the whole group, one output launch.
    DeviceAttentionWorkspace group_workspace;
    CHECK(group_workspace.reserve(kSequences, hidden, q_dim));
    instinct::test::DeviceBuffer row_k;
    instinct::test::DeviceBuffer row_v;
    const std::size_t row_bytes =
        static_cast<std::size_t>(kSequences) * kv_dim * sizeof(float);
    CHECK(row_k.allocate(row_bytes));
    CHECK(row_v.allocate(row_bytes));
    float* actual = static_cast<float*>(device_actual.data());
    CHECK(instinct::models::qwen38::cuda::attention_project(
              config, weights, x_device, kSequences, &group_workspace,
              static_cast<float*>(row_k.data()),
              static_cast<float*>(row_v.data())) == Status::Ok);
    CHECK(instinct::models::qwen38::cuda::attention_core_batch(
              config, weights, rope,
              static_cast<const float*>(group_workspace.qg.data()),
              static_cast<float*>(row_k.data()),
              static_cast<const float*>(row_v.data()), state_ptrs, positions,
              kSequences, &group_workspace) == Status::Ok);
    CHECK(instinct::models::qwen38::cuda::attention_out(
              config, weights,
              static_cast<const float*>(group_workspace.attn.data()),
              kSequences, x_device, actual) == Status::Ok);

    std::vector<float> group_out(out_values);
    std::vector<float> serial_out(out_values);
    CHECK(device_actual.download(group_out.data(), out_values * sizeof(float)));
    CHECK(device_expected.download(serial_out.data(),
                                   out_values * sizeof(float)));
    expect_bitwise(group_out, serial_out,
                   "cuda real shallow group decode");
    std::printf("real CUDA full_attention shallow group decode: sequences=%d "
                "pasts=31/45/52/62 group=bitwise\n", kSequences);
}

void check_real_attention() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    instinct::loader::GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path),
                                                   &gguf_error);
    if (!gguf) throw std::runtime_error("parse_gguf: " + gguf_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};

    std::string error;
    const auto config = instinct::models::qwen38::parse_config(*gguf, &error);
    if (!config) throw std::runtime_error("parse_config: " + error);
    std::uint32_t layer = 0;
    while (layer < config->block_count &&
           !instinct::models::qwen38::is_full_attention_layer(*config, layer)) {
        ++layer;
    }
    if (layer >= config->block_count) {
        throw std::runtime_error("model has no full-attention layer");
    }
    const auto block = instinct::models::qwen38::bind_block(*gguf, file, *config, layer,
                                                            &error);
    if (!block) throw std::runtime_error("bind_block: " + error);
    if (!block->full_attention) throw std::runtime_error("layer is not full attention");

    const auto host = block->attention_view();
    const int hidden = static_cast<int>(config->embedding_length);
    const int heads = static_cast<int>(config->head_count);
    const int kv_heads = static_cast<int>(config->head_count_kv);
    const int head_dim = static_cast<int>(config->key_length);
    const int seq = 2;
    const std::vector<float> x = instinct::test::pattern(
        static_cast<std::size_t>(seq) * hidden, 5, 7, 13);
    instinct::models::qwen38::FullAttentionState host_state;
    std::vector<float> expected(x.size());
    instinct::models::qwen38::full_attention_block(*config, host, x.data(), seq, 0,
                                                   host_state, expected.data());

    auto weights = instinct::models::qwen38::cuda::upload_attention_weights(
        *config, host, &error);
    if (!weights) throw std::runtime_error("upload_attention_weights: " + error);
    instinct::models::qwen38::cuda::DeviceAttentionState state;
    instinct::models::qwen38::cuda::DeviceAttentionWorkspace workspace;
    instinct::models::qwen38::cuda::DeviceRopeTables rope;
    CHECK(instinct::models::qwen38::cuda::upload_rope_tables(*config, &rope));
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = x.size() * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(instinct::models::qwen38::cuda::full_attention_block(
              *config, *weights, rope,
              static_cast<const float*>(device_x.data()), seq, 0, &state,
              &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(x.size());
    CHECK(device_out.download(actual.data(), bytes));
    std::printf("real CUDA full_attention layer=%u: seq=%d hidden=%d heads=%d "
                "kv_heads=%d head_dim=%d\n",
                layer, seq, hidden, heads, kv_heads, head_dim);
    // Q4_0 tail/decode activations are quantized for dp4a; measured 0.024 absolute
    // and 0.02 relative here (the f32 CPU reference sees raw activations).
    instinct::test::expect_close(actual, expected, "cuda real full_attention", 0.05,
                                 0.05);

    // Append one more token through the same cache to exercise KV growth.
    const std::vector<float> x2 =
        instinct::test::pattern(static_cast<std::size_t>(hidden), 7, 3, 11);
    std::vector<float> expected2(x2.size());
    instinct::models::qwen38::full_attention_block(*config, host, x2.data(), 1, seq,
                                                   host_state, expected2.data());
    CHECK(device_x.upload(x2.data(), x2.size() * sizeof(float)));
    CHECK(instinct::models::qwen38::cuda::full_attention_block(
              *config, *weights, rope,
              static_cast<const float*>(device_x.data()), 1, seq, &state,
              &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual2(x2.size());
    CHECK(device_out.download(actual2.data(), x2.size() * sizeof(float)));
    instinct::test::expect_close(actual2, expected2, "cuda real full_attention append",
                                 0.05, 0.05);

    // The deployed deep cells: the group seam must match the serial block
    // bitwise at 8K depth (where only the group path reaches the G=3 tier) and
    // at the 4K cell (4096 past keys, where the 16-head 9B takes the 96-split
    // rung and the 24-head 27B keeps 128).
    check_deep_group_decode(*config, *weights, rope, 8191);
    check_deep_group_decode(*config, *weights, rope, 4096);
    // The shallow grouped cell exercises the D=6 prefetched attention_batch
    // kernel over the burst's 33..63-key depth range.
    check_shallow_group_decode(*config, *weights, rope);

    // The decode split ladder, pinned at every rung boundary and its neighbours
    // for both deployed head counts: the boundaries are 64 (shallow 8 -> 4),
    // 256 (4 -> 8), 1024 (8 -> 64), 4096 (64 -> 128 on 24 heads, 64 -> 96 on 16
    // heads) and 8192 (96 -> 128 on 16 heads), and 63/255/1023/2048/8193/16383
    // are interior points that a re-constant must not turn into a rung.
    // Returning the 1024 rung to 32 gives the ctx-1024 decode G=1 single-head
    // streams with twice the K/V traffic, moving the 128 rung back up to 16384
    // puts the single-request 4K decode on the 64-split pair grid the deep rows
    // measure underfilled (0.28 of the warp capacity), the 9B's 16-head 4K
    // band at 128 splits is 342 blocks = 1.24 waves on the 46-SM 3070 while 96
    // splits is 256 blocks = 0.93 wave at the same pair gate (768 pair warps),
    // and 24 heads must keep 128 there (96 splits drops single_head_warps/3 to
    // 768, below the 1024 triple gate, back to G=2 with 50% more K/V reads), so
    // the table is the regression guard.
    struct RungPin {
        int total;
        int heads;
        int splits;
    };
    const RungPin rungs[] = {
        {63, 16, 8},     {64, 16, 4},     {255, 16, 4},    {256, 16, 8},
        {1023, 16, 8},   {1024, 16, 64},  {2048, 16, 64},  {4095, 16, 64},
        {4096, 16, 96},  {8191, 16, 96},  {8192, 16, 128}, {8193, 16, 128},
        {16383, 16, 128},{16384, 16, 128},{16385, 16, 128},{32768, 16, 128},
        {63, 24, 8},     {64, 24, 4},     {255, 24, 4},    {256, 24, 8},
        {1023, 24, 8},   {1024, 24, 64},  {2048, 24, 64},  {4095, 24, 64},
        {4096, 24, 128}, {8191, 24, 128}, {8192, 24, 128}, {8193, 24, 128},
        {16383, 24, 128},{16384, 24, 128},{16385, 24, 128},{32768, 24, 128}};
    for (const RungPin& pin : rungs) {
        CHECK(instinct::models::qwen38::cuda::decode_splits(pin.total,
                                                            pin.heads) ==
              pin.splits);
    }
}
}  // namespace

int main() {
    if (std::getenv("INSTINCT_TEST_MODEL") == nullptr) {
        std::printf("real CUDA attention skipped (set INSTINCT_TEST_MODEL)\n");
        return 77;
    }
    return instinct::test::run_cuda_test("CUDA real full_attention",
                                         check_real_attention);
}
