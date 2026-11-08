#include "qwen3.8-27b/cuda/attention.h"

#include "cuda_fixture.h"
#include "qwen38_fixture.h"
#include "qwen3.8-27b/full_attention.h"

#include <cstddef>
#include <string>
#include <vector>

namespace {
void check_attention_block() {
    using instinct::kernel::kTypeF32;
    const auto config = instinct::test::tiny_config();
    const int hidden = static_cast<int>(config.embedding_length);
    const int heads = static_cast<int>(config.head_count);
    const int kv_heads = static_cast<int>(config.head_count_kv);
    const int head_dim = static_cast<int>(config.key_length);
    const int q_dim = heads * head_dim;
    const int kv_dim = kv_heads * head_dim;

    const std::vector<float> attn_norm = instinct::test::pattern(hidden, 7, 3, 11);
    const std::vector<float> q_norm = instinct::test::pattern(head_dim, 5, 2, 13);
    const std::vector<float> k_norm = instinct::test::pattern(head_dim, 3, 7, 17);
    const std::vector<float> wq =
        instinct::test::pattern(static_cast<std::size_t>(2) * q_dim * hidden, 5, 7, 13);
    const std::vector<float> wk =
        instinct::test::pattern(static_cast<std::size_t>(kv_dim) * hidden, 3, 5, 11);
    const std::vector<float> wv =
        instinct::test::pattern(static_cast<std::size_t>(kv_dim) * hidden, 7, 2, 19);
    const std::vector<float> wo =
        instinct::test::pattern(static_cast<std::size_t>(hidden) * q_dim, 2, 9, 17);
    const instinct::models::qwen38::FullAttentionWeights host{
        attn_norm.data(), {wq.data(), kTypeF32}, {wk.data(), kTypeF32},
        {wv.data(), kTypeF32},   {wo.data(), kTypeF32}, q_norm.data(),
        k_norm.data()};

    instinct::models::qwen38::FullAttentionState host_state;
    std::string error;
    auto weights = instinct::models::qwen38::cuda::upload_attention_weights(config, host,
                                                                           &error);
    CHECK(weights.has_value());
    instinct::models::qwen38::cuda::DeviceAttentionState state;
    instinct::models::qwen38::cuda::DeviceAttentionWorkspace workspace;
    instinct::models::qwen38::cuda::DeviceRopeTables rope;
    CHECK(instinct::models::qwen38::cuda::upload_rope_tables(config, &rope));
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_out;
    constexpr int kMaxTokens = 64;
    CHECK(device_x.allocate(static_cast<std::size_t>(kMaxTokens) * hidden *
                            sizeof(float)));
    CHECK(device_out.allocate(static_cast<std::size_t>(kMaxTokens) * hidden *
                              sizeof(float)));

    auto run = [&](int seq, int past, const std::vector<float>& x,
                   const char* name, bool alias, int position = -1) {
        std::vector<float> expected(x.size());
        instinct::models::qwen38::full_attention_block(config, host, x.data(), seq, past,
                                                       host_state, expected.data(),
                                                       position);
        const std::size_t bytes = x.size() * sizeof(float);
        CHECK(device_x.upload(x.data(), bytes));
        float* out = alias ? static_cast<float*>(device_x.data())
                           : static_cast<float*>(device_out.data());
        CHECK(instinct::models::qwen38::cuda::full_attention_block(
                  config, *weights, rope,
                  static_cast<const float*>(device_x.data()), seq, past, &state,
                  &workspace, out, position) ==
              instinct::kernel::cuda::Status::Ok);
        std::vector<float> actual(x.size());
        if (alias) {
            CHECK(device_x.download(actual.data(), bytes));
        } else {
            CHECK(device_out.download(actual.data(), bytes));
        }
        instinct::test::expect_close(actual, expected, name, 1e-4, 1e-4);
    };

    const std::vector<float> x1 =
        instinct::test::pattern(static_cast<std::size_t>(3) * hidden, 5, 7, 13);
    run(3, 0, x1, "cuda attention block prefill", false);
    const std::vector<float> x2 =
        instinct::test::pattern(static_cast<std::size_t>(2) * hidden, 7, 3, 11);
    run(2, 3, x2, "cuda attention block append", false);
    const std::vector<float> x3 =
        instinct::test::pattern(static_cast<std::size_t>(1) * hidden, 3, 2, 19);
    run(1, 5, x3, "cuda attention block decode alias", true);

    // total >= 64 turns on the four-way split-KV decode path.
    const std::vector<float> long_prompt =
        instinct::test::pattern(static_cast<std::size_t>(63) * hidden, 9, 4, 7);
    run(63, 0, long_prompt, "cuda attention block long prefill", false);
    const std::vector<float> decode =
        instinct::test::pattern(static_cast<std::size_t>(1) * hidden, 3, 8, 5);
    run(1, 63, decode, "cuda attention block split decode alias", true);

    // MTP-style draft: the KV slot (past) and the RoPE position diverge, and
    // two draft steps advance both.
    const std::vector<float> draft1 =
        instinct::test::pattern(static_cast<std::size_t>(1) * hidden, 2, 5, 23);
    run(1, 64, draft1, "cuda attention block explicit position", false, 100);
    const std::vector<float> draft2 =
        instinct::test::pattern(static_cast<std::size_t>(1) * hidden, 4, 3, 29);
    run(1, 65, draft2, "cuda attention block explicit position second", false, 101);

    auto unsupported = host;
    unsupported.wq.type = 1;
    CHECK(!instinct::models::qwen38::cuda::upload_attention_weights(config, unsupported,
                                                                    &error));
    auto bad_config = config;
    bad_config.head_count = 0;
    CHECK(!instinct::models::qwen38::cuda::upload_attention_weights(bad_config, host,
                                                                    &error));
    auto missing = host;
    missing.attn_norm = nullptr;
    CHECK(!instinct::models::qwen38::cuda::upload_attention_weights(config, missing,
                                                                    &error));
    CHECK(instinct::models::qwen38::cuda::full_attention_block(
              config, *weights, rope, nullptr, 1, 6, &state, &workspace,
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::models::qwen38::cuda::full_attention_block(
              config, *weights, rope,
              static_cast<const float*>(device_x.data()), 1, -1,
              &state, &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::models::qwen38::cuda::full_attention_block(
              config, *weights, rope,
              static_cast<const float*>(device_x.data()), 1, 6, nullptr,
              &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::models::qwen38::cuda::full_attention_block(
              config, *weights, rope,
              static_cast<const float*>(device_x.data()), 1, 6, &state,
              nullptr, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA full attention block",
                                         check_attention_block);
}
