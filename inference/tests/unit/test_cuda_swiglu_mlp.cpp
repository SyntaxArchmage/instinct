#include "qwen3.8-27b/cuda/swiglu_mlp.h"

#include "cuda_fixture.h"
#include "gguf_fixture.h"
#include "qwen38_fixture.h"
#include "qwen3.8-27b/swiglu_mlp.h"

#include <cstddef>
#include <string>
#include <vector>

namespace {
void check_mlp() {
    using instinct::kernel::kTypeQ4_0;
    using instinct::kernel::kTypeQ4_1;
    using instinct::kernel::kTypeQ8_0;
    const auto config = instinct::test::tiny_config();
    const int hidden = static_cast<int>(config.embedding_length);
    const int ffn = static_cast<int>(config.feed_forward_length);
    const int seq = 3;

    const std::vector<float> norm = instinct::test::pattern(hidden, 7, 3, 11);
    const instinct::test::Bytes gate =
        instinct::test::q4_0_data(static_cast<std::size_t>(ffn) * hidden, 1);
    const instinct::test::Bytes up =
        instinct::test::q4_0_data(static_cast<std::size_t>(ffn) * hidden, 2);
    const instinct::test::Bytes down =
        instinct::test::q4_1_data(static_cast<std::size_t>(hidden) * ffn);
    const instinct::models::qwen38::SwiGluWeights host{
        norm.data(), {gate.data(), kTypeQ4_0}, {up.data(), kTypeQ4_0},
        {down.data(), kTypeQ4_1}};

    const std::vector<float> x = instinct::test::pattern(seq * hidden, 5, 7, 13);
    std::vector<float> expected(x.size());
    instinct::models::qwen38::swiglu_mlp_block(config, host, x.data(), seq,
                                               expected.data());

    std::string error;
    auto weights = instinct::models::qwen38::cuda::upload_mlp_weights(config, host,
                                                                      &error);
    CHECK(weights.has_value());
    instinct::models::qwen38::cuda::DeviceMlpWorkspace workspace;

    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = x.size() * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(instinct::models::qwen38::cuda::swiglu_mlp_block(
              config, *weights, static_cast<const float*>(device_x.data()), seq,
              &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(x.size());
    CHECK(device_out.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, "cuda swiglu_mlp", 1e-4, 1e-4);

    // out may alias x.
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(instinct::models::qwen38::cuda::swiglu_mlp_block(
              config, *weights, static_cast<const float*>(device_x.data()), seq,
              &workspace, static_cast<float*>(device_x.data())) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(device_x.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, "cuda swiglu_mlp alias", 1e-4,
                                 1e-4);

    // A smaller seq reuses the larger workspace.
    const std::vector<float> x1 = instinct::test::pattern(hidden, 5, 7, 13);
    std::vector<float> expected1(x1.size());
    instinct::models::qwen38::swiglu_mlp_block(config, host, x1.data(), 1,
                                               expected1.data());
    CHECK(device_x.upload(x1.data(), x1.size() * sizeof(float)));
    CHECK(instinct::models::qwen38::cuda::swiglu_mlp_block(
              config, *weights, static_cast<const float*>(device_x.data()), 1,
              &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual1(x1.size());
    CHECK(device_out.download(actual1.data(), x1.size() * sizeof(float)));
    instinct::test::expect_close(actual1, expected1, "cuda swiglu_mlp reuse", 1e-4,
                                 1e-4);

    // Unsupported dimensions or weight types are rejected before launching.
    auto bad_config = instinct::test::tiny_config();
    bad_config.embedding_length = 0;
    CHECK(!instinct::models::qwen38::cuda::upload_mlp_weights(bad_config, host,
                                                              &error));
    bad_config = instinct::test::tiny_config();
    bad_config.feed_forward_length = 0;
    CHECK(!instinct::models::qwen38::cuda::upload_mlp_weights(bad_config, host,
                                                              &error));
    auto missing = host;
    missing.post_attention_norm = nullptr;
    CHECK(!instinct::models::qwen38::cuda::upload_mlp_weights(config, missing, &error));
    auto unsupported = host;
    unsupported.gate.type = 1;
    CHECK(!instinct::models::qwen38::cuda::upload_mlp_weights(config, unsupported,
                                                              &error));
    const instinct::test::Bytes q8 =
        instinct::test::q8_0_data(static_cast<std::size_t>(ffn) * hidden);
    auto q8_gate = host;
    q8_gate.gate = {q8.data(), kTypeQ8_0};
    CHECK(!instinct::models::qwen38::cuda::upload_mlp_weights(config, q8_gate, &error));
    CHECK(instinct::models::qwen38::cuda::swiglu_mlp_block(
              config, *weights, nullptr, seq, &workspace,
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::models::qwen38::cuda::swiglu_mlp_block(
              config, *weights, static_cast<const float*>(device_x.data()), 0,
              &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::models::qwen38::cuda::swiglu_mlp_block(
              config, *weights, static_cast<const float*>(device_x.data()), seq,
              nullptr, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA swiglu_mlp", check_mlp);
}
