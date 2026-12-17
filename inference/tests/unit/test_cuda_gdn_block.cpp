#include "qwen3.8-27b/cuda/gdn.h"

#include "cuda_fixture.h"
#include "qwen38_fixture.h"
#include "qwen3.8-27b/gdn.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace {
void check_gdn_block() {
    using instinct::kernel::kTypeF32;
    const auto config = instinct::test::tiny_config();
    const int hidden = static_cast<int>(config.embedding_length);
    const int d_inner = static_cast<int>(config.ssm_inner_size);
    const int head_k_dim = static_cast<int>(config.ssm_state_size);
    const int n_k_heads = static_cast<int>(config.ssm_group_count);
    const int n_v_heads = static_cast<int>(config.ssm_time_step_rank);
    const int conv_kernel = static_cast<int>(config.ssm_conv_kernel);
    const int head_v_dim = d_inner / n_v_heads;
    const int q_dim = head_k_dim * n_k_heads;
    const int conv_channels = d_inner + 2 * q_dim;

    const std::vector<float> attn_norm = instinct::test::pattern(hidden, 7, 3, 11);
    const std::vector<float> wqkv = instinct::test::pattern(
        static_cast<std::size_t>(conv_channels) * hidden, 5, 7, 13);
    const std::vector<float> z = instinct::test::pattern(
        static_cast<std::size_t>(d_inner) * hidden, 3, 5, 11);
    const std::vector<float> conv1d = instinct::test::pattern(
        static_cast<std::size_t>(conv_channels) * conv_kernel, 7, 2, 19);
    const std::vector<float> beta_proj = instinct::test::pattern(
        static_cast<std::size_t>(n_v_heads) * hidden, 2, 9, 17);
    const std::vector<float> alpha_proj = instinct::test::pattern(
        static_cast<std::size_t>(n_v_heads) * hidden, 5, 3, 13);
    const std::vector<float> dt_bias = instinct::test::pattern(n_v_heads, 3, 2, 5);
    const std::vector<float> a = instinct::test::pattern(n_v_heads, 7, 1, 11);
    const std::vector<float> ssm_norm = instinct::test::pattern(head_v_dim, 5, 7, 13);
    const std::vector<float> ssm_out = instinct::test::pattern(
        static_cast<std::size_t>(hidden) * d_inner, 2, 5, 11);
    const instinct::models::qwen38::GdnWeights host{
        attn_norm.data(), {wqkv.data(), kTypeF32},
        {z.data(), kTypeF32}, conv1d.data(),
        {beta_proj.data(), kTypeF32}, {alpha_proj.data(), kTypeF32},
        dt_bias.data(), a.data(), ssm_norm.data(),
        {ssm_out.data(), kTypeF32}};

    instinct::models::qwen38::GdnState host_state;
    std::string error;
    auto weights = instinct::models::qwen38::cuda::upload_gdn_weights(config, host,
                                                                     &error);
    CHECK(weights.has_value());
    instinct::models::qwen38::cuda::DeviceGdnState state;
    instinct::models::qwen38::cuda::DeviceGdnWorkspace workspace;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_out;
    CHECK(device_x.allocate(static_cast<std::size_t>(3) * hidden * sizeof(float)));
    CHECK(device_out.allocate(static_cast<std::size_t>(3) * hidden * sizeof(float)));

    auto run = [&](int seq, int past, const std::vector<float>& x,
                   const char* name, bool alias) {
        std::vector<float> expected(x.size());
        instinct::models::qwen38::gdn_block(config, host, x.data(), seq, past,
                                            host_state, expected.data());
        const std::size_t bytes = x.size() * sizeof(float);
        CHECK(device_x.upload(x.data(), bytes));
        float* out = alias ? static_cast<float*>(device_x.data())
                           : static_cast<float*>(device_out.data());
        CHECK(instinct::models::qwen38::cuda::gdn_block(
                  config, *weights, static_cast<const float*>(device_x.data()), seq,
                  past, &state, &workspace, out) ==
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
    run(3, 0, x1, "cuda gdn block prefill", false);
    const std::vector<float> x2 =
        instinct::test::pattern(static_cast<std::size_t>(2) * hidden, 7, 3, 11);
    run(2, 3, x2, "cuda gdn block append", false);
    const std::vector<float> x3 =
        instinct::test::pattern(static_cast<std::size_t>(1) * hidden, 3, 2, 19);
    run(1, 5, x3, "cuda gdn block decode alias", true);

    // Batched decode core + out: gdn_core_batch fills the term-filled q8
    // handle through the fused RMS producer, and gdn_out consumes it live; the
    // result must stay bitwise/tolerant with per-sequence gdn_block calls.
    {
        constexpr int kBatch = 2;
        const std::vector<float> xb = instinct::test::pattern(
            static_cast<std::size_t>(kBatch) * hidden, 9, 4, 17);
        instinct::test::DeviceBuffer device_xb;
        instinct::test::DeviceBuffer device_batch_out;
        instinct::test::DeviceBuffer device_serial_out;
        CHECK(device_xb.allocate(xb.size() * sizeof(float)));
        CHECK(device_batch_out.allocate(xb.size() * sizeof(float)));
        CHECK(device_serial_out.allocate(xb.size() * sizeof(float)));
        CHECK(device_xb.upload(xb.data(), xb.size() * sizeof(float)));
        const float* xb_ptr = static_cast<const float*>(device_xb.data());
        using instinct::models::qwen38::cuda::DeviceGdnState;
        using instinct::models::qwen38::cuda::DeviceGdnWorkspace;
        DeviceGdnState serial_states[kBatch];
        DeviceGdnState batch_states[kBatch];
        DeviceGdnWorkspace serial_workspaces[kBatch];
        for (int index = 0; index < kBatch; ++index) {
            CHECK(batch_states[index].reserve(
                static_cast<std::size_t>(conv_kernel) * conv_channels,
                static_cast<std::size_t>(n_v_heads) * head_k_dim * head_v_dim));
            CHECK(instinct::models::qwen38::cuda::gdn_block(
                      config, *weights,
                      xb_ptr + static_cast<std::size_t>(index) * hidden, 1, 0,
                      &serial_states[index], &serial_workspaces[index],
                      static_cast<float*>(device_serial_out.data()) +
                          static_cast<std::size_t>(index) * hidden) ==
                  instinct::kernel::cuda::Status::Ok);
        }
        DeviceGdnWorkspace batch_workspace;
        CHECK(instinct::models::qwen38::cuda::gdn_project(
                  config, *weights, xb_ptr, kBatch, &batch_workspace) ==
              instinct::kernel::cuda::Status::Ok);
        DeviceGdnState* state_ptrs[kBatch];
        int pasts[kBatch] = {0, 0};
        for (int index = 0; index < kBatch; ++index) {
            state_ptrs[index] = &batch_states[index];
        }
        instinct::kernel::cuda::Q4Activation ssm_activation;
        CHECK(instinct::models::qwen38::cuda::gdn_core_batch(
                  config, *weights, &batch_workspace, state_ptrs, pasts, kBatch,
                  &ssm_activation) == instinct::kernel::cuda::Status::Ok);
        CHECK(ssm_activation.seq == kBatch);
        CHECK(ssm_activation.in_dim == d_inner);
        CHECK(ssm_activation.generation != 0);
        CHECK(ssm_activation.with_terms);
        CHECK(instinct::models::qwen38::cuda::gdn_out(
                  config, *weights,
                  static_cast<const float*>(batch_workspace.o.data()), kBatch,
                  xb_ptr, static_cast<float*>(device_batch_out.data()),
                  &ssm_activation) == instinct::kernel::cuda::Status::Ok);
        std::vector<float> batch_out(xb.size());
        std::vector<float> serial_out(xb.size());
        CHECK(device_batch_out.download(batch_out.data(),
                                         xb.size() * sizeof(float)));
        CHECK(device_serial_out.download(serial_out.data(),
                                         xb.size() * sizeof(float)));
        double max_abs = 0.0;
        for (std::size_t i = 0; i < batch_out.size(); ++i) {
            max_abs = std::max(max_abs,
                               std::fabs(static_cast<double>(batch_out[i]) -
                                         serial_out[i]));
        }
        std::printf("cuda gdn batch core+out batch-vs-single: %s max_abs=%.9g\n",
                    max_abs == 0.0 ? "bitwise" : "DIFF", max_abs);
        CHECK(max_abs == 0.0);
    }

    auto unsupported = host;
    unsupported.wqkv.type = 1;
    CHECK(!instinct::models::qwen38::cuda::upload_gdn_weights(config, unsupported,
                                                              &error));
    auto bad_config = config;
    bad_config.ssm_inner_size = 0;
    CHECK(!instinct::models::qwen38::cuda::upload_gdn_weights(bad_config, host, &error));
    auto missing = host;
    missing.attn_norm = nullptr;
    CHECK(!instinct::models::qwen38::cuda::upload_gdn_weights(config, missing, &error));
    CHECK(instinct::models::qwen38::cuda::gdn_block(
              config, *weights, nullptr, 1, 6, &state, &workspace,
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::models::qwen38::cuda::gdn_block(
              config, *weights, static_cast<const float*>(device_x.data()), 1, -1,
              &state, &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::models::qwen38::cuda::gdn_block(
              config, *weights, static_cast<const float*>(device_x.data()), 1, 6,
              nullptr, &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
    CHECK(instinct::models::qwen38::cuda::gdn_block(
              config, *weights, static_cast<const float*>(device_x.data()), 1, 6,
              &state, nullptr, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Error);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA GDN block", check_gdn_block);
}
