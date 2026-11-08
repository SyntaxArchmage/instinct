#include "qwen3.8-27b/cuda/attention.h"

#include "cuda_fixture.h"
#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/full_attention.h"
#include "qwen3.8-27b/weights.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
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
