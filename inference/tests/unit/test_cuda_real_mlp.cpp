#include "qwen3.8-27b/cuda/swiglu_mlp.h"

#include "cuda_fixture.h"
#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/swiglu_mlp.h"
#include "qwen3.8-27b/weights.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check_real_mlp() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    instinct::loader::GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path),
                                                   &gguf_error);
    if (!gguf) throw std::runtime_error("parse_gguf: " + gguf_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};

    std::string error;
    const auto config = instinct::models::qwen38::parse_config(*gguf, &error);
    if (!config) throw std::runtime_error("parse_config: " + error);
    const auto block = instinct::models::qwen38::bind_block(*gguf, file, *config, 0,
                                                            &error);
    if (!block) throw std::runtime_error("bind_block: " + error);

    const auto host = block->mlp_view();
    const int hidden = static_cast<int>(config->embedding_length);
    const int ffn = static_cast<int>(config->feed_forward_length);
    const int seq = 2;
    const std::vector<float> x = instinct::test::pattern(
        static_cast<std::size_t>(seq) * hidden, 5, 7, 13);
    std::vector<float> expected(x.size());
    instinct::models::qwen38::swiglu_mlp_block(*config, host, x.data(), seq,
                                               expected.data());

    auto weights = instinct::models::qwen38::cuda::upload_mlp_weights(*config, host,
                                                                      &error);
    if (!weights) throw std::runtime_error("upload_mlp_weights: " + error);
    instinct::models::qwen38::cuda::DeviceMlpWorkspace workspace;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_out;
    const std::size_t bytes = x.size() * sizeof(float);
    CHECK(device_x.allocate(bytes));
    CHECK(device_out.allocate(bytes));
    CHECK(device_x.upload(x.data(), bytes));
    CHECK(instinct::models::qwen38::cuda::swiglu_mlp_block(
              *config, *weights, static_cast<const float*>(device_x.data()), seq,
              &workspace, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(x.size());
    CHECK(device_out.download(actual.data(), bytes));
    std::printf("real CUDA swiglu_mlp blk.0: seq=%d hidden=%d ffn=%d\n", seq, hidden,
                ffn);
    // Q4_0 tail/decode activations are quantized for dp4a; measured 0.0016 absolute.
    instinct::test::expect_close(actual, expected, "cuda real swiglu_mlp", 0.02, 0.02);
}
}  // namespace

int main() {
    if (std::getenv("INSTINCT_TEST_MODEL") == nullptr) {
        std::printf("real CUDA MLP skipped (set INSTINCT_TEST_MODEL)\n");
        return 77;
    }
    return instinct::test::run_cuda_test("CUDA real swiglu_mlp", check_real_mlp);
}
