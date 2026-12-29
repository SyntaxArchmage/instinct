#include "kernel/cuda/embedding.h"
#include "kernel/cuda/linear.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"
#include "kernel/quant.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "runtime/cuda/device_matrix.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check_tensor(const instinct::loader::GgufModel& gguf,
                  const instinct::loader::MappedFile& file, const char* name,
                  std::initializer_list<std::int32_t> allowed_types) {
    const auto* tensor = gguf.find_tensor(name);
    CHECK(tensor != nullptr);
    CHECK(tensor->n_dims == 2);
    bool type_ok = false;
    for (const std::int32_t type : allowed_types) {
        type_ok = type_ok || tensor->type == type;
    }
    CHECK(type_ok);
    const int in_dim = static_cast<int>(tensor->ne[0]);
    const int out_dim = static_cast<int>(tensor->ne[1]);
    const auto view = instinct::loader::tensor_data(gguf, *tensor, file);
    CHECK(view.has_value());

    const std::vector<float> x = instinct::test::pattern(in_dim);
    std::vector<float> expected(out_dim);
    auto cpu_linear = [&] {
        return instinct::kernel::linear(view->data, tensor->type, x.data(), out_dim,
                                        in_dim, expected.data());
    };
    CHECK(cpu_linear());  // warm-up
    const auto cpu_start = std::chrono::steady_clock::now();
    CHECK(cpu_linear());
    const double cpu_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - cpu_start)
            .count();

    instinct::runtime::cuda::DeviceMatrix device_weight;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_y;
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t y_bytes = expected.size() * sizeof(float);
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_y.allocate(y_bytes));
    const auto upload_start = std::chrono::steady_clock::now();
    CHECK(device_weight.upload(view->data, tensor->type, out_dim, in_dim));
    CHECK(device_x.upload(x.data(), x_bytes));
    const double upload_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - upload_start)
            .count();
    auto gpu_linear = [&] {
        return instinct::kernel::cuda::linear(
            device_weight.data(), device_weight.type(),
            static_cast<const float*>(device_x.data()), 1, device_weight.out_dim(),
            device_weight.in_dim(), static_cast<float*>(device_y.data()));
    };
    CHECK(gpu_linear() == instinct::kernel::cuda::Status::Ok);  // warm-up
    const auto gpu_start = std::chrono::steady_clock::now();
    CHECK(gpu_linear() == instinct::kernel::cuda::Status::Ok);
    const double gpu_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - gpu_start)
            .count();

    std::vector<float> actual(out_dim);
    CHECK(device_y.download(actual.data(), y_bytes));
    std::printf("real CUDA matrix %s: type=%d out=%d in=%d weight=%.0f MB cpu=%.3f s "
                "upload=%.3f s gpu=%.3f s\n",
                tensor->name.c_str(), tensor->type, out_dim, in_dim,
                static_cast<double>(view->bytes) / (1u << 20), cpu_seconds,
                upload_seconds, gpu_seconds);
    // Q4_0 and Q5_K quantize their activations before dp4a, so those types
    // carry activation-quantization error (measured 0.0028 and 0.0016 absolute
    // here); the exact f32 and Q4_1 lanes keep the tight comparison. The
    // Q5_K decode path moved to dp4a in c0f9938, which updated test_cuda_linear
    // but not this CPU-vs-GPU comparison.
    const bool quantized = instinct::kernel::cuda::linear_quantizes_activation(
        device_weight.type());
    instinct::test::expect_close(actual, expected, "cuda real matrix",
                                 quantized ? 0.02 : 1e-3, quantized ? 0.02 : 1e-4);
}

void check_embedding(const instinct::loader::GgufModel& gguf,
                     const instinct::loader::MappedFile& file) {
    const auto* tensor = gguf.find_tensor("token_embd.weight");
    CHECK(tensor != nullptr);
    CHECK(tensor->n_dims == 2);
    CHECK(tensor->type == instinct::kernel::kTypeQ4_0);
    const int hidden = static_cast<int>(tensor->ne[0]);
    const int vocab = static_cast<int>(tensor->ne[1]);
    const auto view = instinct::loader::tensor_data(gguf, *tensor, file);
    CHECK(view.has_value());

    const std::int32_t tokens[] = {0, 1000, vocab - 1};
    constexpr int count = sizeof(tokens) / sizeof(tokens[0]);
    const std::size_t row_bytes =
        instinct::kernel::quant_row_bytes(tensor->type, hidden);
    CHECK(row_bytes != 0);
    std::vector<std::uint8_t> rows(static_cast<std::size_t>(count) * row_bytes);
    const auto* table = static_cast<const std::uint8_t*>(view->data);
    for (int row = 0; row < count; ++row) {
        std::memcpy(rows.data() + static_cast<std::size_t>(row) * row_bytes,
                    table + static_cast<std::size_t>(tokens[row]) * row_bytes,
                    row_bytes);
    }
    const std::int32_t compact_tokens[] = {0, 1, 2};
    std::vector<float> expected(static_cast<std::size_t>(count) * hidden);
    for (int row = 0; row < count; ++row) {
        CHECK(instinct::kernel::embedding_lookup(
            rows.data(), tensor->type, compact_tokens[row], hidden,
            expected.data() + static_cast<std::size_t>(row) * hidden));
    }

    instinct::test::DeviceBuffer device_table;
    instinct::test::DeviceBuffer device_tokens;
    instinct::test::DeviceBuffer device_out;
    const std::size_t out_bytes = expected.size() * sizeof(float);
    CHECK(device_table.allocate(rows.size()));
    CHECK(device_tokens.allocate(sizeof(compact_tokens)));
    CHECK(device_out.allocate(out_bytes));
    CHECK(device_table.upload(rows.data(), rows.size()));
    CHECK(device_tokens.upload(compact_tokens, sizeof(compact_tokens)));
    CHECK(instinct::kernel::cuda::embedding_lookup(
              device_table.data(), tensor->type,
              static_cast<const std::int32_t*>(device_tokens.data()), count, hidden,
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(expected.size());
    CHECK(device_out.download(actual.data(), out_bytes));
    std::printf("real CUDA embedding token_embd.weight: type=%d vocab=%d hidden=%d "
                "rows=%d weight=%.0f KB\n",
                tensor->type, vocab, hidden, count,
                static_cast<double>(rows.size()) / 1024);
    instinct::test::expect_close(actual, expected, "cuda real embedding", 1e-4, 1e-4);
}

void check_real_matrix() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    instinct::loader::GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path),
                                                   &gguf_error);
    if (!gguf) throw std::runtime_error("parse_gguf: " + gguf_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};
    check_embedding(*gguf, file);
    check_tensor(*gguf, file, "output.weight", {instinct::kernel::kTypeQ6_K});
    check_tensor(*gguf, file, "blk.0.ssm_out.weight", {instinct::kernel::kTypeQ5_K});
    check_tensor(*gguf, file, "blk.0.ffn_down.weight", {instinct::kernel::kTypeQ4_1});
    check_tensor(*gguf, file, "blk.0.ffn_gate.weight", {instinct::kernel::kTypeQ4_0});
    // The narrow alpha/beta projection is f32 in the 27B and q8_0 in the 9B;
    // either way the CUDA linear must agree with the CPU reference.
    check_tensor(*gguf, file, "blk.0.ssm_alpha.weight",
                 {instinct::kernel::kTypeF32, instinct::kernel::kTypeQ8_0});
}
}  // namespace

int main() {
    if (std::getenv("INSTINCT_TEST_MODEL") == nullptr) {
        std::printf("real CUDA matrix skipped (set INSTINCT_TEST_MODEL)\n");
        return 77;
    }
    return instinct::test::run_cuda_test("CUDA real matrix", check_real_matrix);
}
