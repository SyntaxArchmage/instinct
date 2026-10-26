#include "kernel/cuda/linear.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"
#include "kernel/quant.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "runtime/cuda/device_matrix.h"

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check_tensor(const instinct::loader::GgufModel& gguf,
                  const instinct::loader::MappedFile& file, const char* name,
                  std::int32_t type) {
    const auto* tensor = gguf.find_tensor(name);
    CHECK(tensor != nullptr);
    CHECK(tensor->n_dims == 2);
    CHECK(tensor->type == type);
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
    instinct::test::expect_close(actual, expected, "cuda real matrix", 1e-3, 1e-4);
}

void check_real_matrix() {
    const char* path = std::getenv("INSTINCT_TEST_MODEL");
    instinct::loader::GgufError gguf_error;
    const auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path),
                                                   &gguf_error);
    if (!gguf) throw std::runtime_error("parse_gguf: " + gguf_error.message);
    instinct::loader::MappedFile file{std::filesystem::path(path)};
    check_tensor(*gguf, file, "output.weight", instinct::kernel::kTypeQ6_K);
    check_tensor(*gguf, file, "blk.0.ssm_out.weight", instinct::kernel::kTypeQ5_K);
    check_tensor(*gguf, file, "blk.0.ffn_down.weight", instinct::kernel::kTypeQ4_1);
    check_tensor(*gguf, file, "blk.0.ssm_alpha.weight", instinct::kernel::kTypeF32);
}
}  // namespace

int main() {
    if (std::getenv("INSTINCT_TEST_MODEL") == nullptr) {
        std::printf("real CUDA matrix skipped (set INSTINCT_TEST_MODEL)\n");
        return 77;
    }
    return instinct::test::run_cuda_test("CUDA real matrix", check_real_matrix);
}
