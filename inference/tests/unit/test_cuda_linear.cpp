#include "kernel/cuda/linear.h"

#include "cuda_fixture.h"
#include "gguf_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
void check_parity(const instinct::test::Bytes& weight, std::int32_t type, int out_dim,
                  int in_dim, int seq, const char* name) {
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    std::vector<float> expected(static_cast<std::size_t>(seq) * out_dim);
    CHECK(instinct::kernel::linear(weight.data(), type, x.data(), seq, out_dim, in_dim,
                                   expected.data()));

    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_y;
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t y_bytes = expected.size() * sizeof(float);
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_y.allocate(y_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(instinct::kernel::cuda::linear(
              device_weight.data(), type, static_cast<const float*>(device_x.data()),
              seq, out_dim, in_dim, static_cast<float*>(device_y.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(expected.size());
    CHECK(device_y.download(actual.data(), y_bytes));
    instinct::test::expect_close(actual, expected, name);
}

void check_residual(const instinct::test::Bytes& weight, std::int32_t type, int out_dim,
                    int in_dim, int seq, const char* name) {
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    const std::vector<float> residual =
        instinct::test::pattern(static_cast<std::size_t>(seq) * out_dim, 3, 5, 17);
    std::vector<float> product(static_cast<std::size_t>(seq) * out_dim);
    CHECK(instinct::kernel::linear(weight.data(), type, x.data(), seq, out_dim, in_dim,
                                   product.data()));
    std::vector<float> expected(product.size());
    for (std::size_t i = 0; i < product.size(); ++i) {
        expected[i] = product[i] + residual[i];
    }

    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_residual;
    instinct::test::DeviceBuffer device_y;
    const std::size_t x_bytes = x.size() * sizeof(float);
    const std::size_t y_bytes = expected.size() * sizeof(float);
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_residual.allocate(y_bytes));
    CHECK(device_y.allocate(y_bytes));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(device_residual.upload(residual.data(), y_bytes));
    CHECK(instinct::kernel::cuda::linear_residual(
              device_weight.data(), type, static_cast<const float*>(device_x.data()),
              seq, out_dim, in_dim,
              static_cast<const float*>(device_residual.data()),
              static_cast<float*>(device_y.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(expected.size());
    CHECK(device_y.download(actual.data(), y_bytes));
    instinct::test::expect_close(actual, expected, name);

    // y may alias the residual buffer.
    CHECK(device_residual.upload(residual.data(), y_bytes));
    CHECK(instinct::kernel::cuda::linear_residual(
              device_weight.data(), type, static_cast<const float*>(device_x.data()),
              seq, out_dim, in_dim,
              static_cast<const float*>(device_residual.data()),
              static_cast<float*>(device_residual.data())) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(device_residual.download(actual.data(), y_bytes));
    instinct::test::expect_close(actual, expected, name);
}

void check_linear() {
    constexpr int out_dim = 64;
    constexpr int in_dim = 256;
    constexpr int seq = 3;
    const auto weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(out_dim) * in_dim);
    check_parity(weight, instinct::test::kQ4_0, out_dim, in_dim, seq, "cuda linear");

    using instinct::kernel::cuda::Status;
    auto call = [&](const void* w, std::int32_t type, int s, int columns) {
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer device_y;
        CHECK(device_x.allocate(static_cast<std::size_t>(seq) * in_dim * sizeof(float)));
        CHECK(device_y.allocate(static_cast<std::size_t>(seq) * out_dim * sizeof(float)));
        return instinct::kernel::cuda::linear(
            w, type, static_cast<const float*>(device_x.data()), s, out_dim, columns,
            static_cast<float*>(device_y.data()));
    };
    CHECK(call(nullptr, instinct::test::kQ4_0, seq, in_dim) == Status::Error);
    CHECK(call(weight.data(), instinct::test::kQ4_0, 0, in_dim) == Status::Error);
    CHECK(call(weight.data(), instinct::test::kQ4_0, seq, in_dim - 1) == Status::Error);
    CHECK(call(weight.data(), 1, seq, in_dim) == Status::Unsupported);
    CHECK(instinct::kernel::cuda::linear(weight.data(), 1, nullptr, seq, out_dim, in_dim,
                                         nullptr) == Status::Error);

    check_parity(instinct::test::q4_0_data(32), instinct::test::kQ4_0, 1, 32, 65536,
                 "cuda linear chunked seq");
    check_parity(weight, instinct::test::kQ4_0, out_dim, in_dim, 9,
                 "cuda linear q4_0 seq9");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(16) * 512),
                 instinct::test::kQ4_0, 16, 512, 3,
                 "cuda linear q4_0 two warp passes");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(16) * 128),
                 instinct::test::kQ4_0, 16, 128, 3, "cuda linear q4_0 four units");
    // Units not divisible by the eight units a quad warp covers, including the
    // single-unit case, exercise unit slots that have no unit.
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(16) * 288),
                 instinct::test::kQ4_0, 16, 288, 3, "cuda linear q4_0 unit tail");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(16) * 288),
                 instinct::test::kQ4_0, 16, 288, 4,
                 "cuda linear q4_0 unit tail seq4");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(8) * 96),
                 instinct::test::kQ4_0, 8, 96, 2, "cuda linear q4_0 three units");
    check_parity(instinct::test::q4_0_data(static_cast<std::size_t>(8) * 32),
                 instinct::test::kQ4_0, 8, 32, 2, "cuda linear q4_0 one unit");
    check_parity(instinct::test::f32_data(
                     static_cast<std::size_t>(32) * 512, 7, 3),
                 instinct::kernel::kTypeF32, 32, 512, 2, "cuda linear f32");
    check_parity(instinct::test::f32_data(static_cast<std::size_t>(16) * 288, 7, 3),
                 instinct::kernel::kTypeF32, 16, 288, 2, "cuda linear f32 unit tail");
    check_parity(instinct::test::q4_1_data(
                     static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ4_1, 32, 512, 2, "cuda linear q4_1");
    check_parity(instinct::test::q4_1_data(static_cast<std::size_t>(16) * 288),
                 instinct::kernel::kTypeQ4_1, 16, 288, 2,
                 "cuda linear q4_1 unit tail");
    check_parity(instinct::test::q4_1_data(32), instinct::kernel::kTypeQ4_1, 1, 32,
                 65536, "cuda linear q4_1 chunked seq");
    check_parity(instinct::test::q6_k_data(
                     static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ6_K, 32, 512, 9, "cuda linear q6_k");
    check_parity(instinct::test::q5_k_data(
                     static_cast<std::size_t>(32) * 512),
                 instinct::kernel::kTypeQ5_K, 32, 512, 9, "cuda linear q5_k");
    check_parity(instinct::test::q5_k_data(
                     static_cast<std::size_t>(8) * 2048),
                 instinct::kernel::kTypeQ5_K, 8, 2048, 1,
                 "cuda linear q5_k lane full warp");
    check_residual(weight, instinct::test::kQ4_0, out_dim, in_dim, seq,
                   "cuda linear residual q4_0");
    check_residual(instinct::test::f32_data(static_cast<std::size_t>(32) * 512, 7, 3),
                   instinct::kernel::kTypeF32, 32, 512, 4,
                   "cuda linear residual f32");
    check_residual(instinct::test::q5_k_data(static_cast<std::size_t>(8) * 2048),
                   instinct::kernel::kTypeQ5_K, 8, 2048, 4,
                   "cuda linear residual q5_k");
    check_residual(instinct::test::q5_k_data(static_cast<std::size_t>(8) * 2048),
                   instinct::kernel::kTypeQ5_K, 8, 2048, 1,
                   "cuda linear residual q5_k lane");

    {
        instinct::test::DeviceBuffer device_x;
        instinct::test::DeviceBuffer device_y;
        CHECK(device_x.allocate(static_cast<std::size_t>(seq) * in_dim *
                                sizeof(float)));
        CHECK(device_y.allocate(static_cast<std::size_t>(seq) * out_dim *
                                sizeof(float)));
        CHECK(instinct::kernel::cuda::linear_residual(
                  weight.data(), instinct::test::kQ4_0,
                  static_cast<const float*>(device_x.data()), seq, out_dim, in_dim,
                  nullptr, static_cast<float*>(device_y.data())) == Status::Error);
    }
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA linear", check_linear); }
