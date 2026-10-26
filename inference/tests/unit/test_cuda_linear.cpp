#include "kernel/cuda/linear.h"

#include "cuda_fixture.h"
#include "gguf_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <vector>

namespace {
void check_chunked_seq() {
    constexpr int out_dim = 1;
    constexpr int in_dim = 32;
    constexpr int seq = 65536;
    const auto weight = instinct::test::q4_0_data(in_dim);
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    std::vector<float> expected(seq);
    CHECK(instinct::kernel::linear(weight.data(), instinct::test::kQ4_0, x.data(), seq,
                                   out_dim, in_dim, expected.data()));

    instinct::test::DeviceBuffer device_weight;
    instinct::test::DeviceBuffer device_x;
    instinct::test::DeviceBuffer device_y;
    const std::size_t x_bytes = x.size() * sizeof(float);
    CHECK(device_weight.allocate(weight.size()));
    CHECK(device_x.allocate(x_bytes));
    CHECK(device_y.allocate(expected.size() * sizeof(float)));
    CHECK(device_weight.upload(weight.data(), weight.size()));
    CHECK(device_x.upload(x.data(), x_bytes));
    CHECK(instinct::kernel::cuda::linear(
        device_weight.data(), instinct::test::kQ4_0,
        static_cast<const float*>(device_x.data()), seq, out_dim, in_dim,
        static_cast<float*>(device_y.data())));
    std::vector<float> actual(expected.size());
    CHECK(device_y.download(actual.data(), actual.size() * sizeof(float)));
    instinct::test::expect_close(actual, expected, "cuda linear chunked seq");
}

void check_linear() {
    constexpr int out_dim = 64;
    constexpr int in_dim = 256;
    constexpr int seq = 3;
    const auto weight = instinct::test::q4_0_data(
        static_cast<std::size_t>(out_dim) * in_dim);
    const std::vector<float> x =
        instinct::test::pattern(static_cast<std::size_t>(seq) * in_dim);
    std::vector<float> expected(static_cast<std::size_t>(seq) * out_dim);
    CHECK(instinct::kernel::linear(weight.data(), instinct::test::kQ4_0, x.data(), seq,
                                   out_dim, in_dim, expected.data()));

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
        device_weight.data(), instinct::test::kQ4_0,
        static_cast<const float*>(device_x.data()), seq, out_dim, in_dim,
        static_cast<float*>(device_y.data())));

    std::vector<float> actual(expected.size());
    CHECK(device_y.download(actual.data(), y_bytes));
    instinct::test::expect_close(actual, expected, "cuda linear");

    auto call = [&](const void* w, int s, int columns) {
        return instinct::kernel::cuda::linear(
            w, instinct::test::kQ4_0, static_cast<const float*>(device_x.data()), s,
            out_dim, columns, static_cast<float*>(device_y.data()));
    };
    CHECK(!call(nullptr, seq, in_dim));
    CHECK(!call(device_weight.data(), 0, in_dim));
    CHECK(!call(device_weight.data(), seq, in_dim - 1));
    CHECK(!instinct::kernel::cuda::linear(
        device_weight.data(), 1, static_cast<const float*>(device_x.data()), seq, out_dim,
        in_dim, static_cast<float*>(device_y.data())));
    check_chunked_seq();
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA linear", check_linear); }
