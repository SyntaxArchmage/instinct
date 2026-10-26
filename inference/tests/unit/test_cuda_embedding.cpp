#include "kernel/cuda/embedding.h"

#include "cuda_fixture.h"
#include "gguf_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
void check_type(std::int32_t type, const instinct::test::Bytes& table, int hidden,
                const char* name) {
    const std::int32_t tokens[] = {2, 0, 1, 2};
    constexpr int count = sizeof(tokens) / sizeof(tokens[0]);
    std::vector<float> expected(static_cast<std::size_t>(count) * hidden);
    for (int row = 0; row < count; ++row) {
        CHECK(instinct::kernel::embedding_lookup(
            table.data(), type, tokens[row], hidden,
            expected.data() + static_cast<std::size_t>(row) * hidden));
    }

    instinct::test::DeviceBuffer device_table;
    instinct::test::DeviceBuffer device_tokens;
    instinct::test::DeviceBuffer device_out;
    const std::size_t table_bytes = table.size();
    const std::size_t token_bytes = sizeof(tokens);
    const std::size_t out_bytes = expected.size() * sizeof(float);
    CHECK(device_table.allocate(table_bytes));
    CHECK(device_tokens.allocate(token_bytes));
    CHECK(device_out.allocate(out_bytes));
    CHECK(device_table.upload(table.data(), table_bytes));
    CHECK(device_tokens.upload(tokens, token_bytes));
    CHECK(instinct::kernel::cuda::embedding_lookup(
              device_table.data(), type,
              static_cast<const std::int32_t*>(device_tokens.data()), count, hidden,
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(expected.size());
    CHECK(device_out.download(actual.data(), out_bytes));
    instinct::test::expect_close(actual, expected, name, 1e-6, 1e-6);
}

void check_embedding() {
    using instinct::kernel::kTypeF32;
    using instinct::kernel::kTypeQ4_0;
    using instinct::kernel::kTypeQ4_1;
    using instinct::kernel::kTypeQ5_K;
    using instinct::kernel::kTypeQ6_K;
    using instinct::kernel::kTypeQ8_0;
    constexpr int vocab = 3;
    constexpr int hidden = 256;
    const std::size_t values = static_cast<std::size_t>(vocab) * hidden;

    check_type(kTypeF32, instinct::test::f32_data(values, 7, 3), hidden,
               "cuda embedding f32");
    check_type(kTypeF32, instinct::test::f32_data(3 * 250, 7, 3), 250,
               "cuda embedding f32 odd hidden");
    check_type(kTypeQ4_0, instinct::test::q4_0_data(values), hidden,
               "cuda embedding q4_0");
    check_type(kTypeQ4_1, instinct::test::q4_1_data(values), hidden,
               "cuda embedding q4_1");
    check_type(kTypeQ8_0, instinct::test::q8_0_data(values), hidden,
               "cuda embedding q8_0");
    check_type(kTypeQ5_K, instinct::test::q5_k_data(values), hidden,
               "cuda embedding q5_k");
    check_type(kTypeQ6_K, instinct::test::q6_k_data(values), hidden,
               "cuda embedding q6_k");

    instinct::test::DeviceBuffer device;
    CHECK(device.allocate(64 * sizeof(float)));
    const void* table = device.data();
    const std::int32_t* tokens = static_cast<const std::int32_t*>(device.data());
    float* out = static_cast<float*>(device.data());
    using instinct::kernel::cuda::Status;
    CHECK(instinct::kernel::cuda::embedding_lookup(nullptr, kTypeQ4_0, tokens, 1, 32,
                                                   out) == Status::Error);
    CHECK(instinct::kernel::cuda::embedding_lookup(table, kTypeQ4_0, nullptr, 1, 32,
                                                   out) == Status::Error);
    CHECK(instinct::kernel::cuda::embedding_lookup(table, kTypeQ4_0, tokens, 1, 32,
                                                   nullptr) == Status::Error);
    CHECK(instinct::kernel::cuda::embedding_lookup(table, kTypeQ4_0, tokens, 0, 32,
                                                   out) == Status::Error);
    CHECK(instinct::kernel::cuda::embedding_lookup(table, kTypeQ4_0, tokens, 1, 0,
                                                   out) == Status::Error);
    CHECK(instinct::kernel::cuda::embedding_lookup(table, 1, tokens, 1, 32, out) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::embedding_lookup(table, kTypeQ4_0, tokens, 1, 250,
                                                   out) == Status::Error);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA embedding", check_embedding); }
