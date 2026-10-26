#include "kernel/cuda/attention.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <vector>

namespace {
void check_case(int q_len, int kv_len, int heads, int kv_heads, int head_dim,
                const char* name, instinct::test::DeviceBuffer& device_q,
                instinct::test::DeviceBuffer& device_k,
                instinct::test::DeviceBuffer& device_v,
                instinct::test::DeviceBuffer& device_out) {
    const std::size_t q_values =
        static_cast<std::size_t>(q_len) * heads * head_dim;
    const std::size_t kv_values =
        static_cast<std::size_t>(kv_len) * kv_heads * head_dim;
    const std::vector<float> q = instinct::test::pattern(q_values, 5, 7, 13);
    const std::vector<float> k = instinct::test::pattern(kv_values, 3, 11, 17);
    const std::vector<float> v = instinct::test::pattern(kv_values, 7, 2, 19);
    std::vector<float> scratch(static_cast<std::size_t>(kv_len));
    std::vector<float> expected(q_values);
    instinct::kernel::attention(q.data(), k.data(), v.data(), q_len, kv_len, heads,
                                kv_heads, head_dim, scratch.data(), expected.data());

    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t kv_bytes = k.size() * sizeof(float);
    CHECK(device_q.upload(q.data(), q_bytes));
    CHECK(device_k.upload(k.data(), kv_bytes));
    CHECK(device_v.upload(v.data(), kv_bytes));
    CHECK(instinct::kernel::cuda::attention(
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()), q_len, kv_len, heads,
              kv_heads, head_dim, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    std::vector<float> actual(q_values);
    CHECK(device_out.download(actual.data(), q_bytes));
    instinct::test::expect_close(actual, expected, name);
}

void check_attention() {
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_out;
    constexpr std::size_t max_values = 1024;  // 2*2*256 for the largest case
    CHECK(device_q.allocate(max_values * sizeof(float)));
    CHECK(device_k.allocate(max_values * sizeof(float)));
    CHECK(device_v.allocate(max_values * sizeof(float)));
    CHECK(device_out.allocate(max_values * sizeof(float)));

    for (int values = 1; values <= 8; ++values) {
        check_case(1, 2, 1, 1, 32 * values, "cuda attention head_dim sweep",
                   device_q, device_k, device_v, device_out);
    }
    check_case(3, 5, 4, 2, 64, "cuda attention prefill+past", device_q, device_k,
               device_v, device_out);
    check_case(1, 4, 4, 1, 32, "cuda attention decode", device_q, device_k, device_v,
               device_out);
    check_case(2, 2, 2, 2, 256, "cuda attention full head_dim", device_q, device_k,
               device_v, device_out);

    const float* pointer = static_cast<const float*>(device_q.data());
    float* out = static_cast<float*>(device_out.data());
    using instinct::kernel::cuda::Status;
    auto expect_error = [&](const float* q, const float* k, const float* v, int q_len,
                            int kv_len, int heads, int kv_heads, int head_dim) {
        CHECK(instinct::kernel::cuda::attention(q, k, v, q_len, kv_len, heads,
                                                kv_heads, head_dim, out) ==
              Status::Error);
    };
    auto expect_unsupported = [&](int head_dim) {
        CHECK(instinct::kernel::cuda::attention(pointer, pointer, pointer, 1, 1, 1, 1,
                                                head_dim, out) == Status::Unsupported);
    };
    expect_error(nullptr, pointer, pointer, 1, 1, 1, 1, 32);
    expect_error(pointer, nullptr, pointer, 1, 1, 1, 1, 32);
    expect_error(pointer, pointer, nullptr, 1, 1, 1, 1, 32);
    expect_error(pointer, pointer, pointer, 0, 1, 1, 1, 32);
    expect_error(pointer, pointer, pointer, 2, 1, 1, 1, 32);
    expect_error(pointer, pointer, pointer, 1, 1, 0, 1, 32);
    expect_error(pointer, pointer, pointer, 1, 1, 1, 0, 32);
    expect_error(pointer, pointer, pointer, 1, 1, 3, 2, 32);
    expect_error(pointer, pointer, pointer, 1, 1, 1, 1, 0);
    expect_unsupported(33);
    expect_unsupported(288);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA attention", check_attention); }
