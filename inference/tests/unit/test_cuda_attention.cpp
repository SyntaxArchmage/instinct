#include "kernel/cuda/attention.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <vector>

namespace {
struct Case {
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> expected;
};

Case make_case(int q_len, int kv_len, int heads, int kv_heads, int head_dim) {
    const std::size_t q_values =
        static_cast<std::size_t>(q_len) * heads * head_dim;
    const std::size_t kv_values =
        static_cast<std::size_t>(kv_len) * kv_heads * head_dim;
    Case result;
    result.q = instinct::test::pattern(q_values, 5, 7, 13);
    result.k = instinct::test::pattern(kv_values, 3, 11, 17);
    result.v = instinct::test::pattern(kv_values, 7, 2, 19);
    result.expected.resize(q_values);
    std::vector<float> scratch(static_cast<std::size_t>(kv_len));
    instinct::kernel::attention(result.q.data(), result.k.data(), result.v.data(),
                                q_len, kv_len, heads, kv_heads, head_dim,
                                scratch.data(), result.expected.data());
    return result;
}

void expect_out(instinct::test::DeviceBuffer& device_out,
                const std::vector<float>& expected, const char* name) {
    std::vector<float> actual(expected.size());
    const std::size_t bytes = expected.size() * sizeof(float);
    CHECK(device_out.download(actual.data(), bytes));
    instinct::test::expect_close(actual, expected, name);
}

void check_case(int q_len, int kv_len, int heads, int kv_heads, int head_dim,
                const char* name, instinct::test::DeviceBuffer& device_q,
                instinct::test::DeviceBuffer& device_k,
                instinct::test::DeviceBuffer& device_v,
                instinct::test::DeviceBuffer& device_out) {
    const Case c = make_case(q_len, kv_len, heads, kv_heads, head_dim);
    const std::size_t q_bytes = c.q.size() * sizeof(float);
    const std::size_t kv_bytes = c.k.size() * sizeof(float);
    CHECK(device_q.upload(c.q.data(), q_bytes));
    CHECK(device_k.upload(c.k.data(), kv_bytes));
    CHECK(device_v.upload(c.v.data(), kv_bytes));
    CHECK(instinct::kernel::cuda::attention(
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()), q_len, kv_len, heads,
              kv_heads, head_dim, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    expect_out(device_out, c.expected, name);
}

void check_split(int kv_len, int heads, int kv_heads, int head_dim, int splits,
                 const char* name) {
    const Case c = make_case(1, kv_len, heads, kv_heads, head_dim);
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_out;
    instinct::test::DeviceBuffer device_partials;
    const std::size_t q_bytes = c.q.size() * sizeof(float);
    const std::size_t kv_bytes = c.k.size() * sizeof(float);
    const std::size_t partial_bytes =
        instinct::kernel::cuda::attention_split_scratch(heads, splits, head_dim) *
        sizeof(float);
    CHECK(device_q.allocate(q_bytes));
    CHECK(device_k.allocate(kv_bytes));
    CHECK(device_v.allocate(kv_bytes));
    CHECK(device_out.allocate(q_bytes));
    CHECK(device_partials.allocate(partial_bytes));
    CHECK(device_q.upload(c.q.data(), q_bytes));
    CHECK(device_k.upload(c.k.data(), kv_bytes));
    CHECK(device_v.upload(c.v.data(), kv_bytes));
    CHECK(instinct::kernel::cuda::attention_split(
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()), kv_len, heads, kv_heads,
              head_dim, splits, static_cast<float*>(device_partials.data()),
              static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);
    expect_out(device_out, c.expected, name);
}

void check_batch(bool split) {
    constexpr int kBatch = 3;
    constexpr int kHeads = 4;
    constexpr int kKvHeads = 2;
    const int kv_lens[kBatch] = {2, 5, 9};
    const int splits[kBatch] = {4, 3, 2};
    using instinct::kernel::cuda::Status;
    for (int values = 1; values <= 8; ++values) {
        const int head_dim = 32 * values;
        instinct::test::DeviceBuffer device_q[kBatch];
        instinct::test::DeviceBuffer device_k[kBatch];
        instinct::test::DeviceBuffer device_v[kBatch];
        instinct::test::DeviceBuffer device_out[kBatch];
        instinct::test::DeviceBuffer device_partials[kBatch];
        const float* q_ptrs[kBatch];
        const float* k_ptrs[kBatch];
        const float* v_ptrs[kBatch];
        float* out_ptrs[kBatch];
        float* partial_ptrs[kBatch] = {};
        std::vector<float> expected[kBatch];
        for (int index = 0; index < kBatch; ++index) {
            const Case c = make_case(1, kv_lens[index], kHeads, kKvHeads, head_dim);
            const std::size_t q_bytes = c.q.size() * sizeof(float);
            const std::size_t kv_bytes = c.k.size() * sizeof(float);
            CHECK(device_q[index].allocate(q_bytes));
            CHECK(device_k[index].allocate(kv_bytes));
            CHECK(device_v[index].allocate(kv_bytes));
            CHECK(device_out[index].allocate(q_bytes));
            CHECK(device_q[index].upload(c.q.data(), q_bytes));
            CHECK(device_k[index].upload(c.k.data(), kv_bytes));
            CHECK(device_v[index].upload(c.v.data(), kv_bytes));
            if (split) {
                const std::size_t partial_bytes =
                    instinct::kernel::cuda::attention_split_scratch(
                        kHeads, splits[index], head_dim) *
                    sizeof(float);
                CHECK(device_partials[index].allocate(partial_bytes));
                partial_ptrs[index] =
                    static_cast<float*>(device_partials[index].data());
            }
            q_ptrs[index] = static_cast<const float*>(device_q[index].data());
            k_ptrs[index] = static_cast<const float*>(device_k[index].data());
            v_ptrs[index] = static_cast<const float*>(device_v[index].data());
            out_ptrs[index] = static_cast<float*>(device_out[index].data());
            expected[index] = c.expected;
        }
        const Status status =
            split ? instinct::kernel::cuda::attention_split_batch(
                        q_ptrs, k_ptrs, v_ptrs, kv_lens, splits, partial_ptrs,
                        out_ptrs, kBatch, kHeads, kKvHeads, head_dim)
                  : instinct::kernel::cuda::attention_batch(
                        q_ptrs, k_ptrs, v_ptrs, kv_lens, out_ptrs, kBatch, kHeads,
                        kKvHeads, head_dim);
        CHECK(status == Status::Ok);
        for (int index = 0; index < kBatch; ++index) {
            expect_out(device_out[index], expected[index],
                       split ? "cuda attention split batch"
                             : "cuda attention batch head_dim sweep");
        }
    }

    instinct::test::DeviceBuffer device_q_once;
    instinct::test::DeviceBuffer device_out_once;
    CHECK(device_q_once.allocate(4 * sizeof(float)));
    CHECK(device_out_once.allocate(4 * sizeof(float)));
    const float* pointer = static_cast<const float*>(device_q_once.data());
    float* out = static_cast<float*>(device_out_once.data());
    const float* q_one[1] = {pointer};
    const float* k_one[1] = {pointer};
    const float* v_one[1] = {pointer};
    const float* null_one[1] = {nullptr};
    float* out_one[1] = {out};
    const int len_one[1] = {4};
    const int len_zero[1] = {0};
    const int splits_one[1] = {2};
    const int splits_zero[1] = {0};
    if (split) {
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  nullptr, k_one, v_one, len_one, splits_one, out_one, out_one, 1,
                  1, 1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, nullptr, out_one, out_one, 1, 1, 1,
                  32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, nullptr, out_one, 1, 1,
                  1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, out_one, out_one, 0, 1,
                  1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, out_one, out_one, 17,
                  1, 1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_zero, splits_one, out_one, out_one, 1,
                  1, 1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_zero, out_one, out_one, 1,
                  1, 1, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, out_one, out_one, 1,
                  3, 2, 32) == Status::Error);
        CHECK(instinct::kernel::cuda::attention_split_batch(
                  q_one, k_one, v_one, len_one, splits_one, out_one, out_one, 1,
                  1, 1, 33) == Status::Unsupported);
    } else {
        CHECK(instinct::kernel::cuda::attention_batch(
                  nullptr, k_one, v_one, len_one, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, nullptr, v_one, len_one, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, nullptr, len_one, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, nullptr, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, nullptr, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, out_one, 0, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, out_one, 17, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_zero, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  null_one, k_one, v_one, len_one, out_one, 1, 1, 1, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, out_one, 1, 3, 2, 32) ==
              Status::Error);
        CHECK(instinct::kernel::cuda::attention_batch(
                  q_one, k_one, v_one, len_one, out_one, 1, 1, 1, 33) ==
              Status::Unsupported);
    }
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
    check_split(67, 4, 2, 64, 4, "cuda attention split 4");
    check_split(130, 2, 2, 256, 3, "cuda attention split 3 wide");
    check_split(5, 2, 1, 32, 4, "cuda attention split short");
    for (int values = 1; values <= 8; ++values) {
        check_split(9, 1, 1, 32 * values, 2, "cuda attention split head_dim sweep");
    }
    check_batch(false);
    check_batch(true);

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
    CHECK(instinct::kernel::cuda::attention_split(pointer, pointer, pointer, 4, 1, 1,
                                                  32, 0, out, out) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_split(pointer, pointer, pointer, 4, 1, 1,
                                                  32, 2, nullptr, out) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_split(pointer, pointer, pointer, 4, 1, 1,
                                                  33, 2, out, out) ==
          Status::Unsupported);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA attention", check_attention); }
