// attention_paged_fa3 against attention_paged on the same pool: shuffled
// physical blocks, prefill from empty and on a cached prefix, and single-row
// decode. Both sides read an f16 pool; FA3 also rounds q and its output to
// f16, so the comparison is within a tolerance, not bitwise.
#include "kernel/cuda/fa3_attention.h"
#include "kernel/cuda/paged_attention.h"

#include "cuda_fixture.h"

#include <cstddef>
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using instinct::kernel::cuda::PagedKv;
using instinct::kernel::cuda::Status;
using instinct::test::DeviceBuffer;

constexpr int kHeads = 24, kKvHeads = 4, kHeadDim = 256, kBlock = 128;

std::vector<float> random_values(std::size_t size, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> values(size);
    for (float& value : values) value = static_cast<float>(static_cast<PagedKv>(normal(rng)));
    return values;
}

void check_case(int q_len, int kv_len) {
    const int pages = (kv_len + kBlock - 1) / kBlock;
    std::vector<int> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = i;
    std::shuffle(table.begin(), table.end(), std::mt19937(static_cast<unsigned>(kv_len)));
    const std::size_t row = static_cast<std::size_t>(kKvHeads) * kHeadDim;
    const std::size_t slots = static_cast<std::size_t>(pages) * kBlock;
    // Slots past kv_len keep large values, so that reading one shows.
    std::vector<PagedKv> k(slots * row, static_cast<PagedKv>(40.0f));
    std::vector<PagedKv> v(slots * row, static_cast<PagedKv>(40.0f));
    const std::vector<float> keys = random_values(static_cast<std::size_t>(kv_len) * row, 1);
    const std::vector<float> values = random_values(static_cast<std::size_t>(kv_len) * row, 2);
    for (int t = 0; t < kv_len; ++t) {
        const std::size_t to = (static_cast<std::size_t>(table[t / kBlock]) * kBlock + t % kBlock) * row;
        for (std::size_t d = 0; d < row; ++d) {
            k[to + d] = static_cast<PagedKv>(keys[static_cast<std::size_t>(t) * row + d]);
            v[to + d] = static_cast<PagedKv>(values[static_cast<std::size_t>(t) * row + d]);
        }
    }
    const std::size_t outputs = static_cast<std::size_t>(q_len) * kHeads * kHeadDim;
    const std::vector<float> q = random_values(outputs, 3);
    DeviceBuffer dq, dk, dv, dt, expected, actual;
    CHECK(dq.allocate(outputs * sizeof(float)) && dk.allocate(k.size() * sizeof(PagedKv)) &&
          dv.allocate(v.size() * sizeof(PagedKv)) && dt.allocate(table.size() * sizeof(int)) &&
          expected.allocate(outputs * sizeof(float)) && actual.allocate(outputs * sizeof(float)));
    CHECK(dq.upload(q.data(), outputs * sizeof(float)) && dk.upload(k.data(), k.size() * sizeof(PagedKv)) &&
          dv.upload(v.data(), v.size() * sizeof(PagedKv)) && dt.upload(table.data(), table.size() * sizeof(int)));
    const auto* q_device = static_cast<const float*>(dq.data());
    const auto* k_device = static_cast<const PagedKv*>(dk.data());
    const auto* v_device = static_cast<const PagedKv*>(dv.data());
    const auto* t_device = static_cast<const int*>(dt.data());
    CHECK(instinct::kernel::cuda::attention_paged(
              q_device, k_device, v_device, t_device, kBlock, q_len, kv_len, kHeads, kKvHeads,
              kHeadDim, static_cast<float*>(expected.data())) == Status::Ok);
    CHECK(instinct::kernel::cuda::attention_paged_fa3(
              q_device, k_device, v_device, t_device, kBlock, q_len, kv_len, kHeads, kKvHeads,
              kHeadDim, static_cast<float*>(actual.data())) == Status::Ok);
    std::vector<float> want(outputs), got(outputs);
    CHECK(expected.download(want.data(), outputs * sizeof(float)));
    CHECK(actual.download(got.data(), outputs * sizeof(float)));
    std::printf("q_len %5d kv_len %6d max_abs_diff %.2e\n", q_len, kv_len,
                instinct::test::max_abs_diff(got, want));
    std::fflush(stdout);
    instinct::test::expect_close(got, want, "fa3", 4e-3, 4e-3);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA FA3 paged attention", [] {
        if (!instinct::kernel::cuda::attention_paged_fa3_supported(kHeads, kKvHeads, kHeadDim)) {
            std::printf("FA3 not built or not supported here\n");
            return;
        }
        // Decode: one row over short, page-aligned and long caches.
        for (int kv_len : {1, 63, 128, 129, 4096, 17001, 32000}) check_case(1, kv_len);
        // Prefill from empty, then chunks on a cached prefix.
        check_case(5, 5);
        check_case(33, 8000);
        check_case(512, 512);
        check_case(1000, 17000);
        check_case(2048, 2048);
        check_case(2048, 6144);
        check_case(2048, 30720);
    });
}
