#include "kernel/cuda/attention.h"
#include "kernel/cuda/paged_attention.h"

#include "cuda_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
using instinct::kernel::cuda::Status;
using instinct::test::DeviceBuffer;

// Copies `slots` rows of logical tokens starting at `first_token` into one
// physical pool block. Slots past the logical source are left at the guard
// value so an out-of-range read in the kernel changes the result.
void place_block(std::vector<float>& pool, int physical, int block_tokens,
                 std::size_t row_width, const std::vector<float>& source,
                 int first_token, int slots) {
    for (int slot = 0; slot < slots; ++slot) {
        const std::size_t dst =
            (static_cast<std::size_t>(physical) * block_tokens + slot) * row_width;
        const std::size_t src =
            static_cast<std::size_t>(first_token + slot) * row_width;
        std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(src), row_width,
                    pool.begin() + static_cast<std::ptrdiff_t>(dst));
    }
}

// Lays the logical tokens of `table` into their physical blocks, leaving slots
// past `kv_len` at the caller's guard value.
void fill_pool(std::vector<float>& pool_k, std::vector<float>& pool_v,
               int block_tokens, std::size_t row_width,
               const std::vector<float>& k, const std::vector<float>& v,
               int kv_len, const std::vector<int>& table) {
    for (std::size_t logical = 0; logical < table.size(); ++logical) {
        const int first = static_cast<int>(logical) * block_tokens;
        const int valid = std::min(block_tokens, kv_len - first);
        place_block(pool_k, table[logical], block_tokens, row_width, k, first,
                    valid);
        place_block(pool_v, table[logical], block_tokens, row_width, v, first,
                    valid);
    }
}

std::vector<float> concat(const std::vector<float>& prefix,
                          const std::vector<float>& tail) {
    std::vector<float> joined = prefix;
    joined.insert(joined.end(), tail.begin(), tail.end());
    return joined;
}

void run_paged_case(const std::vector<float>& q, int q_len, int kv_len,
                    int heads, int kv_heads, int head_dim, int block_tokens,
                    const std::vector<int>& table,
                    const std::vector<float>& k_logical,
                    const std::vector<float>& v_logical,
                    const std::vector<float>& pool_k,
                    const std::vector<float>& pool_v, const char* name) {
    DeviceBuffer dq;
    DeviceBuffer dk;
    DeviceBuffer dv;
    DeviceBuffer dtable;
    DeviceBuffer dout;
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t kv_bytes = pool_k.size() * sizeof(float);
    const std::size_t table_bytes = table.size() * sizeof(int);
    CHECK(dq.allocate(q_bytes));
    CHECK(dk.allocate(kv_bytes));
    CHECK(dv.allocate(kv_bytes));
    CHECK(dtable.allocate(table_bytes));
    CHECK(dout.allocate(q_bytes));
    CHECK(dq.upload(q.data(), q_bytes));
    CHECK(dk.upload(pool_k.data(), kv_bytes));
    CHECK(dv.upload(pool_v.data(), kv_bytes));
    CHECK(dtable.upload(table.data(), table_bytes));
    CHECK(instinct::kernel::cuda::attention_paged(
              static_cast<const float*>(dq.data()),
              static_cast<const float*>(dk.data()),
              static_cast<const float*>(dv.data()),
              static_cast<const int*>(dtable.data()), block_tokens, q_len,
              kv_len, heads, kv_heads, head_dim,
              static_cast<float*>(dout.data())) == Status::Ok);
    std::vector<float> actual(q.size());
    CHECK(dout.download(actual.data(), q_bytes));

    // The contiguous backend is the parity target: the same logical K/V
    // through the regular attention kernel must produce the same row.
    const std::size_t k_bytes = k_logical.size() * sizeof(float);
    DeviceBuffer ck;
    DeviceBuffer cv;
    DeviceBuffer cout;
    CHECK(ck.allocate(k_bytes));
    CHECK(cv.allocate(k_bytes));
    CHECK(cout.allocate(q_bytes));
    CHECK(ck.upload(k_logical.data(), k_bytes));
    CHECK(cv.upload(v_logical.data(), k_bytes));
    CHECK(instinct::kernel::cuda::attention(
              static_cast<const float*>(dq.data()),
              static_cast<const float*>(ck.data()),
              static_cast<const float*>(cv.data()), q_len, kv_len, heads,
              kv_heads, head_dim, static_cast<float*>(cout.data())) == Status::Ok);
    std::vector<float> expected(q.size());
    CHECK(cout.download(expected.data(), q_bytes));
    instinct::test::expect_close(actual, expected, name, 1e-4, 1e-4);
}

void check_case(int q_len, int kv_len, int heads, int kv_heads, int head_dim,
                int block_tokens, const std::vector<int>& table, int seed,
                const char* name) {
    const std::size_t row = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::vector<float> q = instinct::test::pattern(
        static_cast<std::size_t>(q_len) * heads * head_dim, 5, seed, 13);
    const std::vector<float> k =
        instinct::test::pattern(static_cast<std::size_t>(kv_len) * row, 3,
                                seed + 1, 17);
    const std::vector<float> v =
        instinct::test::pattern(static_cast<std::size_t>(kv_len) * row, 7,
                                seed + 2, 19);
    const int num_blocks = *std::max_element(table.begin(), table.end()) + 2;
    const std::size_t pool_values =
        static_cast<std::size_t>(num_blocks) * block_tokens * row;
    std::vector<float> pool_k(pool_values, 50.0f);
    std::vector<float> pool_v(pool_values, -50.0f);
    fill_pool(pool_k, pool_v, block_tokens, row, k, v, kv_len, table);
    run_paged_case(q, q_len, kv_len, heads, kv_heads, head_dim, block_tokens,
                   table, k, v, pool_k, pool_v, name);
}

void check_decode_and_prefill() {
    check_case(1, 1, 8, 2, 64, 4, {3}, 1, "paged decode one key");
    check_case(1, 10, 8, 2, 64, 4, {5, 1, 7}, 2, "paged decode partial block");
    check_case(1, 10, 24, 4, 256, 4, {2, 6, 0}, 3,
               "paged decode 27B head shape");
    check_case(4, 10, 8, 2, 64, 4, {5, 1, 7}, 4, "paged prefill chunk");
    check_case(8, 16, 8, 2, 64, 4, {3, 1, 0, 2}, 5,
               "paged prefill aligned blocks");
    check_case(3, 12, 24, 4, 256, 4, {2, 0, 1}, 6,
               "paged prefill 27B head shape");
    check_case(16, 32, 4, 4, 32, 8, {4, 2, 0, 3}, 7,
               "paged prefill MHA");
    check_case(1, 5, 4, 1, 128, 2, {6, 1, 4}, 8, "paged decode block size two");
}

// Two sequences share one physical prefix block while their tails live in
// different physical blocks of the same pool; each sees only its own table.
void check_shared_prefix_pool() {
    constexpr int kBlockTokens = 4;
    constexpr int kHeads = 8;
    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 64;
    constexpr int kKvLen = 10;
    constexpr int kPrefix = kBlockTokens;
    const std::size_t row = static_cast<std::size_t>(kKvHeads) * kHeadDim;
    const int num_blocks = 8;
    const std::size_t pool_values =
        static_cast<std::size_t>(num_blocks) * kBlockTokens * row;
    std::vector<float> pool_k(pool_values, 50.0f);
    std::vector<float> pool_v(pool_values, -50.0f);

    const std::vector<float> prefix_k =
        instinct::test::pattern(static_cast<std::size_t>(kPrefix) * row, 3, 11,
                                17);
    const std::vector<float> prefix_v =
        instinct::test::pattern(static_cast<std::size_t>(kPrefix) * row, 7, 12,
                                19);
    const std::size_t suffix_values =
        static_cast<std::size_t>(kKvLen - kPrefix) * row;
    const std::vector<float> tail_a_k =
        instinct::test::pattern(suffix_values, 5, 21, 23);
    const std::vector<float> tail_a_v =
        instinct::test::pattern(suffix_values, 9, 22, 29);
    const std::vector<float> tail_b_k =
        instinct::test::pattern(suffix_values, 5, 31, 23);
    const std::vector<float> tail_b_v =
        instinct::test::pattern(suffix_values, 9, 32, 29);

    const std::vector<float> a_k = concat(prefix_k, tail_a_k);
    const std::vector<float> a_v = concat(prefix_v, tail_a_v);
    const std::vector<float> b_k = concat(prefix_k, tail_b_k);
    const std::vector<float> b_v = concat(prefix_v, tail_b_v);

    const std::vector<int> table_a{6, 2, 4};
    const std::vector<int> table_b{6, 1, 3};
    // Physical block 6 holds the shared prefix; blocks 2/4 and 1/3 hold the
    // two tails. The last block of each sequence has only two valid slots.
    fill_pool(pool_k, pool_v, kBlockTokens, row, a_k, a_v, kKvLen, table_a);
    fill_pool(pool_k, pool_v, kBlockTokens, row, b_k, b_v, kKvLen, table_b);

    const std::vector<float> q_a =
        instinct::test::pattern(static_cast<std::size_t>(kHeads) * kHeadDim, 5, 41,
                                13);
    const std::vector<float> q_b =
        instinct::test::pattern(static_cast<std::size_t>(kHeads) * kHeadDim, 5, 51,
                                13);
    run_paged_case(q_a, 1, kKvLen, kHeads, kKvHeads, kHeadDim, kBlockTokens,
                   table_a, a_k, a_v, pool_k, pool_v, "paged shared prefix A");
    run_paged_case(q_b, 1, kKvLen, kHeads, kKvHeads, kHeadDim, kBlockTokens,
                   table_b, b_k, b_v, pool_k, pool_v, "paged shared prefix B");
}

void check_argument_errors() {
    DeviceBuffer q;
    DeviceBuffer k;
    DeviceBuffer v;
    DeviceBuffer table;
    DeviceBuffer out;
    CHECK(q.allocate(64));
    CHECK(k.allocate(64));
    CHECK(v.allocate(64));
    CHECK(table.allocate(64));
    CHECK(out.allocate(64));
    const auto* qp = static_cast<const float*>(q.data());
    const auto* kp = static_cast<const float*>(k.data());
    const auto* vp = static_cast<const float*>(v.data());
    const auto* tp = static_cast<const int*>(table.data());
    auto* op = static_cast<float*>(out.data());
    auto call = [&](const float* q_, const float* k_, const float* v_,
                    const int* t_, int block_tokens, int q_len, int kv_len,
                    int heads, int kv_heads, int head_dim, float* o_) {
        return instinct::kernel::cuda::attention_paged(
            q_, k_, v_, t_, block_tokens, q_len, kv_len, heads, kv_heads,
            head_dim, o_);
    };
    CHECK(call(nullptr, kp, vp, tp, 4, 1, 1, 4, 2, 64, op) == Status::Error);
    CHECK(call(qp, nullptr, vp, tp, 4, 1, 1, 4, 2, 64, op) == Status::Error);
    CHECK(call(qp, kp, nullptr, tp, 4, 1, 1, 4, 2, 64, op) == Status::Error);
    CHECK(call(qp, kp, vp, nullptr, 4, 1, 1, 4, 2, 64, op) == Status::Error);
    CHECK(call(qp, kp, vp, tp, 4, 1, 1, 4, 2, 64, nullptr) == Status::Error);
    CHECK(call(qp, kp, vp, tp, 0, 1, 1, 4, 2, 64, op) == Status::Error);
    CHECK(call(qp, kp, vp, tp, 4, 0, 1, 4, 2, 64, op) == Status::Error);
    CHECK(call(qp, kp, vp, tp, 4, 3, 2, 4, 2, 64, op) == Status::Error);
    CHECK(call(qp, kp, vp, tp, 4, 1, 1, 4, 3, 64, op) == Status::Error);
    CHECK(call(qp, kp, vp, tp, 4, 1, 1, 4, 2, 0, op) == Status::Error);
    CHECK(call(qp, kp, vp, tp, 4, 1, 1, 4, 2, 48, op) == Status::Unsupported);
    CHECK(call(qp, kp, vp, tp, 4, 1, 1, 4, 2, 288, op) == Status::Unsupported);
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA paged attention", [] {
        check_decode_and_prefill();
        check_shared_prefix_pool();
        check_argument_errors();
    });
}
