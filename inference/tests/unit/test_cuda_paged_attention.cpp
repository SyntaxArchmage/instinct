#include "kernel/cuda/attention.h"
#include "kernel/cuda/batch_limits.h"
#include "kernel/cuda/elementwise.h"
#include "kernel/cuda/paged_attention.h"
#include "kernel/cuda/q8_workspace.cuh"

#include "cuda_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {
using instinct::kernel::cuda::Status;
using instinct::test::DeviceBuffer;
using instinct::kernel::cuda::PagedKv;

// Rounded to what a pool element holds, so that the f32 reference reads the
// same keys and values as the paged kernels.
std::vector<float> kv_pattern(std::size_t size, int a, int b, int c) {
    std::vector<float> values = instinct::test::pattern(size, a, b, c);
    for (float& value : values) value = static_cast<float>(static_cast<PagedKv>(value));
    return values;
}

bool upload_pool(DeviceBuffer& device, const std::vector<float>& values) {
    const std::vector<PagedKv> packed(values.begin(), values.end());
    return device.upload(packed.data(), packed.size() * sizeof(PagedKv));
}

void place_token(std::vector<float>& pool, int physical, int slot,
                 int block_tokens, std::size_t row_width,
                 const std::vector<float>& source, int source_row) {
    const std::size_t dst =
        (static_cast<std::size_t>(physical) * block_tokens + slot) * row_width;
    const std::size_t src = static_cast<std::size_t>(source_row) * row_width;
    std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(src), row_width,
                pool.begin() + static_cast<std::ptrdiff_t>(dst));
}

// Copies `slots` rows of logical tokens starting at `first_token` into one
// physical pool block. Slots past the logical source are left at the guard
// value so an out-of-range read in the kernel changes the result.
void place_block(std::vector<float>& pool, int physical, int block_tokens,
                 std::size_t row_width, const std::vector<float>& source,
                 int first_token, int slots) {
    for (int slot = 0; slot < slots; ++slot) {
        place_token(pool, physical, slot, block_tokens, row_width, source,
                    first_token + slot);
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

void expect_contiguous_parity(const float* q_device,
                              const std::vector<float>& q,
                              const std::vector<float>& k_logical,
                              const std::vector<float>& v_logical, int q_len,
                              int kv_len, int heads, int kv_heads, int head_dim,
                              const std::vector<float>& actual,
                              const char* name, bool exact = false) {
    const std::size_t q_bytes = q.size() * sizeof(float);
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
              q_device, static_cast<const float*>(ck.data()),
              static_cast<const float*>(cv.data()), q_len, kv_len, heads,
              kv_heads, head_dim, static_cast<float*>(cout.data())) == Status::Ok);
    std::vector<float> expected(q.size());
    CHECK(cout.download(expected.data(), q_bytes));
    if (exact) {
        instinct::test::expect_close(actual, expected, name, 0.0f, 0.0f);
    } else {
        instinct::test::expect_close(actual, expected, name, 1e-4, 1e-4);
    }
}

// attention_paged must match the contiguous kernel bitwise for every shape.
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
    CHECK(upload_pool(dk, pool_k));
    CHECK(upload_pool(dv, pool_v));
    CHECK(dtable.upload(table.data(), table_bytes));
    CHECK(instinct::kernel::cuda::attention_paged(
              static_cast<const float*>(dq.data()),
              static_cast<const PagedKv*>(dk.data()),
              static_cast<const PagedKv*>(dv.data()),
              static_cast<const int*>(dtable.data()), block_tokens, q_len,
              kv_len, heads, kv_heads, head_dim,
              static_cast<float*>(dout.data())) == Status::Ok);
    std::vector<float> actual(q.size());
    CHECK(dout.download(actual.data(), q_bytes));

    // The contiguous backend is the parity target: the same logical K/V
    // through the regular attention kernel must produce the same row.
    expect_contiguous_parity(static_cast<const float*>(dq.data()), q,
                             k_logical, v_logical, q_len, kv_len, heads,
                             kv_heads, head_dim, actual, name, true);
}

void run_grouped_paged_case(const std::vector<std::vector<float>>& qs,
                            const std::vector<int>& kv_lens,
                            const std::vector<std::vector<int>>& tables,
                            const std::vector<std::vector<float>>& k_logicals,
                            const std::vector<std::vector<float>>& v_logicals,
                            int heads, int kv_heads, int head_dim,
                            int block_tokens, const std::vector<float>& pool_k,
                            const std::vector<float>& pool_v, const char* name) {
    const int batch = static_cast<int>(qs.size());
    CHECK(batch >= 1 &&
          batch <= instinct::kernel::cuda::kBatchKernelMax);
    const std::size_t pool_bytes = pool_k.size() * sizeof(float);
    DeviceBuffer dk;
    DeviceBuffer dv;
    CHECK(dk.allocate(pool_bytes));
    CHECK(dv.allocate(pool_bytes));
    CHECK(upload_pool(dk, pool_k));
    CHECK(upload_pool(dv, pool_v));
    std::vector<DeviceBuffer> dq(static_cast<std::size_t>(batch));
    std::vector<DeviceBuffer> dtables(static_cast<std::size_t>(batch));
    std::vector<DeviceBuffer> dout(static_cast<std::size_t>(batch));
    std::vector<const float*> q_ptrs(static_cast<std::size_t>(batch));
    std::vector<const int*> table_ptrs(static_cast<std::size_t>(batch));
    std::vector<float*> out_ptrs(static_cast<std::size_t>(batch));
    for (int i = 0; i < batch; ++i) {
        const std::size_t slot = static_cast<std::size_t>(i);
        const std::size_t q_bytes = qs[slot].size() * sizeof(float);
        const std::size_t table_bytes = tables[slot].size() * sizeof(int);
        CHECK(dq[slot].allocate(q_bytes));
        CHECK(dout[slot].allocate(q_bytes));
        CHECK(dtables[slot].allocate(table_bytes));
        CHECK(dq[slot].upload(qs[slot].data(), q_bytes));
        CHECK(dtables[slot].upload(tables[slot].data(), table_bytes));
        q_ptrs[slot] = static_cast<const float*>(dq[slot].data());
        table_ptrs[slot] = static_cast<const int*>(dtables[slot].data());
        out_ptrs[slot] = static_cast<float*>(dout[slot].data());
    }
    CHECK(instinct::kernel::cuda::attention_paged_batch(
              q_ptrs.data(), static_cast<const PagedKv*>(dk.data()),
              static_cast<const PagedKv*>(dv.data()), table_ptrs.data(),
              kv_lens.data(), block_tokens, batch, heads, kv_heads, head_dim,
              out_ptrs.data()) == Status::Ok);
    for (int i = 0; i < batch; ++i) {
        const std::size_t slot = static_cast<std::size_t>(i);
        const std::size_t q_bytes = qs[slot].size() * sizeof(float);
        std::vector<float> actual(qs[slot].size());
        CHECK(dout[slot].download(actual.data(), q_bytes));
        expect_contiguous_parity(q_ptrs[slot], qs[slot], k_logicals[slot],
                                 v_logicals[slot], 1, kv_lens[slot], heads,
                                 kv_heads, head_dim, actual, name, true);
    }
}

void check_case(int q_len, int kv_len, int heads, int kv_heads, int head_dim,
                int block_tokens, const std::vector<int>& table, int seed,
                const char* name) {
    const std::size_t row = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::vector<float> q = instinct::test::pattern(
        static_cast<std::size_t>(q_len) * heads * head_dim, 5, seed, 13);
    const std::vector<float> k =
        kv_pattern(static_cast<std::size_t>(kv_len) * row, 3,
                                seed + 1, 17);
    const std::vector<float> v =
        kv_pattern(static_cast<std::size_t>(kv_len) * row, 7,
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
    // A short suffix at depth takes the row-at-a-time staged walk over many
    // scattered blocks.
    std::vector<int> deep_row_table;
    for (int block = 0; block < 75; ++block) {
        deep_row_table.push_back((block * 11 + 4) % 79);
    }
    check_case(30, 300, 24, 4, 256, 4, deep_row_table, 12,
               "paged short suffix at depth 27B shape");
    std::vector<int> paired_table;
    for (int block = 0; block < 30; ++block) {
        paired_table.push_back((block * 7 + 5) % 31);
    }
    check_case(96, 96, 24, 4, 256, 4, paired_table, 9,
               "paged paired prefill 27B shape");
    std::vector<int> odd_table;
    for (int block = 0; block < 31; ++block) {
        odd_table.push_back((block * 5 + 2) % 32);
    }
    check_case(97, 120, 24, 4, 64, 4, odd_table, 11,
               "paged paired prefill odd partial tile");
}

// The writer, gather and copy cases compare f32 pool bytes; an f16 pool is
// covered for those by the real-model test.
#if !INSTINCT_KV_F16
void expect_written_rows(const std::vector<float>& k,
                         const std::vector<float>& v, int block_tokens,
                         int kv_dim, int num_blocks,
                         const std::vector<int>& table, int start_position) {
    const int rows = static_cast<int>(k.size() / static_cast<std::size_t>(kv_dim));
    const std::size_t pool_values =
        static_cast<std::size_t>(num_blocks) * block_tokens * kv_dim;
    std::vector<float> expected_k(pool_values, 50.0f);
    std::vector<float> expected_v(pool_values, -50.0f);
    for (int row = 0; row < rows; ++row) {
        const int position = start_position + row;
        const int logical = position / block_tokens;
        const int slot = position - logical * block_tokens;
        place_token(expected_k, table[logical], slot, block_tokens, kv_dim, k,
                    row);
        place_token(expected_v, table[logical], slot, block_tokens, kv_dim, v,
                    row);
    }
    std::vector<float> guard_k(pool_values, 50.0f);
    std::vector<float> guard_v(pool_values, -50.0f);
    DeviceBuffer dk;
    DeviceBuffer dv;
    DeviceBuffer dtable;
    DeviceBuffer dnew_k;
    DeviceBuffer dnew_v;
    const std::size_t pool_bytes = pool_values * sizeof(float);
    const std::size_t row_bytes = k.size() * sizeof(float);
    const std::size_t table_bytes = table.size() * sizeof(int);
    CHECK(dk.allocate(pool_bytes));
    CHECK(dv.allocate(pool_bytes));
    CHECK(dtable.allocate(table_bytes));
    CHECK(dnew_k.allocate(row_bytes));
    CHECK(dnew_v.allocate(row_bytes));
    CHECK(dk.upload(guard_k.data(), pool_bytes));
    CHECK(dv.upload(guard_v.data(), pool_bytes));
    CHECK(dtable.upload(table.data(), table_bytes));
    CHECK(dnew_k.upload(k.data(), row_bytes));
    CHECK(dnew_v.upload(v.data(), row_bytes));
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              static_cast<const float*>(dnew_k.data()),
              static_cast<const float*>(dnew_v.data()),
              static_cast<float*>(dk.data()), static_cast<float*>(dv.data()),
              static_cast<const int*>(dtable.data()), block_tokens,
              start_position, rows, kv_dim) == Status::Ok);
    std::vector<float> actual_k(pool_values);
    std::vector<float> actual_v(pool_values);
    CHECK(dk.download(actual_k.data(), pool_bytes));
    CHECK(dv.download(actual_v.data(), pool_bytes));
    CHECK(actual_k == expected_k);
    CHECK(actual_v == expected_v);
}

void check_paged_writer() {
    constexpr int kBlockTokens = 4;
    constexpr int kKvDim = 128;
    constexpr int kNumBlocks = 9;
    const std::vector<int> table{5, 1, 7};
    const std::vector<float> chunk_k =
        instinct::test::pattern(10 * kKvDim, 3, 71, 17);
    const std::vector<float> chunk_v =
        instinct::test::pattern(10 * kKvDim, 7, 72, 19);
    expect_written_rows(chunk_k, chunk_v, kBlockTokens, kKvDim, kNumBlocks,
                        table, 0);
    // A chunk starting inside the first block crosses two block boundaries.
    const std::vector<float> offset_k =
        instinct::test::pattern(6 * kKvDim, 5, 73, 23);
    const std::vector<float> offset_v =
        instinct::test::pattern(6 * kKvDim, 9, 74, 29);
    expect_written_rows(offset_k, offset_v, kBlockTokens, kKvDim, kNumBlocks,
                        table, 4);
    // A width that is not a multiple of four takes the scalar copy path.
    const std::vector<float> scalar_k =
        instinct::test::pattern(5 * 6, 3, 75, 17);
    const std::vector<float> scalar_v =
        instinct::test::pattern(5 * 6, 7, 76, 19);
    const std::vector<int> scalar_table{2, 0};
    expect_written_rows(scalar_k, scalar_v, 3, 6, 4, scalar_table, 1);
}

// The grouped writer puts each sequence's decode row at its own position in
// its own physical block of the shared pool.
void check_paged_writer_batch() {
    constexpr int kBlockTokens = 4;
    constexpr int kKvDim = 128;
    constexpr int kNumBlocks = 9;
    const std::vector<int> table_a{5, 1, 7};
    const std::vector<int> table_b{2, 6, 0};
    const std::vector<float> k =
        kv_pattern(2 * kKvDim, 3, 81, 17);
    const std::vector<float> v =
        kv_pattern(2 * kKvDim, 7, 82, 19);
    const int positions[2] = {10, 5};
    const std::size_t pool_values =
        static_cast<std::size_t>(kNumBlocks) * kBlockTokens * kKvDim;
    std::vector<float> expected_k(pool_values, 50.0f);
    std::vector<float> expected_v(pool_values, -50.0f);
    place_token(expected_k, 7, 2, kBlockTokens, kKvDim, k, 0);
    place_token(expected_v, 7, 2, kBlockTokens, kKvDim, v, 0);
    place_token(expected_k, 6, 1, kBlockTokens, kKvDim, k, 1);
    place_token(expected_v, 6, 1, kBlockTokens, kKvDim, v, 1);

    DeviceBuffer dk;
    DeviceBuffer dv;
    DeviceBuffer dtable_a;
    DeviceBuffer dtable_b;
    DeviceBuffer dnew_k;
    DeviceBuffer dnew_v;
    const std::size_t pool_bytes = pool_values * sizeof(float);
    const std::size_t row_bytes = k.size() * sizeof(float);
    CHECK(dk.allocate(pool_bytes));
    CHECK(dv.allocate(pool_bytes));
    CHECK(dtable_a.allocate(table_a.size() * sizeof(int)));
    CHECK(dtable_b.allocate(table_b.size() * sizeof(int)));
    CHECK(dnew_k.allocate(row_bytes));
    CHECK(dnew_v.allocate(row_bytes));
    const std::vector<float> guard_k(pool_values, 50.0f);
    const std::vector<float> guard_v(pool_values, -50.0f);
    CHECK(dk.upload(guard_k.data(), pool_bytes));
    CHECK(dv.upload(guard_v.data(), pool_bytes));
    CHECK(dtable_a.upload(table_a.data(), table_a.size() * sizeof(int)));
    CHECK(dtable_b.upload(table_b.data(), table_b.size() * sizeof(int)));
    CHECK(dnew_k.upload(k.data(), row_bytes));
    CHECK(dnew_v.upload(v.data(), row_bytes));
    const int* tables[2] = {static_cast<const int*>(dtable_a.data()),
                            static_cast<const int*>(dtable_b.data())};
    CHECK(instinct::kernel::cuda::attention_kv_append_paged_batch(
              static_cast<const float*>(dnew_k.data()),
              static_cast<const float*>(dnew_v.data()),
              static_cast<float*>(dk.data()), static_cast<float*>(dv.data()),
              tables, kBlockTokens, positions, 2, kKvDim) == Status::Ok);
    std::vector<float> actual_k(pool_values);
    std::vector<float> actual_v(pool_values);
    CHECK(dk.download(actual_k.data(), pool_bytes));
    CHECK(dv.download(actual_v.data(), pool_bytes));
    CHECK(actual_k == expected_k);
    CHECK(actual_v == expected_v);
}

void check_paged_gather() {
    constexpr int kBlockTokens = 4;
    constexpr int kKvDim = 128;
    constexpr int kNumBlocks = 9;
    const std::vector<int> table{5, 1, 7};
    const std::vector<float> k =
        kv_pattern(10 * kKvDim, 3, 91, 17);
    const std::vector<float> v =
        kv_pattern(10 * kKvDim, 7, 92, 19);
    const std::size_t pool_values =
        static_cast<std::size_t>(kNumBlocks) * kBlockTokens * kKvDim;
    const std::size_t pool_bytes = pool_values * sizeof(float);
    const std::size_t kv_bytes = k.size() * sizeof(float);
    const std::size_t table_bytes = table.size() * sizeof(int);
    DeviceBuffer dk;
    DeviceBuffer dv;
    DeviceBuffer dtable;
    DeviceBuffer dnew_k;
    DeviceBuffer dnew_v;
    DeviceBuffer dout_k;
    DeviceBuffer dout_v;
    CHECK(dk.allocate(pool_bytes));
    CHECK(dv.allocate(pool_bytes));
    CHECK(dtable.allocate(table_bytes));
    CHECK(dnew_k.allocate(kv_bytes));
    CHECK(dnew_v.allocate(kv_bytes));
    CHECK(dout_k.allocate(kv_bytes));
    CHECK(dout_v.allocate(kv_bytes));
    const std::vector<float> guard_k(pool_values, 50.0f);
    const std::vector<float> guard_v(pool_values, -50.0f);
    CHECK(dk.upload(guard_k.data(), pool_bytes));
    CHECK(dv.upload(guard_v.data(), pool_bytes));
    CHECK(dtable.upload(table.data(), table_bytes));
    CHECK(dnew_k.upload(k.data(), kv_bytes));
    CHECK(dnew_v.upload(v.data(), kv_bytes));
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              static_cast<const float*>(dnew_k.data()),
              static_cast<const float*>(dnew_v.data()),
              static_cast<float*>(dk.data()), static_cast<float*>(dv.data()),
              static_cast<const int*>(dtable.data()), kBlockTokens, 0, 10,
              kKvDim) == Status::Ok);
    CHECK(instinct::kernel::cuda::attention_kv_gather_paged(
              static_cast<const PagedKv*>(dk.data()),
              static_cast<const PagedKv*>(dv.data()),
              static_cast<const int*>(dtable.data()), kBlockTokens, 0, 10,
              kKvDim, static_cast<float*>(dout_k.data()),
              static_cast<float*>(dout_v.data())) == Status::Ok);
    std::vector<float> out_k(k.size());
    std::vector<float> out_v(v.size());
    CHECK(dout_k.download(out_k.data(), kv_bytes));
    CHECK(dout_v.download(out_v.data(), kv_bytes));
    CHECK(out_k == k);
    CHECK(out_v == v);
    // A gather starting mid-block crosses two block boundaries.
    const int rows = 6;
    const std::size_t partial_bytes = static_cast<std::size_t>(rows) * kKvDim *
                                      sizeof(float);
    CHECK(instinct::kernel::cuda::attention_kv_gather_paged(
              static_cast<const PagedKv*>(dk.data()),
              static_cast<const PagedKv*>(dv.data()),
              static_cast<const int*>(dtable.data()), kBlockTokens, 4, rows,
              kKvDim, static_cast<float*>(dout_k.data()),
              static_cast<float*>(dout_v.data())) == Status::Ok);
    std::vector<float> mid_k(static_cast<std::size_t>(rows) * kKvDim);
    std::vector<float> mid_v(static_cast<std::size_t>(rows) * kKvDim);
    CHECK(dout_k.download(mid_k.data(), partial_bytes));
    CHECK(dout_v.download(mid_v.data(), partial_bytes));
    const std::vector<float> expected_k(
        k.begin() + 4 * kKvDim, k.begin() + (4 + rows) * kKvDim);
    const std::vector<float> expected_v(
        v.begin() + 4 * kKvDim, v.begin() + (4 + rows) * kKvDim);
    CHECK(mid_k == expected_k);
    CHECK(mid_v == expected_v);
    CHECK(instinct::kernel::cuda::attention_kv_gather_paged(
              nullptr, static_cast<const PagedKv*>(dv.data()),
              static_cast<const int*>(dtable.data()), kBlockTokens, 0, 1,
              kKvDim, static_cast<float*>(dout_k.data()),
              static_cast<float*>(dout_v.data())) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_kv_gather_paged(
              static_cast<const PagedKv*>(dk.data()),
              static_cast<const PagedKv*>(dv.data()),
              static_cast<const int*>(dtable.data()), 0, 0, 1, kKvDim,
              static_cast<float*>(dout_k.data()),
              static_cast<float*>(dout_v.data())) == Status::Error);
}

void check_paged_copy() {
    constexpr int kSrcBlock = 4;
    constexpr int kDstBlock = 2;
    constexpr int kKvDim = 128;
    constexpr int kRows = 10;
    const std::vector<int> src_table{5, 1, 7};
    const std::vector<int> dst_table{9, 0, 7, 2, 11};
    const std::vector<float> k =
        kv_pattern(kRows * kKvDim, 3, 93, 17);
    const std::vector<float> v =
        kv_pattern(kRows * kKvDim, 7, 94, 19);
    const int src_blocks = 9;
    const int dst_blocks = 12;
    const std::size_t src_values =
        static_cast<std::size_t>(src_blocks) * kSrcBlock * kKvDim;
    const std::size_t dst_values =
        static_cast<std::size_t>(dst_blocks) * kDstBlock * kKvDim;
    const std::size_t src_bytes = src_values * sizeof(float);
    const std::size_t dst_bytes = dst_values * sizeof(float);
    const std::size_t kv_bytes = k.size() * sizeof(float);
    const std::size_t src_table_bytes = src_table.size() * sizeof(int);
    const std::size_t dst_table_bytes = dst_table.size() * sizeof(int);
    DeviceBuffer src_k;
    DeviceBuffer src_v;
    DeviceBuffer src_dtable;
    DeviceBuffer dst_k;
    DeviceBuffer dst_v;
    DeviceBuffer dst_dtable;
    DeviceBuffer dnew_k;
    DeviceBuffer dnew_v;
    CHECK(src_k.allocate(src_bytes));
    CHECK(src_v.allocate(src_bytes));
    CHECK(src_dtable.allocate(src_table_bytes));
    CHECK(dst_k.allocate(dst_bytes));
    CHECK(dst_v.allocate(dst_bytes));
    CHECK(dst_dtable.allocate(dst_table_bytes));
    CHECK(dnew_k.allocate(kv_bytes));
    CHECK(dnew_v.allocate(kv_bytes));
    const std::vector<float> src_guard(src_values, 50.0f);
    const std::vector<float> src_v_guard(src_values, -50.0f);
    const std::vector<float> dst_guard(dst_values, 70.0f);
    const std::vector<float> dst_v_guard(dst_values, -70.0f);
    CHECK(src_k.upload(src_guard.data(), src_bytes));
    CHECK(src_v.upload(src_v_guard.data(), src_bytes));
    CHECK(src_dtable.upload(src_table.data(), src_table_bytes));
    CHECK(dst_k.upload(dst_guard.data(), dst_bytes));
    CHECK(dst_v.upload(dst_v_guard.data(), dst_bytes));
    CHECK(dst_dtable.upload(dst_table.data(), dst_table_bytes));
    CHECK(dnew_k.upload(k.data(), kv_bytes));
    CHECK(dnew_v.upload(v.data(), kv_bytes));
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              static_cast<const float*>(dnew_k.data()),
              static_cast<const float*>(dnew_v.data()),
              static_cast<float*>(src_k.data()),
              static_cast<float*>(src_v.data()),
              static_cast<const int*>(src_dtable.data()), kSrcBlock, 0, kRows,
              kKvDim) == Status::Ok);
    CHECK(instinct::kernel::cuda::attention_paged_kv_copy(
              static_cast<const float*>(src_k.data()),
              static_cast<const float*>(src_v.data()),
              static_cast<const int*>(src_dtable.data()), kSrcBlock,
              static_cast<float*>(dst_k.data()),
              static_cast<float*>(dst_v.data()),
              static_cast<const int*>(dst_dtable.data()), kDstBlock, 0, kRows,
              kKvDim) == Status::Ok);
    std::vector<float> expected_k(dst_values, 70.0f);
    std::vector<float> expected_v(dst_values, -70.0f);
    fill_pool(expected_k, expected_v, kDstBlock, kKvDim, k, v, kRows,
              dst_table);
    std::vector<float> actual_k(dst_values);
    std::vector<float> actual_v(dst_values);
    CHECK(dst_k.download(actual_k.data(), dst_bytes));
    CHECK(dst_v.download(actual_v.data(), dst_bytes));
    CHECK(actual_k == expected_k);
    CHECK(actual_v == expected_v);
    CHECK(instinct::kernel::cuda::attention_paged_kv_copy(
              nullptr, static_cast<const float*>(src_v.data()),
              static_cast<const int*>(src_dtable.data()), kSrcBlock,
              static_cast<float*>(dst_k.data()),
              static_cast<float*>(dst_v.data()),
              static_cast<const int*>(dst_dtable.data()), kDstBlock, 0, kRows,
              kKvDim) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_kv_copy(
              static_cast<const float*>(src_k.data()),
              static_cast<const float*>(src_v.data()),
              static_cast<const int*>(src_dtable.data()), 0,
              static_cast<float*>(dst_k.data()),
              static_cast<float*>(dst_v.data()),
              static_cast<const int*>(dst_dtable.data()), kDstBlock, 0, kRows,
              kKvDim) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_kv_copy(
              static_cast<const float*>(src_k.data()),
              static_cast<const float*>(src_v.data()),
              static_cast<const int*>(src_dtable.data()), kSrcBlock,
              static_cast<float*>(dst_k.data()),
              static_cast<float*>(dst_v.data()),
              static_cast<const int*>(dst_dtable.data()), kDstBlock, 0, 0,
              kKvDim) == Status::Error);
}

#endif  // !INSTINCT_KV_F16

void expect_contiguous_split_exact(
    const float* q_device, const std::vector<float>& q,
    const std::vector<float>& k_logical, const std::vector<float>& v_logical,
    int kv_len, int heads, int kv_heads, int head_dim, int splits,
    const std::vector<float>& actual, const char* name) {
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t k_bytes = k_logical.size() * sizeof(float);
    const std::size_t partials_values =
        static_cast<std::size_t>(heads) * splits * (head_dim + 2);
    DeviceBuffer ck;
    DeviceBuffer cv;
    DeviceBuffer cpartials;
    DeviceBuffer cout;
    CHECK(ck.allocate(k_bytes));
    CHECK(cv.allocate(k_bytes));
    CHECK(cpartials.allocate(partials_values * sizeof(float)));
    CHECK(cout.allocate(q_bytes));
    CHECK(ck.upload(k_logical.data(), k_bytes));
    CHECK(cv.upload(v_logical.data(), k_bytes));
    CHECK(instinct::kernel::cuda::attention_split(
              q_device, static_cast<const float*>(ck.data()),
              static_cast<const float*>(cv.data()), kv_len, heads, kv_heads,
              head_dim, splits, static_cast<float*>(cpartials.data()),
              static_cast<float*>(cout.data())) == Status::Ok);
    std::vector<float> expected(q.size());
    CHECK(cout.download(expected.data(), q_bytes));
    instinct::test::expect_close(actual, expected, name, 0.0f, 0.0f);
}

// Host copy of the first `values` q8 workspace entries and their block scales.
void download_q8_workspace(std::size_t values, std::vector<std::int8_t>* q8,
                           std::vector<float>* scales) {
    q8->resize(values);
    scales->resize(values / instinct::kernel::cuda::kQ8BlockValues);
    instinct::test::check_cuda(
        cudaMemcpy(q8->data(), instinct::kernel::cuda::q8_workspace.values,
                   values * sizeof(std::int8_t), cudaMemcpyDeviceToHost),
        "copy q8 workspace values");
    instinct::test::check_cuda(
        cudaMemcpy(scales->data(), instinct::kernel::cuda::q8_workspace.scales,
                   scales->size() * sizeof(float), cudaMemcpyDeviceToHost),
        "copy q8 workspace scales");
}

void expect_contiguous_split_q8_exact(
    const float* q_device, const std::vector<float>& q,
    const std::vector<float>& k_logical, const std::vector<float>& v_logical,
    const std::vector<float>& gate, int gate_stride, int kv_len, int heads,
    int kv_heads, int head_dim, int splits,
    const std::vector<float>& actual_out,
    const std::vector<std::int8_t>& actual_q8,
    const std::vector<float>& actual_scales, const char* name) {
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t k_bytes = k_logical.size() * sizeof(float);
    const std::size_t gate_bytes = gate.size() * sizeof(float);
    const std::size_t partials_values =
        static_cast<std::size_t>(heads) * splits * (head_dim + 2);
    DeviceBuffer ck;
    DeviceBuffer cv;
    DeviceBuffer cgate;
    DeviceBuffer cpartials;
    DeviceBuffer cout;
    CHECK(ck.allocate(k_bytes));
    CHECK(cv.allocate(k_bytes));
    CHECK(cgate.allocate(gate_bytes));
    CHECK(cpartials.allocate(partials_values * sizeof(float)));
    CHECK(cout.allocate(q_bytes));
    CHECK(ck.upload(k_logical.data(), k_bytes));
    CHECK(cv.upload(v_logical.data(), k_bytes));
    CHECK(cgate.upload(gate.data(), gate_bytes));
    CHECK(instinct::kernel::cuda::attention_split(
              q_device, static_cast<const float*>(ck.data()),
              static_cast<const float*>(cv.data()), kv_len, heads, kv_heads,
              head_dim, splits, static_cast<float*>(cpartials.data()),
              static_cast<float*>(cout.data())) == Status::Ok);
    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::sigmoid_mul_strided_q8(
              static_cast<const float*>(cout.data()),
              static_cast<const float*>(cgate.data()), heads, head_dim,
              gate_stride, static_cast<float*>(cout.data()), &generation) ==
          Status::Ok);
    CHECK(generation != 0);
    std::vector<float> expected_out(q.size());
    CHECK(cout.download(expected_out.data(), q_bytes));
    std::vector<std::int8_t> expected_q8;
    std::vector<float> expected_scales;
    download_q8_workspace(static_cast<std::size_t>(heads) * head_dim,
                          &expected_q8, &expected_scales);
    CHECK(actual_out == expected_out);
    CHECK(actual_q8 == expected_q8);
    CHECK(actual_scales == expected_scales);
    (void)name;
}

// How run_split_case checks its output: tolerance parity with the unsplit
// contiguous kernel, bitwise with the contiguous split, or (gated) bitwise
// out/q8 values/scales with contiguous split + sigmoid_mul_strided_q8.
enum class SplitCheck { Parity, Exact, Gated };

void run_split_case(int kv_len, int heads, int kv_heads, int head_dim,
                    int block_tokens, int splits,
                    const std::vector<int>& table, int seed, const char* name,
                    SplitCheck check = SplitCheck::Parity,
                    bool fused_shallow = false) {
    const bool gated = check == SplitCheck::Gated;
    const std::size_t row = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::vector<float> q =
        instinct::test::pattern(static_cast<std::size_t>(heads) * head_dim, 5,
                                seed, 13);
    const std::vector<float> k =
        kv_pattern(static_cast<std::size_t>(kv_len) * row, 3,
                                seed + 1, 17);
    const std::vector<float> v =
        kv_pattern(static_cast<std::size_t>(kv_len) * row, 7,
                                seed + 2, 19);
    int max_block = 0;
    for (int block : table) max_block = std::max(max_block, block);
    const std::size_t pool_values =
        static_cast<std::size_t>(max_block + 2) * block_tokens * row;
    std::vector<float> pool_k(pool_values, 50.0f);
    std::vector<float> pool_v(pool_values, -50.0f);
    fill_pool(pool_k, pool_v, block_tokens, row, k, v, kv_len, table);
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t pool_bytes = pool_k.size() * sizeof(float);
    const std::size_t table_bytes = table.size() * sizeof(int);
    const std::size_t partials_values =
        static_cast<std::size_t>(heads) * splits * (head_dim + 2);
    const std::size_t partials_bytes = partials_values * sizeof(float);
    DeviceBuffer dq;
    DeviceBuffer dk;
    DeviceBuffer dv;
    DeviceBuffer dtable;
    DeviceBuffer dpartials;
    DeviceBuffer dout;
    CHECK(dq.allocate(q_bytes));
    CHECK(dk.allocate(pool_bytes));
    CHECK(dv.allocate(pool_bytes));
    CHECK(dtable.allocate(table_bytes));
    CHECK(dpartials.allocate(partials_bytes));
    CHECK(dout.allocate(q_bytes));
    const std::vector<float> partial_sentinel(partials_values, -123.5f);
    CHECK(dq.upload(q.data(), q_bytes));
    CHECK(upload_pool(dk, pool_k));
    CHECK(upload_pool(dv, pool_v));
    CHECK(dtable.upload(table.data(), table_bytes));
    if (fused_shallow) {
        CHECK(dpartials.upload(partial_sentinel.data(), partials_bytes));
    }
    const int gate_stride = gated ? 2 * head_dim : 0;
    const std::vector<float> gate =
        gated ? instinct::test::pattern(
                    static_cast<std::size_t>(heads) * gate_stride, 9, seed + 3,
                    29)
              : std::vector<float>{};
    DeviceBuffer dgate;
    if (gated) {
        CHECK(dgate.allocate(gate.size() * sizeof(float)));
        CHECK(dgate.upload(gate.data(), gate.size() * sizeof(float)));
    }
    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::attention_paged_split(
              static_cast<const float*>(dq.data()),
              static_cast<const PagedKv*>(dk.data()),
              static_cast<const PagedKv*>(dv.data()),
              static_cast<const int*>(dtable.data()), block_tokens, kv_len,
              heads, kv_heads, head_dim, splits,
              static_cast<float*>(dpartials.data()),
              static_cast<float*>(dout.data()),
              gated ? static_cast<const float*>(dgate.data()) : nullptr,
              gate_stride, gated ? &generation : nullptr) == Status::Ok);
    if (fused_shallow) {
        std::vector<float> partials_after(partials_values);
        CHECK(dpartials.download(partials_after.data(), partials_bytes));
        CHECK(partials_after == partial_sentinel);
    }
    std::vector<float> actual(q.size());
    CHECK(dout.download(actual.data(), q_bytes));
    if (gated) {
        CHECK(generation != 0);
        std::vector<std::int8_t> actual_q8;
        std::vector<float> actual_scales;
        download_q8_workspace(q.size(), &actual_q8, &actual_scales);
        expect_contiguous_split_q8_exact(
            static_cast<const float*>(dq.data()), q, k, v, gate, gate_stride,
            kv_len, heads, kv_heads, head_dim, splits, actual, actual_q8,
            actual_scales, name);
    } else if (check == SplitCheck::Exact) {
        expect_contiguous_split_exact(
            static_cast<const float*>(dq.data()), q, k, v, kv_len, heads,
            kv_heads, head_dim, splits, actual, name);
    } else {
        expect_contiguous_parity(static_cast<const float*>(dq.data()), q, k, v,
                                 1, kv_len, heads, kv_heads, head_dim, actual,
                                 name);
    }
}

void run_prefill_split_exact_case(
    int q_len, int kv_len, int heads, int kv_heads, int head_dim,
    int block_tokens, int splits, const std::vector<int>& table, int seed,
    const char* name, bool gated = false) {
    const std::size_t row = static_cast<std::size_t>(kv_heads) * head_dim;
    const std::vector<float> q = instinct::test::pattern(
        static_cast<std::size_t>(q_len) * heads * head_dim, 5, seed, 13);
    const std::vector<float> k =
        kv_pattern(static_cast<std::size_t>(kv_len) * row, 3,
                                seed + 1, 17);
    const std::vector<float> v =
        kv_pattern(static_cast<std::size_t>(kv_len) * row, 7,
                                seed + 2, 19);
    int max_block = 0;
    for (int block : table) max_block = std::max(max_block, block);
    const std::size_t pool_values =
        static_cast<std::size_t>(max_block + 2) * block_tokens * row;
    std::vector<float> pool_k(pool_values, 50.0f);
    std::vector<float> pool_v(pool_values, -50.0f);
    fill_pool(pool_k, pool_v, block_tokens, row, k, v, kv_len, table);
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t k_bytes = k.size() * sizeof(float);
    const std::size_t pool_bytes = pool_k.size() * sizeof(float);
    const std::size_t table_bytes = table.size() * sizeof(int);
    const std::size_t partials_values =
        static_cast<std::size_t>(q_len) * heads * splits * (head_dim + 2);
    const int gate_stride = gated ? 2 * head_dim : 0;
    const std::vector<float> gate = gated
        ? instinct::test::pattern(
              static_cast<std::size_t>(q_len) * heads * gate_stride, 9,
              seed + 3, 29)
        : std::vector<float>{};
    const std::size_t gate_bytes = gate.size() * sizeof(float);
    const std::size_t tile_bytes =
        gated ? static_cast<std::size_t>(q_len) * heads * head_dim *
                    sizeof(std::uint16_t)
              : 0;
    DeviceBuffer dq;
    DeviceBuffer dk;
    DeviceBuffer dv;
    DeviceBuffer dtable;
    DeviceBuffer dpartials;
    DeviceBuffer dout;
    DeviceBuffer dgate;
    DeviceBuffer dtile;
    CHECK(dq.allocate(q_bytes));
    CHECK(dk.allocate(pool_bytes));
    CHECK(dv.allocate(pool_bytes));
    CHECK(dtable.allocate(table_bytes));
    CHECK(dpartials.allocate(partials_values * sizeof(float)));
    CHECK(dout.allocate(q_bytes));
    if (gated) {
        CHECK(dgate.allocate(gate_bytes));
        CHECK(dtile.allocate(tile_bytes));
        CHECK(dgate.upload(gate.data(), gate_bytes));
    }
    CHECK(dq.upload(q.data(), q_bytes));
    CHECK(upload_pool(dk, pool_k));
    CHECK(upload_pool(dv, pool_v));
    CHECK(dtable.upload(table.data(), table_bytes));
    CHECK(instinct::kernel::cuda::attention_paged_prefill_split(
              static_cast<const float*>(dq.data()),
              static_cast<const PagedKv*>(dk.data()),
              static_cast<const PagedKv*>(dv.data()),
              static_cast<const int*>(dtable.data()), block_tokens, q_len,
              kv_len, heads, kv_heads, head_dim, splits,
              static_cast<float*>(dpartials.data()),
              static_cast<float*>(dout.data()),
              gated ? static_cast<const float*>(dgate.data()) : nullptr,
              gate_stride, gated ? dtile.data() : nullptr) == Status::Ok);
    std::vector<float> actual(q.size());
    CHECK(dout.download(actual.data(), q_bytes));
    DeviceBuffer ck;
    DeviceBuffer cv;
    DeviceBuffer cpartials;
    DeviceBuffer cout;
    DeviceBuffer cgate;
    DeviceBuffer ctile;
    CHECK(ck.allocate(k_bytes));
    CHECK(cv.allocate(k_bytes));
    CHECK(cpartials.allocate(partials_values * sizeof(float)));
    CHECK(cout.allocate(q_bytes));
    if (gated) {
        CHECK(cgate.allocate(gate_bytes));
        CHECK(ctile.allocate(tile_bytes));
        CHECK(cgate.upload(gate.data(), gate_bytes));
    }
    CHECK(ck.upload(k.data(), k_bytes));
    CHECK(cv.upload(v.data(), k_bytes));
    CHECK(instinct::kernel::cuda::attention_prefill_split(
              static_cast<const float*>(dq.data()),
              static_cast<const float*>(ck.data()),
              static_cast<const float*>(cv.data()), q_len, kv_len, heads,
              kv_heads, head_dim, splits,
              static_cast<float*>(cpartials.data()),
              static_cast<float*>(cout.data()),
              gated ? static_cast<const float*>(cgate.data()) : nullptr,
              gate_stride, gated ? ctile.data() : nullptr) == Status::Ok);
    std::vector<float> expected(q.size());
    CHECK(cout.download(expected.data(), q_bytes));
    instinct::test::expect_close(actual, expected, name, 0.0f, 0.0f);
    if (gated) {
        std::vector<std::uint16_t> actual_tile(tile_bytes / 2);
        std::vector<std::uint16_t> expected_tile(tile_bytes / 2);
        CHECK(dtile.download(actual_tile.data(), tile_bytes));
        CHECK(ctile.download(expected_tile.data(), tile_bytes));
        CHECK(actual_tile == expected_tile);
    }
}

void check_paged_split_batch() {
    const auto run_batch = [](int heads, int kv_heads, int head_dim,
                              int block_tokens, const std::vector<int>& kv_lens,
                              const std::vector<int>& split_counts,
                              const std::vector<std::vector<int>>& tables,
                              const std::vector<int>& seeds,
                              const char* name, bool gated = false) {
        const int batch = static_cast<int>(kv_lens.size());
        CHECK(batch >= 1 && batch <= instinct::kernel::cuda::kBatchKernelMax);
        const std::size_t row =
            static_cast<std::size_t>(kv_heads) * head_dim;
        int max_block = 0;
        for (const auto& table : tables) {
            for (int block : table) max_block = std::max(max_block, block);
        }
        const std::size_t pool_values =
            static_cast<std::size_t>(max_block + 2) * block_tokens * row;
        std::vector<float> pool_k(pool_values, 50.0f);
        std::vector<float> pool_v(pool_values, -50.0f);
        std::vector<std::vector<float>> qs;
        std::vector<std::vector<float>> ks;
        std::vector<std::vector<float>> vs;
        for (int i = 0; i < batch; ++i) {
            const int seed = seeds[static_cast<std::size_t>(i)];
            qs.push_back(instinct::test::pattern(
                static_cast<std::size_t>(heads) * head_dim, 5, seed, 13));
            ks.push_back(kv_pattern(
                static_cast<std::size_t>(kv_lens[static_cast<std::size_t>(i)]) *
                    row,
                3, seed + 1, 17));
            vs.push_back(kv_pattern(
                static_cast<std::size_t>(kv_lens[static_cast<std::size_t>(i)]) *
                    row,
                7, seed + 2, 19));
            fill_pool(pool_k, pool_v, block_tokens, row,
                      ks.back(), vs.back(),
                      kv_lens[static_cast<std::size_t>(i)],
                      tables[static_cast<std::size_t>(i)]);
        }
        const std::size_t q_bytes =
            static_cast<std::size_t>(heads) * head_dim * sizeof(float);
        const std::size_t pool_bytes = pool_k.size() * sizeof(float);
        DeviceBuffer dk;
        DeviceBuffer dv;
        std::vector<DeviceBuffer> q_bufs(static_cast<std::size_t>(batch));
        std::vector<DeviceBuffer> out_bufs(static_cast<std::size_t>(batch));
        std::vector<DeviceBuffer> table_bufs(static_cast<std::size_t>(batch));
        std::vector<DeviceBuffer> partial_bufs(static_cast<std::size_t>(batch));
        std::vector<DeviceBuffer> gate_bufs(static_cast<std::size_t>(batch));
        std::vector<std::vector<float>> gates;
        std::vector<const float*> q_ptrs(static_cast<std::size_t>(batch));
        std::vector<float*> out_ptrs(static_cast<std::size_t>(batch));
        std::vector<const int*> table_ptrs(static_cast<std::size_t>(batch));
        std::vector<float*> partial_ptrs(static_cast<std::size_t>(batch));
        std::vector<const float*> gate_ptrs(static_cast<std::size_t>(batch));
        const int gate_stride = gated ? 2 * head_dim : 0;
        CHECK(dk.allocate(pool_bytes));
        CHECK(dv.allocate(pool_bytes));
        CHECK(upload_pool(dk, pool_k));
        CHECK(upload_pool(dv, pool_v));
        for (int i = 0; i < batch; ++i) {
            const std::size_t slot = static_cast<std::size_t>(i);
            const std::size_t partial_values =
                static_cast<std::size_t>(heads) *
                static_cast<std::size_t>(split_counts[slot]) *
                static_cast<std::size_t>(head_dim + 2);
            CHECK(q_bufs[slot].allocate(q_bytes));
            CHECK(out_bufs[slot].allocate(q_bytes));
            CHECK(table_bufs[slot].allocate(
                tables[slot].size() * sizeof(int)));
            CHECK(partial_bufs[slot].allocate(partial_values * sizeof(float)));
            CHECK(q_bufs[slot].upload(qs[slot].data(), q_bytes));
            CHECK(table_bufs[slot].upload(
                tables[slot].data(), tables[slot].size() * sizeof(int)));
            q_ptrs[slot] = static_cast<const float*>(q_bufs[slot].data());
            out_ptrs[slot] = static_cast<float*>(out_bufs[slot].data());
            table_ptrs[slot] = static_cast<const int*>(table_bufs[slot].data());
            partial_ptrs[slot] =
                static_cast<float*>(partial_bufs[slot].data());
            if (gated) {
                gates.push_back(instinct::test::pattern(
                    static_cast<std::size_t>(heads) * gate_stride, 9,
                    seeds[slot] + 3, 29));
                CHECK(gate_bufs[slot].allocate(
                    gates.back().size() * sizeof(float)));
                CHECK(gate_bufs[slot].upload(
                    gates.back().data(), gates.back().size() * sizeof(float)));
                gate_ptrs[slot] =
                    static_cast<const float*>(gate_bufs[slot].data());
            }
        }
        std::uint64_t generation = 0;
        CHECK(instinct::kernel::cuda::attention_paged_split_batch(
                  q_ptrs.data(), static_cast<const PagedKv*>(dk.data()),
                  static_cast<const PagedKv*>(dv.data()), table_ptrs.data(),
                  kv_lens.data(), split_counts.data(), block_tokens, batch,
                  heads, kv_heads, head_dim, partial_ptrs.data(),
                  out_ptrs.data(), gated ? gate_ptrs.data() : nullptr,
                  gate_stride, gated ? &generation : nullptr) == Status::Ok);
        if (gated) CHECK(generation != 0);
        const std::size_t per_sequence_values =
            static_cast<std::size_t>(heads) * head_dim;
        std::vector<std::int8_t> paged_q8;
        std::vector<float> paged_scales;
        if (gated) {
            download_q8_workspace(
                static_cast<std::size_t>(batch) * per_sequence_values,
                &paged_q8, &paged_scales);
        }
        for (int i = 0; i < batch; ++i) {
            const std::size_t slot = static_cast<std::size_t>(i);
            std::vector<float> actual(qs[slot].size());
            CHECK(out_bufs[slot].download(actual.data(), q_bytes));
            if (gated) {
                const std::size_t per_sequence_scales =
                    per_sequence_values /
                    instinct::kernel::cuda::kQ8BlockValues;
                std::vector<std::int8_t> actual_q8(
                    paged_q8.begin() +
                        static_cast<std::ptrdiff_t>(slot * per_sequence_values),
                    paged_q8.begin() +
                        static_cast<std::ptrdiff_t>((slot + 1) *
                                                    per_sequence_values));
                std::vector<float> actual_scales(
                    paged_scales.begin() +
                        static_cast<std::ptrdiff_t>(slot * per_sequence_scales),
                    paged_scales.begin() +
                        static_cast<std::ptrdiff_t>((slot + 1) *
                                                    per_sequence_scales));
                expect_contiguous_split_q8_exact(
                    q_ptrs[slot], qs[slot], ks[slot], vs[slot], gates[slot],
                    gate_stride, kv_lens[slot], heads, kv_heads, head_dim,
                    split_counts[slot], actual, actual_q8, actual_scales,
                    name);
            } else {
                expect_contiguous_split_exact(
                    q_ptrs[slot], qs[slot], ks[slot], vs[slot], kv_lens[slot],
                    heads, kv_heads, head_dim, split_counts[slot], actual,
                    name);
            }
        }
    };
    run_batch(8, 2, 64, 4, {10, 31}, {4, 8},
              {{5, 1, 7}, {3, 0, 2, 4, 6, 9, 8, 10}}, {301, 302},
              "paged split batch small");
    run_batch(16, 4, 128, 4, {37, 37}, {64, 64},
              {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
               {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}},
              {303, 304}, "paged split batch grouped");
    run_batch(8, 2, 64, 4, {10, 31}, {4, 8},
              {{5, 1, 7}, {3, 0, 2, 4, 6, 9, 8, 10}}, {305, 306},
              "paged split batch gated", true);
    run_batch(16, 4, 128, 4, {37, 37}, {8, 8},
              {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
               {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}},
              {307, 308}, "paged split batch grouped gated", true);
    run_batch(8, 2, 64, 4, {37, 37}, {37, 37},
              {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
               {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}},
              {309, 310}, "paged split batch deep gated", true);
    DeviceBuffer q;
    DeviceBuffer kp;
    DeviceBuffer vp;
    DeviceBuffer table;
    DeviceBuffer partials;
    DeviceBuffer out;
    CHECK(q.allocate(64));
    CHECK(kp.allocate(64));
    CHECK(vp.allocate(64));
    CHECK(table.allocate(64));
    CHECK(partials.allocate(64));
    CHECK(out.allocate(64));
    const float* qp = static_cast<const float*>(q.data());
    const PagedKv* kpp = static_cast<const PagedKv*>(kp.data());
    const PagedKv* vpp = static_cast<const PagedKv*>(vp.data());
    const int* tp = static_cast<const int*>(table.data());
    float* pp = static_cast<float*>(partials.data());
    float* op = static_cast<float*>(out.data());
    const float* q_ptrs[1] = {qp};
    const int* t_ptrs[1] = {tp};
    float* p_ptrs[1] = {pp};
    float* o_ptrs[1] = {op};
    const int lens[1] = {1};
    const int counts[1] = {1};
    CHECK(instinct::kernel::cuda::attention_paged_split_batch(
              nullptr, kpp, vpp, t_ptrs, lens, counts, 4, 1, 4, 2, 64, p_ptrs,
              o_ptrs) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_split_batch(
              q_ptrs, kpp, vpp, t_ptrs, lens, counts, 4, 0, 4, 2, 64, p_ptrs,
              o_ptrs) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_split_batch(
              q_ptrs, kpp, vpp, t_ptrs, lens, counts, 4, 1, 4, 2, 48, p_ptrs,
              o_ptrs) == Status::Unsupported);
    CHECK(instinct::kernel::cuda::attention_paged_split_batch(
              q_ptrs, kpp + 1, vpp, t_ptrs, lens, counts, 4, 1, 4, 2, 64,
              p_ptrs, o_ptrs) == Status::Unsupported);
    CHECK(instinct::kernel::cuda::attention_paged_split_batch(
              q_ptrs, kpp, vpp + 1, t_ptrs, lens, counts, 4, 1, 4, 2, 64,
              p_ptrs, o_ptrs) == Status::Unsupported);
    std::uint64_t generation = 0;
    CHECK(instinct::kernel::cuda::attention_paged_split_batch(
              q_ptrs, kpp, vpp, t_ptrs, lens, counts, 4, 1, 4, 2, 64, p_ptrs,
              o_ptrs, q_ptrs, 128, nullptr) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_split_batch(
              q_ptrs, kpp, vpp, t_ptrs, lens, counts, 4, 1, 4, 2, 64, p_ptrs,
              o_ptrs, nullptr, 0, &generation) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_split_batch(
              q_ptrs, kpp, vpp, t_ptrs, lens, counts, 4, 1, 4, 2, 64, p_ptrs,
              o_ptrs, q_ptrs, 32, &generation) == Status::Error);
}

void check_paged_split() {
    constexpr bool fused_shallow = true;
    run_split_case(1, 8, 2, 64, 4, 4, {3}, 101, "paged split one key");
    run_split_case(10, 8, 2, 64, 4, 16, {5, 1, 7}, 102,
                   "paged split more splits than keys");
    run_split_case(31, 8, 2, 64, 4, 8, {3, 1, 0, 2, 4, 5, 6, 7}, 103,
                   "paged split shallow exact fused", SplitCheck::Exact,
                   fused_shallow);
    std::vector<int> long_table;
    for (int block = 0; block < 33; ++block) {
        long_table.push_back((block * 5 + 3) % 64);
    }
    run_split_case(129, 8, 2, 64, 4, 64, long_table, 104,
                   "paged split deep");
    run_split_case(37, 24, 4, 256, 4, 32, {4, 2, 6, 1, 0, 3, 5, 7, 8, 9}, 105,
                   "paged split 27B head shape");
    run_split_case(37, 8, 2, 128, 4, 32, {4, 2, 6, 1, 0, 3, 5, 7, 8, 9}, 106,
                   "paged split exact shallow", SplitCheck::Exact);
    run_split_case(129, 8, 2, 64, 4, 64, long_table, 107,
                   "paged split exact deep", SplitCheck::Exact);
    run_split_case(129, 24, 4, 256, 4, 64, long_table, 108,
                   "paged split exact deep 27B shape", SplitCheck::Exact);
    run_split_case(129, 24, 4, 256, 4, 128, long_table, 109,
                   "paged split exact triple deep 27B shape",
                   SplitCheck::Exact);
    run_split_case(129, 16, 4, 256, 4, 128, long_table, 110,
                   "paged split exact pair deep", SplitCheck::Exact);
    run_split_case(31, 8, 2, 64, 4, 8, {3, 1, 0, 2, 4, 5, 6, 7}, 111,
                   "paged split gated shallow fused", SplitCheck::Gated,
                   fused_shallow);
    run_split_case(129, 24, 4, 256, 4, 64, long_table, 112,
                   "paged split gated deep 27B shape", SplitCheck::Gated);
    run_split_case(517, 24, 4, 256, 128, 8, {3, 1, 5, 0, 2}, 113,
                   "paged split 3-stage fused 27B shape", SplitCheck::Gated,
                   fused_shallow);
    run_split_case(4097, 24, 4, 256, 128, 128, long_table, 114,
                   "paged split 4-stage triple 27B shape", SplitCheck::Gated);

    std::vector<int> prefill_table;
    for (int block = 0; block < 80; ++block) {
        prefill_table.push_back((block * 7 + 3) % 96);
    }
    run_prefill_split_exact_case(24, 300, 8, 2, 128, 4, 7, prefill_table, 201,
                                 "paged prefill split exact");
    run_prefill_split_exact_case(5, 260, 8, 2, 64, 4, 7, prefill_table, 202,
                                 "paged prefill split exact narrow");
    run_prefill_split_exact_case(24, 300, 24, 4, 256, 4, 7, prefill_table, 203,
                                 "paged prefill split exact 27B shape");
    run_prefill_split_exact_case(24, 300, 8, 2, 128, 4, 7, prefill_table, 204,
                                 "paged prefill split gated exact", true);
    run_prefill_split_exact_case(5, 260, 8, 2, 64, 4, 7, prefill_table, 205,
                                 "paged prefill split gated exact narrow", true);
    run_prefill_split_exact_case(24, 300, 24, 4, 256, 4, 7, prefill_table, 206,
                                 "paged prefill split gated exact 27B shape",
                                 true);
    DeviceBuffer q;
    DeviceBuffer kp;
    DeviceBuffer vp;
    DeviceBuffer table;
    DeviceBuffer partials;
    DeviceBuffer out;
    CHECK(q.allocate(64));
    CHECK(kp.allocate(64));
    CHECK(vp.allocate(64));
    CHECK(table.allocate(64));
    CHECK(partials.allocate(64));
    CHECK(out.allocate(64));
    const auto* qp = static_cast<const float*>(q.data());
    const auto* kpp = static_cast<const PagedKv*>(kp.data());
    const auto* vpp = static_cast<const PagedKv*>(vp.data());
    const auto* tp = static_cast<const int*>(table.data());
    auto* pp = static_cast<float*>(partials.data());
    auto* op = static_cast<float*>(out.data());
    CHECK(instinct::kernel::cuda::attention_paged_split(
              nullptr, kpp, vpp, tp, 4, 1, 4, 2, 64, 4, pp, op) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_split(
              qp, kpp, vpp, tp, 4, 0, 4, 2, 64, 4, pp, op) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_split(
              qp, kpp, vpp, tp, 4, 1, 4, 2, 64, 0, pp, op) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_split(
              qp, kpp, vpp, tp, 4, 1, 4, 2, 48, 4, pp, op) == Status::Unsupported);
    CHECK(instinct::kernel::cuda::attention_paged_split(
              qp, kpp + 1, vpp, tp, 4, 1, 4, 2, 64, 4, pp, op) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::attention_paged_split(
              qp, kpp, vpp + 1, tp, 4, 1, 4, 2, 64, 4, pp, op) ==
          Status::Unsupported);
    std::uint64_t split_generation = 0;
    CHECK(instinct::kernel::cuda::attention_paged_split(
              qp, kpp, vpp, tp, 4, 1, 4, 2, 64, 4, pp, op, qp, 128,
              nullptr) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_split(
              qp, kpp, vpp, tp, 4, 1, 4, 2, 64, 4, pp, op, nullptr, 0,
              &split_generation) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_prefill_split(
              nullptr, kpp, vpp, tp, 4, 1, 1, 4, 2, 64, 1, pp, op) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_prefill_split(
              qp, kpp, vpp, tp, 4, 2, 1, 4, 2, 64, 1, pp, op) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_prefill_split(
              qp, kpp, vpp, tp, 4, 1, 1, 4, 2, 64, 0, pp, op) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_prefill_split(
              qp, kpp, vpp, tp, 4, 1, 1, 4, 2, 48, 1, pp, op) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::attention_paged_prefill_split(
              qp, kpp, vpp, tp, 4, 1, 1, 4, 2, 64, 1, pp, op, qp, 64,
              nullptr) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_prefill_split(
              qp, kpp, vpp, tp, 4, 1, 1, 4, 2, 64, 1, pp, op, nullptr, 0,
              op) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_prefill_split(
              qp, kpp, vpp, tp, 4, 1, 1, 4, 2, 64, 1, pp, op, qp, 32,
              op) == Status::Error);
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
        kv_pattern(static_cast<std::size_t>(kPrefix) * row, 3, 11,
                                17);
    const std::vector<float> prefix_v =
        kv_pattern(static_cast<std::size_t>(kPrefix) * row, 7, 12,
                                19);
    const std::size_t suffix_values =
        static_cast<std::size_t>(kKvLen - kPrefix) * row;
    const std::vector<float> tail_a_k =
        kv_pattern(suffix_values, 5, 21, 23);
    const std::vector<float> tail_a_v =
        kv_pattern(suffix_values, 9, 22, 29);
    const std::vector<float> tail_b_k =
        kv_pattern(suffix_values, 5, 31, 23);
    const std::vector<float> tail_b_v =
        kv_pattern(suffix_values, 9, 32, 29);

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
#if !INSTINCT_KV_F16
    // Build the same pool through the paged writer: write the shared prefix
    // once, then each sequence's tail through its own table.
    {
        const std::size_t pool_bytes = pool_k.size() * sizeof(float);
        DeviceBuffer dk;
        DeviceBuffer dv;
        DeviceBuffer dtable_a;
        DeviceBuffer dtable_b;
        DeviceBuffer dprefix_k;
        DeviceBuffer dprefix_v;
        DeviceBuffer dtail_a_k;
        DeviceBuffer dtail_a_v;
        DeviceBuffer dtail_b_k;
        DeviceBuffer dtail_b_v;
        CHECK(dk.allocate(pool_bytes));
        CHECK(dv.allocate(pool_bytes));
        CHECK(dtable_a.allocate(table_a.size() * sizeof(int)));
        CHECK(dtable_b.allocate(table_b.size() * sizeof(int)));
        CHECK(dprefix_k.allocate(prefix_k.size() * sizeof(float)));
        CHECK(dprefix_v.allocate(prefix_v.size() * sizeof(float)));
        CHECK(dtail_a_k.allocate(tail_a_k.size() * sizeof(float)));
        CHECK(dtail_a_v.allocate(tail_a_v.size() * sizeof(float)));
        CHECK(dtail_b_k.allocate(tail_b_k.size() * sizeof(float)));
        CHECK(dtail_b_v.allocate(tail_b_v.size() * sizeof(float)));
        const std::vector<float> guard_k(pool_k.size(), 50.0f);
        const std::vector<float> guard_v(pool_v.size(), -50.0f);
        CHECK(dk.upload(guard_k.data(), pool_bytes));
        CHECK(dv.upload(guard_v.data(), pool_bytes));
        CHECK(dtable_a.upload(table_a.data(), table_a.size() * sizeof(int)));
        CHECK(dtable_b.upload(table_b.data(), table_b.size() * sizeof(int)));
        CHECK(dprefix_k.upload(prefix_k.data(), prefix_k.size() * sizeof(float)));
        CHECK(dprefix_v.upload(prefix_v.data(), prefix_v.size() * sizeof(float)));
        CHECK(dtail_a_k.upload(tail_a_k.data(), tail_a_k.size() * sizeof(float)));
        CHECK(dtail_a_v.upload(tail_a_v.data(), tail_a_v.size() * sizeof(float)));
        CHECK(dtail_b_k.upload(tail_b_k.data(), tail_b_k.size() * sizeof(float)));
        CHECK(dtail_b_v.upload(tail_b_v.data(), tail_b_v.size() * sizeof(float)));
        const auto* ta = static_cast<const int*>(dtable_a.data());
        const auto* tb = static_cast<const int*>(dtable_b.data());
        auto* kp = static_cast<float*>(dk.data());
        auto* vp = static_cast<float*>(dv.data());
        CHECK(instinct::kernel::cuda::attention_kv_append_paged(
                  static_cast<const float*>(dprefix_k.data()),
                  static_cast<const float*>(dprefix_v.data()), kp, vp, ta,
                  kBlockTokens, 0, kPrefix, static_cast<int>(row)) == Status::Ok);
        CHECK(instinct::kernel::cuda::attention_kv_append_paged(
                  static_cast<const float*>(dtail_a_k.data()),
                  static_cast<const float*>(dtail_a_v.data()), kp, vp, ta,
                  kBlockTokens, kPrefix, kKvLen - kPrefix,
                  static_cast<int>(row)) == Status::Ok);
        CHECK(instinct::kernel::cuda::attention_kv_append_paged(
                  static_cast<const float*>(dtail_b_k.data()),
                  static_cast<const float*>(dtail_b_v.data()), kp, vp, tb,
                  kBlockTokens, kPrefix, kKvLen - kPrefix,
                  static_cast<int>(row)) == Status::Ok);
        std::vector<float> written_k(pool_k.size());
        std::vector<float> written_v(pool_v.size());
        CHECK(dk.download(written_k.data(), pool_bytes));
        CHECK(dv.download(written_v.data(), pool_bytes));
        CHECK(written_k == pool_k);
        CHECK(written_v == pool_v);
    }
#endif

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
    run_grouped_paged_case(
        {q_a, q_b}, {kKvLen, kKvLen}, {table_a, table_b}, {a_k, b_k},
        {a_v, b_v}, kHeads, kKvHeads, kHeadDim, kBlockTokens, pool_k, pool_v,
        "paged grouped decode");
    run_grouped_paged_case(
        {q_a, q_b}, {kKvLen, 5}, {table_a, table_b}, {a_k, b_k},
        {a_v, b_v}, kHeads, kKvHeads, kHeadDim, kBlockTokens, pool_k, pool_v,
        "paged grouped decode mixed depth");
}

#if !INSTINCT_KV_F16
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
    CHECK(call(qp, kp + 1, vp, tp, 4, 1, 1, 4, 2, 64, op) ==
          Status::Unsupported);
    CHECK(call(qp, kp, vp + 1, tp, 4, 1, 1, 4, 2, 64, op) ==
          Status::Unsupported);

    auto* kp_mut = static_cast<float*>(k.data());
    auto* vp_mut = static_cast<float*>(v.data());
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              nullptr, kp, kp_mut, vp_mut, tp, 4, 0, 1, 64) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              kp, kp, kp_mut, vp_mut, tp, 0, 0, 1, 64) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              kp, kp, kp_mut, vp_mut, tp, 4, -1, 1, 64) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              kp, kp, kp_mut, vp_mut, tp, 4, 0, 0, 64) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              kp, kp, kp_mut, vp_mut, tp, 4, 0, 1, 0) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_kv_append_paged(
              kp, kp, kp_mut, vp_mut, nullptr, 4, 0, 1, 64) == Status::Error);

    const int* tables[1] = {tp};
    const int positions[1] = {0};
    CHECK(instinct::kernel::cuda::attention_kv_append_paged_batch(
              nullptr, kp, kp_mut, vp_mut, tables, 4, positions, 1, 64) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::attention_kv_append_paged_batch(
              kp, kp, kp_mut, vp_mut, tables, 4, positions, 0, 64) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::attention_kv_append_paged_batch(
              kp, kp, kp_mut, vp_mut, tables, 4, positions,
              instinct::kernel::cuda::kBatchKernelMax + 1, 64) ==
          Status::Error);
    const int* null_tables[1] = {nullptr};
    CHECK(instinct::kernel::cuda::attention_kv_append_paged_batch(
              kp, kp, kp_mut, vp_mut, null_tables, 4, positions, 1, 64) ==
          Status::Error);
    const int negative[1] = {-1};
    CHECK(instinct::kernel::cuda::attention_kv_append_paged_batch(
              kp, kp, kp_mut, vp_mut, tables, 4, negative, 1, 64) ==
          Status::Error);

    const float* qs[1] = {qp};
    float* outs[1] = {op};
    const int lens[1] = {1};
    CHECK(instinct::kernel::cuda::attention_paged_batch(
              nullptr, kp, vp, tables, lens, 4, 1, 4, 2, 64, outs) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_batch(
              qs, kp, vp, tables, lens, 4, 0, 4, 2, 64, outs) == Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_batch(
              qs, kp, vp, tables, lens, 4,
              instinct::kernel::cuda::kBatchKernelMax + 1, 4, 2, 64, outs) ==
          Status::Error);
    const int zero_lens[1] = {0};
    CHECK(instinct::kernel::cuda::attention_paged_batch(
              qs, kp, vp, tables, zero_lens, 4, 1, 4, 2, 64, outs) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::attention_paged_batch(
              qs, kp, vp, tables, lens, 4, 1, 4, 2, 48, outs) ==
          Status::Unsupported);
    CHECK(instinct::kernel::cuda::attention_paged_batch(
              qs, kp + 1, vp, tables, lens, 4, 1, 4, 2, 64, outs) ==
          Status::Unsupported);
}
#endif
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA paged attention", [] {
        check_decode_and_prefill();
#if !INSTINCT_KV_F16
        check_paged_writer();
        check_paged_writer_batch();
        check_paged_gather();
        check_paged_copy();
#endif
        check_paged_split();
    check_paged_split_batch();
        check_shared_prefix_pool();
#if !INSTINCT_KV_F16
        check_argument_errors();
#endif
    });
}
