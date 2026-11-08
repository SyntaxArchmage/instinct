#include "kernel/cuda/rope.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <vector>

namespace {
void check_rope() {
    constexpr int tokens = 3;
    constexpr int heads = 130;  // pairs_per_token = 260 spans two thread blocks
    constexpr int head_dim = 8;
    constexpr int rot = 4;
    constexpr int half = rot / 2;
    const std::size_t values = static_cast<std::size_t>(tokens) * heads * head_dim;

    const std::vector<float> base = instinct::test::pattern(values, 5, 7, 13);
    std::vector<float> expected = base;
    std::vector<float> inv(half);
    std::vector<float> cos_table(static_cast<std::size_t>(tokens) * half);
    std::vector<float> sin_table(cos_table.size());
    instinct::kernel::rope_inv_freq(rot, 10000.0f, inv.data());
    for (int t = 0; t < tokens; ++t) {
        instinct::kernel::rope_tables(inv.data(), rot, 17 + t,
                                      cos_table.data() + t * half,
                                      sin_table.data() + t * half);
        for (int h = 0; h < heads; ++h) {
            instinct::kernel::apply_rope(
                expected.data() + (t * heads + h) * head_dim, rot,
                cos_table.data() + t * half, sin_table.data() + t * half);
        }
    }

    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_cos;
    instinct::test::DeviceBuffer device_sin;
    const std::size_t v_bytes = values * sizeof(float);
    const std::size_t table_bytes = cos_table.size() * sizeof(float);
    CHECK(device_v.allocate(v_bytes));
    CHECK(device_cos.allocate(table_bytes));
    CHECK(device_sin.allocate(table_bytes));
    CHECK(device_v.upload(base.data(), v_bytes));
    CHECK(device_cos.upload(cos_table.data(), table_bytes));
    CHECK(device_sin.upload(sin_table.data(), table_bytes));

    float* v = static_cast<float*>(device_v.data());
    const float* cos = static_cast<const float*>(device_cos.data());
    const float* sin = static_cast<const float*>(device_sin.data());
    std::vector<float> actual(values);

    // rot = 0 is a no-op and needs no tables.
    CHECK(instinct::kernel::cuda::rope(v, tokens, heads, head_dim, 0, nullptr, nullptr) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(device_v.download(actual.data(), v_bytes));
    CHECK(actual == base);

    CHECK(instinct::kernel::cuda::rope(v, tokens, heads, head_dim, rot, cos, sin) ==
          instinct::kernel::cuda::Status::Ok);
    CHECK(device_v.download(actual.data(), v_bytes));
    instinct::test::expect_close(actual, expected, "cuda rope", 1e-6, 1e-6);

    using instinct::kernel::cuda::Status;
    // Absolute-position variants: a full-context table indexed by position.
    constexpr int context = 32;
    const int positions[tokens] = {17, 0, 31};
    std::vector<float> cos_full(static_cast<std::size_t>(context) * half);
    std::vector<float> sin_full(cos_full.size());
    for (int p = 0; p < context; ++p) {
        instinct::kernel::rope_tables(inv.data(), rot, p,
                                      cos_full.data() + p * half,
                                      sin_full.data() + p * half);
    }
    std::vector<float> expected_rows = base;
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            instinct::kernel::apply_rope(
                expected_rows.data() + (t * heads + h) * head_dim, rot,
                cos_full.data() + positions[t] * half,
                sin_full.data() + positions[t] * half);
        }
    }
    instinct::test::DeviceBuffer device_cos_full;
    instinct::test::DeviceBuffer device_sin_full;
    const std::size_t full_bytes = cos_full.size() * sizeof(float);
    CHECK(device_cos_full.allocate(full_bytes));
    CHECK(device_sin_full.allocate(full_bytes));
    CHECK(device_cos_full.upload(cos_full.data(), full_bytes));
    CHECK(device_sin_full.upload(sin_full.data(), full_bytes));
    instinct::kernel::cuda::RopeBatchPositions rows{};
    for (int t = 0; t < tokens; ++t) rows.value[t] = positions[t];
    CHECK(device_v.upload(base.data(), v_bytes));
    CHECK(instinct::kernel::cuda::rope_positioned_rows(
              v, tokens, heads, head_dim, rot,
              static_cast<const float*>(device_cos_full.data()),
              static_cast<const float*>(device_sin_full.data()),
              rows) == Status::Ok);
    CHECK(device_v.download(actual.data(), v_bytes));
    instinct::test::expect_close(actual, expected_rows, "cuda rope rows", 1e-6,
                                 1e-6);
    // Offset variant: the per-call table is the base-0 slice of positions
    // 17..19, so first_position=0 reproduces rope.
    CHECK(device_v.upload(base.data(), v_bytes));
    CHECK(instinct::kernel::cuda::rope_positioned(v, tokens, heads, head_dim, rot,
                                                  cos, sin, 0) == Status::Ok);
    CHECK(device_v.download(actual.data(), v_bytes));
    instinct::test::expect_close(actual, expected, "cuda rope positioned", 1e-6,
                                 1e-6);
    CHECK(instinct::kernel::cuda::rope(nullptr, tokens, heads, head_dim, rot, cos, sin) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::rope(v, 0, heads, head_dim, rot, cos, sin) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::rope(v, tokens, 0, head_dim, rot, cos, sin) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::rope(v, tokens, heads, 0, rot, cos, sin) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::rope(v, tokens, heads, head_dim, 3, cos, sin) ==
          Status::Error);
    CHECK(instinct::kernel::cuda::rope(v, tokens, heads, head_dim, head_dim + 2, cos,
                                       sin) == Status::Error);
    CHECK(instinct::kernel::cuda::rope(v, tokens, heads, head_dim, rot, nullptr, sin) ==
          Status::Error);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA rope", check_rope); }
