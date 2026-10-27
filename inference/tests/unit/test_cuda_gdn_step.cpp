#include "kernel/cuda/gdn_step.h"

#include "cuda_fixture.h"
#include "kernel/ops.h"

#include <cstddef>
#include <string>
#include <vector>

namespace {
void check_case(int heads, int key_heads, int key_dim, int value_dim,
                const char* name) {
    const std::size_t state_values =
        static_cast<std::size_t>(heads) * key_dim * value_dim;
    std::vector<float> state = instinct::test::pattern(state_values, 5, 7, 13);
    const std::vector<float> q =
        instinct::test::pattern(static_cast<std::size_t>(key_heads) * key_dim, 3, 1, 11);
    const std::vector<float> k =
        instinct::test::pattern(static_cast<std::size_t>(key_heads) * key_dim, 7, 5, 17);
    const std::vector<float> v =
        instinct::test::pattern(static_cast<std::size_t>(heads) * value_dim, 2, 9, 19);
    const std::vector<float> gate =
        instinct::test::pattern(static_cast<std::size_t>(heads), 1, 3, 7);
    const std::vector<float> beta =
        instinct::test::pattern(static_cast<std::size_t>(heads), 3, 2, 5);

    std::vector<float> expected_state = state;
    std::vector<float> expected_out(static_cast<std::size_t>(heads) * value_dim);
    std::vector<float> scratch(static_cast<std::size_t>(value_dim));
    for (int h = 0; h < heads; ++h) {
        const int kh = h % key_heads;
        instinct::kernel::gdn_step(
            expected_state.data() + static_cast<std::size_t>(h) * key_dim * value_dim,
            q.data() + static_cast<std::size_t>(kh) * key_dim,
            k.data() + static_cast<std::size_t>(kh) * key_dim,
            v.data() + static_cast<std::size_t>(h) * value_dim, gate[h], beta[h],
            key_dim, value_dim, scratch.data(),
            expected_out.data() + static_cast<std::size_t>(h) * value_dim);
    }

    instinct::test::DeviceBuffer device_state;
    instinct::test::DeviceBuffer device_q;
    instinct::test::DeviceBuffer device_k;
    instinct::test::DeviceBuffer device_v;
    instinct::test::DeviceBuffer device_gate;
    instinct::test::DeviceBuffer device_beta;
    instinct::test::DeviceBuffer device_out;
    const std::size_t state_bytes = state.size() * sizeof(float);
    const std::size_t q_bytes = q.size() * sizeof(float);
    const std::size_t v_bytes = v.size() * sizeof(float);
    const std::size_t scalar_bytes = gate.size() * sizeof(float);
    CHECK(device_state.allocate(state_bytes));
    CHECK(device_q.allocate(q_bytes));
    CHECK(device_k.allocate(q_bytes));
    CHECK(device_v.allocate(v_bytes));
    CHECK(device_gate.allocate(scalar_bytes));
    CHECK(device_beta.allocate(scalar_bytes));
    CHECK(device_out.allocate(v_bytes));
    CHECK(device_state.upload(state.data(), state_bytes));
    CHECK(device_q.upload(q.data(), q_bytes));
    CHECK(device_k.upload(k.data(), q_bytes));
    CHECK(device_v.upload(v.data(), v_bytes));
    CHECK(device_gate.upload(gate.data(), scalar_bytes));
    CHECK(device_beta.upload(beta.data(), scalar_bytes));

    CHECK(instinct::kernel::cuda::gdn_step(
              static_cast<float*>(device_state.data()),
              static_cast<const float*>(device_q.data()),
              static_cast<const float*>(device_k.data()),
              static_cast<const float*>(device_v.data()),
              static_cast<const float*>(device_gate.data()),
              static_cast<const float*>(device_beta.data()), heads, key_heads, key_dim,
              value_dim, static_cast<float*>(device_out.data())) ==
          instinct::kernel::cuda::Status::Ok);

    std::vector<float> actual_state(state.size());
    std::vector<float> actual_out(expected_out.size());
    CHECK(device_state.download(actual_state.data(), state_bytes));
    CHECK(device_out.download(actual_out.data(), v_bytes));
    instinct::test::expect_close(actual_state, expected_state,
                                 (std::string(name) + " state").c_str(), 1e-5, 1e-5);
    instinct::test::expect_close(actual_out, expected_out,
                                 (std::string(name) + " out").c_str(), 1e-5, 1e-5);
}

void check_gdn_step() {
    check_case(2, 2, 4, 8, "cuda gdn_step partial block");
    check_case(6, 2, 4, 8, "cuda gdn_step grouped key heads");
    check_case(2, 2, 2, 512, "cuda gdn_step value_dim cap");
    check_case(2, 2, 8, 100, "cuda gdn_step partial column group");
    check_case(48, 16, 128, 128, "cuda gdn_step 27B shape");

    instinct::test::DeviceBuffer device;
    CHECK(device.allocate(32 * sizeof(float)));
    const float* pointer = static_cast<const float*>(device.data());
    float* state = static_cast<float*>(device.data());
    float* out = static_cast<float*>(device.data());
    using instinct::kernel::cuda::Status;
    auto expect_error = [&](float* s, const float* q, const float* k, const float* v,
                            const float* gate, const float* beta, int heads,
                            int key_heads, int key_dim, int value_dim, float* o) {
        CHECK(instinct::kernel::cuda::gdn_step(s, q, k, v, gate, beta, heads, key_heads,
                                               key_dim, value_dim, o) == Status::Error);
    };
    expect_error(nullptr, pointer, pointer, pointer, pointer, pointer, 1, 1, 4, 8, out);
    expect_error(state, nullptr, pointer, pointer, pointer, pointer, 1, 1, 4, 8, out);
    expect_error(state, pointer, nullptr, pointer, pointer, pointer, 1, 1, 4, 8, out);
    expect_error(state, pointer, pointer, nullptr, pointer, pointer, 1, 1, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, nullptr, pointer, 1, 1, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, nullptr, 1, 1, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 1, 1, 4, 8, nullptr);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 0, 1, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 1, 0, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 3, 2, 4, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 1, 1, 0, 8, out);
    expect_error(state, pointer, pointer, pointer, pointer, pointer, 1, 1, 4, 0, out);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA gdn_step", check_gdn_step); }
