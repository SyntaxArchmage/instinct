#include "cuda_fixture.h"
#include "gguf_fixture.h"
#include "runtime/cuda/device_matrix.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace {
void check_device_matrix() {
    using instinct::kernel::kTypeF32;
    using instinct::kernel::kTypeQ4_0;
    using instinct::runtime::cuda::DeviceMatrix;

    DeviceMatrix matrix;
    CHECK(matrix.data() == nullptr && matrix.bytes() == 0 && matrix.type() == -1);
    CHECK(DeviceMatrix::supports(kTypeQ4_0, 64));
    CHECK(!DeviceMatrix::supports(kTypeQ4_0, 63));
    CHECK(!DeviceMatrix::supports(1, 32));
    CHECK(DeviceMatrix::supports(kTypeF32, 5));

    const instinct::test::Bytes q4 = instinct::test::q4_0_data(128);
    CHECK(matrix.upload(q4.data(), kTypeQ4_0, 2, 64));
    CHECK(matrix.type() == kTypeQ4_0);
    CHECK(matrix.out_dim() == 2 && matrix.in_dim() == 64);
    CHECK(matrix.bytes() == q4.size());

    std::vector<std::uint8_t> actual(q4.size());
    instinct::test::check_cuda(
        cudaMemcpy(actual.data(), matrix.data(), q4.size(), cudaMemcpyDeviceToHost),
        "device matrix readback");
    CHECK(actual == q4);

    // Invalid uploads leave the current contents untouched.
    CHECK(!matrix.upload(nullptr, kTypeQ4_0, 2, 64));
    CHECK(!matrix.upload(q4.data(), 1, 2, 64));
    CHECK(!matrix.upload(q4.data(), kTypeQ4_0, 0, 64));
    CHECK(!matrix.upload(q4.data(), kTypeQ4_0, 2, 63));
    CHECK(matrix.type() == kTypeQ4_0 && matrix.out_dim() == 2 && matrix.in_dim() == 64);
    CHECK(matrix.bytes() == q4.size());

    const instinct::test::Bytes f32 = instinct::test::f32_data(3 * 32, 7, 3);
    CHECK(matrix.upload(f32.data(), kTypeF32, 3, 32));
    CHECK(matrix.type() == kTypeF32 && matrix.out_dim() == 3 && matrix.in_dim() == 32);
    CHECK(matrix.bytes() == f32.size());

    DeviceMatrix moved(std::move(matrix));
    CHECK(moved.data() != nullptr && moved.bytes() == f32.size());
    CHECK(matrix.data() == nullptr && matrix.bytes() == 0 && matrix.type() == -1);
    CHECK(matrix.upload(q4.data(), kTypeQ4_0, 2, 64));

    DeviceMatrix assigned;
    assigned = std::move(moved);
    CHECK(assigned.bytes() == f32.size());
    CHECK(moved.data() == nullptr && moved.bytes() == 0);
}
}  // namespace

int main() { return instinct::test::run_cuda_test("CUDA device matrix", check_device_matrix); }
