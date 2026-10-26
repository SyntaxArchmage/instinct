#include "cuda_fixture.h"

#include <cstddef>
#include <utility>
#include <vector>

namespace {
void check_device_buffer() {
    instinct::test::DeviceBuffer buffer;
    const std::vector<float> source = {1.0f, -2.0f, 0.5f, 3.25f};
    const std::size_t bytes = source.size() * sizeof(float);
    CHECK(buffer.allocate(bytes));
    CHECK(buffer.upload(source.data(), bytes));
    std::vector<float> actual(source.size());
    CHECK(buffer.download(actual.data(), bytes));
    CHECK(actual == source);

    CHECK(!buffer.allocate(0));
    CHECK(!buffer.upload(nullptr, bytes));
    CHECK(!buffer.download(nullptr, bytes));
    CHECK(!buffer.download(actual.data(), bytes + 1));

    instinct::test::DeviceBuffer moved(std::move(buffer));
    CHECK(moved.download(actual.data(), bytes));
    CHECK(actual == source);
    CHECK(buffer.allocate(bytes));
    CHECK(buffer.upload(source.data(), bytes));

    instinct::test::DeviceBuffer grown;
    CHECK(!grown.reserve(0));
    CHECK(grown.reserve(8 * sizeof(float)));
    CHECK(grown.upload(source.data(), bytes));
    CHECK(grown.reserve(16 * sizeof(float)));
    std::vector<float> grown_values(source.size());
    CHECK(grown.download(grown_values.data(), bytes));
    CHECK(grown_values == source);
    CHECK(grown.reserve(4 * sizeof(float)));
    CHECK(grown.download(grown_values.data(), bytes));
    CHECK(grown_values == source);

    CHECK(grown.zero());
    CHECK(grown.download(grown_values.data(), bytes));
    CHECK(grown_values == std::vector<float>(grown_values.size(), 0.0f));
}
}  // namespace

int main() {
    return instinct::test::run_cuda_test("CUDA device buffer", check_device_buffer);
}
