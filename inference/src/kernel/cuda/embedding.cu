#include "embedding.h"

#include "launch.cuh"
#include "quant_units.cuh"
#include "reduction.cuh"

#include <cstddef>
#include <cstdint>

namespace instinct::kernel::cuda {
namespace {
template <typename Unit>
__global__ void embedding_kernel(const std::uint8_t* __restrict__ table,
                                 const std::int32_t* __restrict__ tokens,
                                 int units_per_row, int total_units, int hidden,
                                 float* __restrict__ out) {
    chain_wait();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long unit_index =
        static_cast<long long>(blockIdx.x) * kMaxWarps + warp;
    if (unit_index >= total_units) return;
    const int index = static_cast<int>(unit_index);
    const int row = index / units_per_row;
    const int column = index % units_per_row;
    const std::int32_t token = tokens[row];  // caller guarantees the range
    const std::uint8_t* source =
        table + static_cast<std::size_t>(token) * units_per_row * Unit::kBytes +
        static_cast<std::size_t>(column) * Unit::kBytes;
    float* destination = out + static_cast<std::size_t>(row) * hidden +
                         static_cast<std::size_t>(column) * Unit::kSize;
#pragma unroll
    for (int group = 0; group < Unit::kSize / 32; ++group) {
        destination[group * 32 + lane] = Unit::warp_value(source, lane, group);
    }
    chain_trigger();
}

// F32 tables have no quant unit constraint; copy the row directly.
__global__ void embedding_f32_kernel(const float* __restrict__ table,
                                     const std::int32_t* __restrict__ tokens,
                                     int hidden, float* __restrict__ out) {
    chain_wait();
    const int row = static_cast<int>(blockIdx.x);
    const std::int32_t token = tokens[row];  // caller guarantees the range
    const float* source = table + static_cast<std::size_t>(token) * hidden;
    float* destination = out + static_cast<std::size_t>(row) * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) destination[i] = source[i];
    chain_trigger();
}

template <typename Unit>
Status launch_embedding(const void* table, const std::int32_t* tokens, int count,
                        int hidden, float* out) {
    if (hidden % Unit::kSize != 0) return Status::Error;
    const int units_per_row = hidden / Unit::kSize;
    const long long total = static_cast<long long>(count) * units_per_row;
    if (total > 0x7fffffffLL) return Status::Error;
    const int blocks = static_cast<int>((total + kMaxWarps - 1) / kMaxWarps);
    launch_chain(true, dim3(kMaxBlockThreads), embedding_kernel<Unit>,
                 dim3(blocks), static_cast<const std::uint8_t*>(table), tokens,
                 units_per_row, static_cast<int>(total), hidden, out);
    return finish_launch();
}
}  // namespace

Status embedding_lookup(const void* table, std::int32_t type,
                        const std::int32_t* tokens, int count, int hidden, float* out) {
    if (table == nullptr || tokens == nullptr || out == nullptr || count <= 0 ||
        hidden <= 0) {
        return Status::Error;
    }
    switch (type) {
        case kTypeF32:
            launch_chain(true, dim3(warp_threads(hidden)), embedding_f32_kernel,
                         dim3(count), static_cast<const float*>(table), tokens,
                         hidden, out);
            return finish_launch();
        case kTypeQ4_0:
            return launch_embedding<Q4_0Block>(table, tokens, count, hidden, out);
        case kTypeQ4_1:
            return launch_embedding<Q4_1Block>(table, tokens, count, hidden, out);
        case kTypeQ8_0:
            return launch_embedding<Q8_0Block>(table, tokens, count, hidden, out);
        case kTypeQ5_K:
            return launch_embedding<Q5_KBlock>(table, tokens, count, hidden, out);
        case kTypeQ6_K:
            return launch_embedding<Q6_KBlock>(table, tokens, count, hidden, out);
        default:
            return Status::Unsupported;
    }
}
}  // namespace instinct::kernel::cuda
