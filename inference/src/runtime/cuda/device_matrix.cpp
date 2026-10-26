#include "runtime/cuda/device_matrix.h"

#include "kernel/quant.h"

#include <cstddef>
#include <cstdint>
#include <utility>

namespace instinct::runtime::cuda {
DeviceMatrix::DeviceMatrix(DeviceMatrix&& other) noexcept { *this = std::move(other); }

DeviceMatrix& DeviceMatrix::operator=(DeviceMatrix&& other) noexcept {
    if (this != &other) {
        buffer_ = std::move(other.buffer_);
        type_ = std::exchange(other.type_, -1);
        out_dim_ = std::exchange(other.out_dim_, 0);
        in_dim_ = std::exchange(other.in_dim_, 0);
    }
    return *this;
}

bool DeviceMatrix::supports(std::int32_t type, int in_dim) {
    return in_dim > 0 &&
           kernel::quant_row_bytes(type, static_cast<std::size_t>(in_dim)) != 0;
}

bool DeviceMatrix::upload(const void* source, std::int32_t type, int out_dim, int in_dim) {
    if (source == nullptr || out_dim <= 0 || !supports(type, in_dim)) return false;
    const std::size_t row_bytes =
        kernel::quant_row_bytes(type, static_cast<std::size_t>(in_dim));
    const std::size_t bytes = static_cast<std::size_t>(out_dim) * row_bytes;

    DeviceBuffer next;
    if (!next.allocate(bytes) || !next.upload(source, bytes)) return false;
    buffer_ = std::move(next);
    type_ = type;
    out_dim_ = out_dim;
    in_dim_ = in_dim;
    return true;
}
}  // namespace instinct::runtime::cuda
