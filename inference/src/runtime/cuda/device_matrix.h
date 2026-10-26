#pragma once

#include "runtime/cuda/device_buffer.h"

#include <cstddef>
#include <cstdint>

namespace instinct::runtime::cuda {
// Owning device copy of a row-major [out_dim, in_dim] matrix with a GGML type.
// Move-only; uploads are synchronous on the legacy default stream. The
// descriptor carries type and shape so a device kernel can validate a call
// without the original mapping.
class DeviceMatrix {
public:
    DeviceMatrix() = default;

    DeviceMatrix(DeviceMatrix&& other) noexcept;
    DeviceMatrix& operator=(DeviceMatrix&& other) noexcept;
    DeviceMatrix(const DeviceMatrix&) = delete;
    DeviceMatrix& operator=(const DeviceMatrix&) = delete;

    // Row-layout capability only; kernel-side shape constraints are separate.
    static bool supports(std::int32_t type, int in_dim);

    // Allocates a fresh device buffer and replaces the current contents on
    // success; leaves them untouched on failure. `source` holds
    // out_dim * (in_dim / block) * block_bytes.
    bool upload(const void* source, std::int32_t type, int out_dim, int in_dim);

    const void* data() const { return buffer_.data(); }
    std::int32_t type() const { return type_; }
    int out_dim() const { return out_dim_; }
    int in_dim() const { return in_dim_; }
    std::size_t bytes() const { return buffer_.size(); }

private:
    DeviceBuffer buffer_;
    std::int32_t type_ = -1;
    int out_dim_ = 0;
    int in_dim_ = 0;
};
}  // namespace instinct::runtime::cuda
