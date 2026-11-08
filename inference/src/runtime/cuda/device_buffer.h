#pragma once

#include <cstddef>

namespace instinct::runtime::cuda {
// Owning device buffer on the legacy default stream: upload() drains the
// stream, upload(..., async=true) enqueues (the source must outlive the copy). Internal until the
// allocator/stream design is decided; kernels only receive raw device pointers.
// Move-only; copies use the legacy default stream.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    ~DeviceBuffer();

    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    bool allocate(std::size_t bytes);
    // Grows to at least `bytes`, preserving the current contents. A request
    // that already fits is a no-op.
    bool reserve(std::size_t bytes);
    // Zero-fills the whole allocation.
    bool zero();
    // Copies the source buffer's contents (device-to-device), growing to its
    // size. Both buffers must live on the same device.
    bool copy_from(const DeviceBuffer& source);
    // Copies the first `bytes` of the source, growing to at least that size.
    bool copy_prefix_from(const DeviceBuffer& source, std::size_t bytes);
    // Copies `bytes` starting at `source_offset`, growing the target to at
    // least `bytes`.
    bool copy_range_from(const DeviceBuffer& source, std::size_t source_offset,
                         std::size_t bytes);
    // Host-to-device copy on the legacy default stream. `async` enqueues it
    // instead of draining the stream; the source must then stay valid until
    // the stream reaches the copy.
    bool upload(const void* source, std::size_t bytes, bool async = false);
    bool download(void* destination, std::size_t bytes) const;
    void* data() { return data_; }
    const void* data() const { return data_; }
    std::size_t size() const { return bytes_; }

private:
    bool range_ok(const void* pointer, std::size_t bytes) const;
    void reset();

    void* data_ = nullptr;
    std::size_t bytes_ = 0;
};
}  // namespace instinct::runtime::cuda
