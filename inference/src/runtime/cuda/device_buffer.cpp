#include "runtime/cuda/device_buffer.h"

#include <cuda_runtime.h>

#include <utility>
#include <vector>

namespace instinct::runtime::cuda {
namespace {
struct RetiredBuffers {
    int scope_depth = 0;
    std::vector<void*> pointers;
};

RetiredBuffers& retired_buffers() {
    thread_local RetiredBuffers state;
    return state;
}

// Stream-ordered allocations through the CUDA memory pool keep the legacy
// default stream's ordering while letting the host return immediately, so a
// session's buffers are pooled and reused instead of churning the driver
// allocator synchronously. Devices without memory pools keep cudaMalloc/cudaFree.
bool memory_pools_supported() {
    static const bool supported = [] {
        int device = 0;
        int value = 0;
        return cudaGetDevice(&device) == cudaSuccess &&
               cudaDeviceGetAttribute(&value, cudaDevAttrMemoryPoolsSupported,
                                      device) == cudaSuccess &&
               value != 0;
    }();
    return supported;
}

void free_buffer(void* pointer) {
    if (memory_pools_supported()) {
        (void)cudaFreeAsync(pointer, nullptr);
    } else {
        (void)cudaFree(pointer);
    }
}
}  // namespace

void flush_deferred_frees() {
    RetiredBuffers& state = retired_buffers();
    for (void* pointer : state.pointers) free_buffer(pointer);
    state.pointers.clear();
}

DeferredFreeScope::DeferredFreeScope() { ++retired_buffers().scope_depth; }

DeferredFreeScope::~DeferredFreeScope() {
    RetiredBuffers& state = retired_buffers();
    if (--state.scope_depth == 0) flush_deferred_frees();
}

DeviceBuffer::~DeviceBuffer() { reset(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept { *this = std::move(other); }

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
}

bool DeviceBuffer::allocate(std::size_t bytes) {
    if (bytes == 0) return false;
    reset();
    const cudaError_t status = memory_pools_supported()
                                   ? cudaMallocAsync(&data_, bytes, nullptr)
                                   : cudaMalloc(&data_, bytes);
    if (status != cudaSuccess) {
        data_ = nullptr;
        return false;
    }
    bytes_ = bytes;
    return true;
}

bool DeviceBuffer::reserve(std::size_t bytes) {
    if (bytes == 0) return false;
    if (bytes <= bytes_) return true;
    DeviceBuffer next;
    if (!next.allocate(bytes)) return false;
    if (data_ != nullptr && bytes_ > 0 &&
        cudaMemcpy(next.data_, data_, bytes_, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        return false;
    }
    if (data_ != nullptr && retired_buffers().scope_depth > 0) {
        // Keep the old pacing until the forward's stream sync; clearing data_
        // here makes the move assignment below skip its cudaFree.
        retired_buffers().pointers.push_back(data_);
        data_ = nullptr;
    }
    *this = std::move(next);
    return true;
}

bool DeviceBuffer::copy_from(const DeviceBuffer& source) {
    return copy_prefix_from(source, source.bytes_);
}

bool DeviceBuffer::copy_prefix_from(const DeviceBuffer& source, std::size_t bytes) {
    return copy_range_from(source, 0, bytes);
}

bool DeviceBuffer::copy_range_from(const DeviceBuffer& source,
                                   std::size_t source_offset, std::size_t bytes) {
    if (source.data_ == nullptr || bytes == 0 || source_offset > source.bytes_ ||
        bytes > source.bytes_ - source_offset) {
        return false;
    }
    if (!reserve(bytes)) return false;
    const auto* source_begin =
        static_cast<const unsigned char*>(source.data_) + source_offset;
    if (static_cast<const void*>(source_begin) == data_) return true;
    return cudaMemcpy(data_, source_begin, bytes, cudaMemcpyDeviceToDevice) ==
           cudaSuccess;
}

bool DeviceBuffer::zero() {
    if (data_ == nullptr || bytes_ == 0) return false;
    return cudaMemset(data_, 0, bytes_) == cudaSuccess;
}

namespace {
// Copy on the legacy default stream. `async` enqueues it instead of draining.
bool copy_on_legacy_stream(void* destination, const void* source, std::size_t bytes,
                           cudaMemcpyKind kind, bool async) {
    return (async ? cudaMemcpyAsync(destination, source, bytes, kind, nullptr)
                  : cudaMemcpy(destination, source, bytes, kind)) == cudaSuccess;
}
}  // namespace

bool DeviceBuffer::upload(const void* source, std::size_t bytes, bool async) {
    if (!range_ok(source, bytes)) return false;
    return copy_on_legacy_stream(data_, source, bytes, cudaMemcpyHostToDevice, async);
}

bool DeviceBuffer::download(void* destination, std::size_t bytes, bool async) const {
    if (!range_ok(destination, bytes)) return false;
    return copy_on_legacy_stream(destination, data_, bytes, cudaMemcpyDeviceToHost,
                                 async);
}

bool DeviceBuffer::range_ok(const void* pointer, std::size_t bytes) const {
    return pointer != nullptr && data_ != nullptr && bytes != 0 && bytes <= bytes_;
}

void DeviceBuffer::reset() {
    if (data_ != nullptr) {
        free_buffer(data_);
        data_ = nullptr;
    }
    bytes_ = 0;
}
}  // namespace instinct::runtime::cuda
