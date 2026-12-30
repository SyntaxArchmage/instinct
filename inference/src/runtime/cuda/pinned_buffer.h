#pragma once

#include <cstddef>

namespace instinct::runtime::cuda {
// Owning host buffer, page-locked by default. Pinned copies to a DeviceBuffer run at
// the PCIe line rate (about 57 GB/s here), against about 20 GB/s for pageable
// memory, which is what makes parking an idle session's state in host memory
// far cheaper than prefilling it again. Move-only.
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    ~PinnedBuffer();

    PinnedBuffer(PinnedBuffer&& other) noexcept;
    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    // Replaces the allocation with `bytes` of page-locked memory; false on
    // failure, leaving the buffer empty. Pinning is slow (about 1.9 GB/s, so
    // 160 ms for 290 MiB), so a released block goes to a process-wide free list
    // and a later request of about its size reuses it instead of pinning again.
    bool allocate(std::size_t bytes);
    bool allocate_pageable(std::size_t bytes);
    bool pageable() const { return pageable_; }

    // Bytes of released blocks the free list may keep. The default 0 frees every
    // block on release and clears any reserve budget.
    static void set_pool_limit(std::size_t bytes);
    // Before serving, populate the free list with whole blocks. The budget
    // includes live buffers, retained blocks and transient staging; a fresh
    // allocation that cannot fit fails. Returns the number added, including
    // partial success.
    static std::size_t reserve_pool(std::size_t block_bytes, std::size_t count,
                                    std::size_t budget);
    static std::size_t pool_free_bytes();
    // Bytes of host allocations buffers currently hold, free list excluded.
    static std::size_t live_bytes();
    void* data() { return data_; }
    const void* data() const { return data_; }
    std::size_t size() const { return bytes_; }

private:
    void reset();

    void* data_ = nullptr;
    std::size_t bytes_ = 0;     // requested size
    std::size_t capacity_ = 0;  // block size, at least bytes_
    bool pageable_ = false;
};
}  // namespace instinct::runtime::cuda
