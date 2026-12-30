#include "runtime/cuda/pinned_buffer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

namespace instinct::runtime::cuda {
namespace {
constexpr std::size_t kBlockQuantum = std::size_t{1} << 20;  // 1 MiB

// Released blocks keyed by capacity. Intentionally never destroyed: buffers can
// be released during static destruction, and the OS reclaims the memory.
struct Pool {
    std::mutex mutex;
    std::multimap<std::size_t, void*> free;
    std::size_t free_bytes = 0;
    std::size_t limit = 0;
    std::size_t budget = std::numeric_limits<std::size_t>::max();

    std::size_t room(std::size_t live) const {
        return live < budget ? std::min(limit, budget - live) : 0;
    }

    void trim(std::size_t room) {
        while (free_bytes > room) {
            auto largest = std::prev(free.end());
            (void)cudaFreeHost(largest->second);
            free_bytes -= largest->first;
            free.erase(largest);
        }
    }
};

std::atomic<std::size_t> g_live_bytes{0};

Pool& pool() {
    static Pool* instance = new Pool;
    return *instance;
}

std::size_t round_up(std::size_t bytes) {
    return (bytes + kBlockQuantum - 1) / kBlockQuantum * kBlockQuantum;
}
}  // namespace

PinnedBuffer::~PinnedBuffer() { reset(); }

PinnedBuffer::PinnedBuffer(PinnedBuffer&& other) noexcept { *this = std::move(other); }

PinnedBuffer& PinnedBuffer::operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = other.data_;
        bytes_ = other.bytes_;
        capacity_ = other.capacity_;
        pageable_ = other.pageable_;
        other.data_ = nullptr;
        other.bytes_ = 0;
        other.capacity_ = 0;
        other.pageable_ = false;
    }
    return *this;
}

void PinnedBuffer::set_pool_limit(std::size_t bytes) {
    Pool& p = pool();
    const std::lock_guard<std::mutex> lock(p.mutex);
    p.limit = bytes;
    if (!bytes) p.budget = std::numeric_limits<std::size_t>::max();
    p.trim(p.room(g_live_bytes));
}

std::size_t PinnedBuffer::reserve_pool(std::size_t block_bytes, std::size_t count,
                                       std::size_t budget) {
    const std::size_t capacity = round_up(block_bytes);
    if (capacity < block_bytes || capacity == 0) return 0;
    Pool& p = pool();
    const std::lock_guard<std::mutex> lock(p.mutex);
    p.limit = p.budget = budget;
    const std::size_t room = p.room(g_live_bytes);
    p.trim(room);
    std::size_t added = 0;
    while (added < count && capacity <= room - p.free_bytes) {
        const auto it = p.free.emplace(capacity, nullptr);
        if (cudaMallocHost(&it->second, capacity) != cudaSuccess) {
            p.free.erase(it);
            (void)cudaGetLastError();
            break;
        }
        p.free_bytes += capacity;
        ++added;
    }
    return added;
}

std::size_t PinnedBuffer::pool_free_bytes() {
    Pool& p = pool();
    const std::lock_guard<std::mutex> lock(p.mutex);
    return p.free_bytes;
}

std::size_t PinnedBuffer::live_bytes() { return g_live_bytes; }

bool PinnedBuffer::allocate(std::size_t bytes) {
    reset();
    const std::size_t capacity = round_up(bytes);
    if (bytes == 0 || capacity < bytes) return false;
    {
        // Smallest free block that fits without wasting more than a quarter.
        Pool& p = pool();
        const std::lock_guard<std::mutex> lock(p.mutex);
        const auto it = p.free.lower_bound(bytes);
        if (it != p.free.end() && it->first <= bytes + bytes / 4 + kBlockQuantum) {
            data_ = it->second;
            capacity_ = it->first;
            bytes_ = bytes;
            p.free_bytes -= it->first;
            p.free.erase(it);
            g_live_bytes += capacity_;
            return true;
        }
        // A reserve's budget includes an image while it is being staged.
        // Offload can fail and let the cache evict instead of exceeding it.
        const std::size_t live = g_live_bytes.load();
        if (live > p.budget || capacity > p.budget - live) return false;
        // Trade idle blocks of another size for this miss.
        g_live_bytes += capacity;
        p.trim(p.room(live + capacity));
    }
    void* pointer = nullptr;
    if (cudaMallocHost(&pointer, capacity) != cudaSuccess) {
        g_live_bytes -= capacity;
        return false;
    }
    data_ = pointer;
    bytes_ = bytes;
    capacity_ = capacity;
    return true;
}

bool PinnedBuffer::allocate_pageable(std::size_t bytes) {
    reset();
    if (bytes == 0) return false;
    void* pointer = std::malloc(bytes);
    if (!pointer) return false;
    data_ = pointer;
    bytes_ = capacity_ = bytes;
    pageable_ = true;
    g_live_bytes += capacity_;
    return true;
}

void PinnedBuffer::reset() {
    if (data_ != nullptr) {
        if (pageable_) {
            g_live_bytes -= capacity_;
            std::free(data_);
            data_ = nullptr;
            bytes_ = capacity_ = 0;
            pageable_ = false;
            return;
        }
        Pool& p = pool();
        {
            const std::lock_guard<std::mutex> lock(p.mutex);
            const std::size_t live = g_live_bytes.load() - capacity_;
            if (p.free_bytes + capacity_ <= p.room(live)) {
                p.free.emplace(capacity_, data_);
                p.free_bytes += capacity_;
            } else {
                // Keep the allocation charged until its release completes;
                // another thread must not allocate that room prematurely.
                (void)cudaFreeHost(data_);
            }
            g_live_bytes -= capacity_;
        }
    }
    data_ = nullptr;
    bytes_ = 0;
    capacity_ = 0;
}
}  // namespace instinct::runtime::cuda
