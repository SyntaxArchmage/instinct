#include "runtime/cuda/pinned_buffer.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>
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
    // Shrinking the limit releases the largest blocks first.
    while (p.free_bytes > p.limit && !p.free.empty()) {
        auto largest = std::prev(p.free.end());
        (void)cudaFreeHost(largest->second);
        p.free_bytes -= largest->first;
        p.free.erase(largest);
    }
}

std::size_t PinnedBuffer::pool_free_bytes() {
    Pool& p = pool();
    const std::lock_guard<std::mutex> lock(p.mutex);
    return p.free_bytes;
}

std::size_t PinnedBuffer::live_bytes() { return g_live_bytes; }

bool PinnedBuffer::allocate(std::size_t bytes) {
    reset();
    if (bytes == 0) return false;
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
    }
    const std::size_t capacity = round_up(bytes);
    void* pointer = nullptr;
    if (cudaMallocHost(&pointer, capacity) != cudaSuccess) return false;
    data_ = pointer;
    bytes_ = bytes;
    capacity_ = capacity;
    g_live_bytes += capacity_;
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
        g_live_bytes -= capacity_;
        if (pageable_) {
            std::free(data_);
            data_ = nullptr;
            bytes_ = capacity_ = 0;
            pageable_ = false;
            return;
        }
        Pool& p = pool();
        bool kept = false;
        {
            const std::lock_guard<std::mutex> lock(p.mutex);
            if (p.free_bytes + capacity_ <= p.limit) {
                p.free.emplace(capacity_, data_);
                p.free_bytes += capacity_;
                kept = true;
            }
        }
        if (!kept) (void)cudaFreeHost(data_);
    }
    data_ = nullptr;
    bytes_ = 0;
    capacity_ = 0;
}
}  // namespace instinct::runtime::cuda
