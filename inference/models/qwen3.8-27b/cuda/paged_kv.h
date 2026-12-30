#pragma once

#include "qwen3.8-27b/config.h"
#include "qwen3.8-27b/error.h"
#include "qwen3.8-27b/full_attention.h"
#include "qwen3.8-27b/kv_geometry.h"
#include "qwen3.8-27b/weights.h"

#include "kernel/cuda/paged_kv_type.h"

#include "runtime/cuda/device_buffer.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace instinct::models::qwen38::cuda {
// Device paged KV pool for the main full-attention layers: one K and V slab
// per full-attention layer, each [blocks, block_tokens, kv_dim] PagedKv. All layers
// share the logical block ids (and therefore the same device block_table);
// GDN layers have no slab. Pool sizing is the caller's KvBudget.
struct DevicePagedKvPool {
    struct Layer {
        runtime::cuda::DeviceBuffer k;
        runtime::cuda::DeviceBuffer v;
    };

    int block_tokens = 0;
    int blocks = 0;
    int kv_dim = 0;
    // Indexed by main layer index; GDN layers carry empty buffers.
    std::vector<Layer> layers;

    // `blocks` is the caller's KvBudget block count; values outside int range
    // are rejected instead of narrowing silently.
    static std::optional<DevicePagedKvPool> allocate(const Config& config,
                                                     int block_tokens,
                                                     std::int64_t blocks_in,
                                                     std::string* error = nullptr) {
        if (block_tokens <= 0 || blocks_in <= 0 || blocks_in > 0x7fffffffLL) {
            return detail::reject(error, "invalid paged KV pool geometry");
        }
        const auto geometry = kv_geometry(config, error);
        if (!geometry) return std::nullopt;
        const auto shape = attention_geometry(config, error);
        if (!shape) return std::nullopt;
        const std::uint32_t main_layers = main_layer_count(config);
        DevicePagedKvPool pool;
        pool.block_tokens = block_tokens;
        pool.blocks = static_cast<int>(blocks_in);
        pool.kv_dim = shape->kv_dim;
        pool.layers.resize(main_layers);
        const std::size_t bytes = pool.layer_bytes();
        std::size_t allocated = 0;
        for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
            if (!is_full_attention_layer(config, layer)) continue;
            if (!pool.layers[layer].k.allocate(bytes) ||
                !pool.layers[layer].v.allocate(bytes)) {
                return detail::reject(error, "cannot allocate paged KV pool");
            }
            ++allocated;
        }
        if (allocated != geometry->full_attention_layers) {
            return detail::reject(error, "paged KV pool layer count mismatch");
        }
        return pool;
    }

    // Size of one block across all layers, K then V, as `copy_block` lays it
    // out in host memory.
    std::size_t block_bytes() const {
        std::size_t slabs = 0;
        for (const Layer& layer : layers) slabs += layer.k.size() != 0 ? 2 : 0;
        return slabs * block_slab_bytes();
    }
    // Enqueues the copy of physical block `block` to or from `host` on the
    // default stream; the caller synchronizes.
    bool copy_block(int block, void* host, bool to_host) const {
        if (block < 0 || block >= blocks) return false;
        const std::size_t bytes = block_slab_bytes();
        char* at = static_cast<char*>(host);
        for (const Layer& layer : layers) {
            if (layer.k.size() == 0) continue;
            for (const runtime::cuda::DeviceBuffer* slab : {&layer.k, &layer.v}) {
                char* device = static_cast<char*>(const_cast<void*>(slab->data())) +
                               static_cast<std::size_t>(block) * bytes;
                if (cudaMemcpyAsync(to_host ? at : device, to_host ? device : at, bytes,
                                    to_host ? cudaMemcpyDeviceToHost
                                            : cudaMemcpyHostToDevice,
                                    nullptr) != cudaSuccess) {
                    return false;
                }
                at += bytes;
            }
        }
        return true;
    }
    bool copy_extent(int first, int count, void* host, int host_blocks,
                     int host_start, bool to_host) const {
        if (first < 0 || count <= 0 || first > blocks - count || host == nullptr ||
            host_start < 0 || host_start > host_blocks - count) return false;
        const std::size_t slab_bytes = block_slab_bytes();
        const std::size_t bytes = static_cast<std::size_t>(count) * slab_bytes;
        std::size_t slab_index = 0;
        for (const Layer& layer : layers) {
            if (layer.k.size() == 0) continue;
            for (const runtime::cuda::DeviceBuffer* slab : {&layer.k, &layer.v}) {
                char* device = static_cast<char*>(const_cast<void*>(slab->data())) +
                               static_cast<std::size_t>(first) * slab_bytes;
                char* at = static_cast<char*>(host) +
                           (slab_index * host_blocks + host_start) * slab_bytes;
                if (cudaMemcpyAsync(to_host ? at : device, to_host ? device : at, bytes,
                                    to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice,
                                    nullptr) != cudaSuccess) return false;
                ++slab_index;
            }
        }
        return true;
    }
    bool has_layer(std::uint32_t layer) const {
        return layer < layers.size() && layers[layer].k.size() != 0;
    }
    instinct::kernel::cuda::PagedKv* k(std::uint32_t layer) {
        return layer < layers.size() ? static_cast<instinct::kernel::cuda::PagedKv*>(layers[layer].k.data())
                                     : nullptr;
    }
    const instinct::kernel::cuda::PagedKv* k(std::uint32_t layer) const {
        return layer < layers.size()
                   ? static_cast<const instinct::kernel::cuda::PagedKv*>(layers[layer].k.data())
                   : nullptr;
    }
    instinct::kernel::cuda::PagedKv* v(std::uint32_t layer) {
        return layer < layers.size() ? static_cast<instinct::kernel::cuda::PagedKv*>(layers[layer].v.data())
                                     : nullptr;
    }
    const instinct::kernel::cuda::PagedKv* v(std::uint32_t layer) const {
        return layer < layers.size()
                   ? static_cast<const instinct::kernel::cuda::PagedKv*>(layers[layer].v.data())
                   : nullptr;
    }
    std::size_t block_slab_bytes() const {
        return static_cast<std::size_t>(block_tokens) * kv_dim * sizeof(instinct::kernel::cuda::PagedKv);
    }
    std::size_t layer_bytes() const {
        return static_cast<std::size_t>(blocks) * block_tokens * kv_dim *
               sizeof(instinct::kernel::cuda::PagedKv);
    }
    std::size_t total_bytes() const {
        std::size_t total = 0;
        for (const Layer& layer : layers) total += layer.k.size() + layer.v.size();
        return total;
    }
};
}  // namespace instinct::models::qwen38::cuda
