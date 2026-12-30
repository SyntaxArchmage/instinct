#pragma once

#include "qwen3.8-27b/cuda/model.h"

#include <cstdio>
#include <functional>
#include <limits>
#include <utility>

namespace instinct::models::qwen38::cuda {
class LayerHostReload final : public DevicePagedReload {
public:
    LayerHostReload(const DevicePagedKvPool* pool,
                    std::vector<std::shared_ptr<const HostKvBlock>> blocks,
                    std::vector<int> ids, std::function<void()> release = {})
        : pool_(pool), blocks_(std::move(blocks)), ids_(std::move(ids)),
          release_(std::move(release)) {}

    ~LayerHostReload() override {
        if (stream_) (void)cudaStreamSynchronize(stream_);
        if (profile_ && origin_) {
            float first_ms = -1, total_ms = -1;
            for (auto event : events_) {
                if (!event) continue;
                float elapsed = -1;
                if (cudaEventElapsedTime(&elapsed, origin_, event) != cudaSuccess) continue;
                if (first_ms < 0) first_ms = elapsed;
                total_ms = elapsed;
            }
            std::fprintf(stderr, "KV reload profile: blocks=%zu copies=%zu first_ready_ms=%.6f total_ready_ms=%.6f ok=%d\n",
                         blocks_.size(), copies_, first_ms, total_ms, ok_ ? 1 : 0);
#ifdef INSTINCT_RELOAD_TIMING
            float first_wait_ms = -1, total_wait_ms = 0;
            float first_copy_offset_ms = std::numeric_limits<float>::quiet_NaN();
            int measured_layers = 0;
            for (std::size_t layer = 0; layer < wait_begin_.size(); ++layer) {
                if (!wait_begin_[layer] || !wait_end_[layer]) continue;
                float elapsed = -1;
                if (cudaEventElapsedTime(&elapsed, wait_begin_[layer], wait_end_[layer]) != cudaSuccess) continue;
                if (first_wait_ms < 0) {
                    first_wait_ms = elapsed;
                    (void)cudaEventElapsedTime(&first_copy_offset_ms, wait_begin_[layer], origin_);
                }
                total_wait_ms += elapsed;
                ++measured_layers;
            }
            std::fprintf(stderr, "KV wait profile: layers=%d first_wait_ms=%.6f total_wait_ms=%.6f first_copy_offset_ms=%.6f\n",
                         measured_layers, first_wait_ms, total_wait_ms, first_copy_offset_ms);
#endif
        }
#ifdef INSTINCT_RELOAD_TIMING
        for (auto event : wait_begin_) if (event) (void)cudaEventDestroy(event);
        for (auto event : wait_end_) if (event) (void)cudaEventDestroy(event);
#endif
        for (auto event : events_) if (event) (void)cudaEventDestroy(event);
        if (profile_ && origin_) (void)cudaEventDestroy(origin_);
        if (stream_) (void)cudaStreamDestroy(stream_);
        if (release_) release_();
    }

    bool wait_layer(std::size_t layer) override {
#ifdef INSTINCT_RELOAD_TIMING
        bool record_wait = false;
        if (!completed_ && pool_ && layer < pool_->layers.size() && pool_->has_layer(layer)) {
            if (wait_begin_.empty()) {
                wait_begin_.resize(pool_->layers.size(), nullptr);
                wait_end_.resize(pool_->layers.size(), nullptr);
            }
            record_wait = !wait_begin_[layer];
            if (record_wait && (cudaEventCreate(&wait_begin_[layer]) != cudaSuccess ||
                                cudaEventCreate(&wait_end_[layer]) != cudaSuccess ||
                                cudaEventRecord(wait_begin_[layer], nullptr) != cudaSuccess)) return ok_ = false;
        }
        if (!start() || layer >= events_.size()) return false;
        if (completed_ || !events_[layer]) return true;
        if (cudaStreamWaitEvent(nullptr, events_[layer], 0) != cudaSuccess) return ok_ = false;
        if (record_wait && cudaEventRecord(wait_end_[layer], nullptr) != cudaSuccess) return ok_ = false;
        return true;
#else
        if (!start() || layer >= events_.size()) return false;
        return completed_ || !events_[layer] ||
               cudaStreamWaitEvent(nullptr, events_[layer], 0) == cudaSuccess;
#endif
    }

    bool finish() override {
        if (!start()) return false;
        if (!completed_) {
            ok_ = cudaStreamSynchronize(stream_) == cudaSuccess;
            completed_ = ok_;
        }
        return ok_;
    }

    std::size_t copies() const { return copies_; }

private:
    bool start() {
        if (started_) return ok_;
        started_ = true;
        if (!pool_ || blocks_.size() != ids_.size() ||
            cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            return ok_ = false;
        }
        if (profile_ && (cudaEventCreate(&origin_) != cudaSuccess ||
                         cudaEventRecord(origin_, stream_) != cudaSuccess)) return ok_ = false;
        const std::size_t bytes = pool_->block_slab_bytes();
        for (std::size_t index = 0; index < blocks_.size(); ++index) {
            const auto& block = blocks_[index];
            if (!block || ids_[index] < 0 || ids_[index] >= pool_->blocks) return ok_ = false;
            if (block->extent) {
                if (block->extent_blocks <= 0 || block->extent_index < 0 ||
                    block->extent_index >= block->extent_blocks || block->slab_bytes != bytes ||
                    block->extent->size() != static_cast<std::size_t>(block->extent_blocks) *
                                             pool_->block_bytes()) return ok_ = false;
            } else if (block->rows.size() != pool_->block_bytes()) {
                return ok_ = false;
            }
        }
        events_.resize(pool_->layers.size(), nullptr);
        std::size_t slab_index = 0;
        for (std::size_t layer = 0; layer < pool_->layers.size(); ++layer) {
            if (!pool_->has_layer(layer)) continue;
            if (cudaEventCreateWithFlags(&events_[layer], profile_ ? cudaEventDefault : cudaEventDisableTiming) != cudaSuccess) {
                return ok_ = false;
            }
            for (const auto* slab : {&pool_->layers[layer].k, &pool_->layers[layer].v}) {
                for (std::size_t start = 0; start < blocks_.size();) {
                    const auto& block = blocks_[start];
                    std::size_t end = start + 1;
                    if (block->extent) {
                        while (end < blocks_.size() && blocks_[end]->extent == block->extent &&
                               blocks_[end]->extent_index == block->extent_index +
                                                             static_cast<int>(end - start) &&
                               ids_[end] == ids_[end - 1] + 1) ++end;
                    }
                    const char* host = block->extent
                        ? block->slab_data(static_cast<int>(slab_index))
                        : static_cast<const char*>(block->rows.data()) + slab_index * bytes;
                    char* device = static_cast<char*>(const_cast<void*>(slab->data())) +
                                   static_cast<std::size_t>(ids_[start]) * bytes;
                    if (cudaMemcpyAsync(device, host, (end - start) * bytes,
                                        cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                        return ok_ = false;
                    }
                    ++copies_;
                    start = end;
                }
                ++slab_index;
            }
            if (cudaEventRecord(events_[layer], stream_) != cudaSuccess) return ok_ = false;
        }
        return true;
    }

    const DevicePagedKvPool* pool_;
    std::vector<std::shared_ptr<const HostKvBlock>> blocks_;
    std::vector<int> ids_;
    std::function<void()> release_;
    cudaStream_t stream_ = nullptr;
    std::vector<cudaEvent_t> events_;
#ifdef INSTINCT_RELOAD_TIMING
    std::vector<cudaEvent_t> wait_begin_, wait_end_;
#endif
    std::size_t copies_ = 0;
    cudaEvent_t origin_ = nullptr;
#ifdef INSTINCT_RELOAD_TIMING
    static constexpr bool profile_ = true;
#else
    static constexpr bool profile_ = false;
#endif
    bool started_ = false;
    bool completed_ = false;
    bool ok_ = true;
};
}
