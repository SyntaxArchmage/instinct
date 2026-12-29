#pragma once

#include "qwen3.8-27b/cuda/model.h"

#include <functional>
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
        for (auto event : events_) if (event) (void)cudaEventDestroy(event);
        if (stream_) (void)cudaStreamDestroy(stream_);
        if (release_) release_();
    }

    bool wait_layer(std::size_t layer) override {
        if (!start() || layer >= events_.size()) return false;
        return completed_ || !events_[layer] ||
               cudaStreamWaitEvent(nullptr, events_[layer], 0) == cudaSuccess;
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
            if (cudaEventCreateWithFlags(&events_[layer], cudaEventDisableTiming) != cudaSuccess) {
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
    std::size_t copies_ = 0;
    bool started_ = false;
    bool completed_ = false;
    bool ok_ = true;
};
}
