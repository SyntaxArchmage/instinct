#pragma once

#include "runtime/kv_cache_config.h"

#include <cstdio>
#include <functional>
#include "qwen3.8-27b/cuda/model.h"
#include "qwen3.8-27b/cuda/paged_kv.h"
#ifdef INSTINCT_LAYER_RELOAD
#include "qwen3.8-27b/cuda/paged_reload.h"
#endif
#include "qwen3.8-27b/error.h"
#include "qwen3.8-27b/kv_geometry.h"
#include "kernel/cuda/batch_limits.h"
#include "scheduler/kv_blocks.h"
#ifdef INSTINCT_KV_RESIDENCY
#include "scheduler/residency_tree.h"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace instinct::models::qwen38::cuda {
class PagedDeviceModel;

// One sequence state owned by a PagedDeviceModel. The inner DeviceModelState
// binds to the shared DevicePagedKvPool lazily as the sequence grows; block
// references are returned to the model's block manager on destruction.
struct PagedState {
#ifdef INSTINCT_KV_RESIDENCY
    mutable DeviceModelState device;
    mutable std::shared_ptr<const DeviceHostImage> cached_kv;
#else
    DeviceModelState device;
#endif
    const PagedDeviceModel* owner = nullptr;
    PagedState() = default;
    explicit PagedState(const PagedDeviceModel* model);
    ~PagedState();
    PagedState(PagedState&& other) noexcept;
    PagedState& operator=(PagedState&& other) noexcept;
    PagedState(const PagedState&) = delete;
    PagedState& operator=(const PagedState&) = delete;
    void release();
};

// Model-boundary wrapper that stores every full-attention layer's KV in a
// shared DevicePagedKvPool while keeping the existing Session/PrefillCache/
// InterleavedSessions serving stack. Blocks are allocated on demand and
// reference-counted: clone_state shares the source's full blocks zero-copy
// and gives the destination a fresh tail block only when the source ends
// mid-block (copying just that partial tail); on append, fresh blocks are
// allocated. The host tier holds KV by block: a block already parked and not
// rewritten since is parked again without a copy, and a restored image reuses
// the blocks still on the device. The pool token budget is derived from free device memory
// after the weights are loaded.
class PagedDeviceModel {
public:
    using Snapshot = DeviceSnapshot;
    using HostImage = DeviceHostImage;
    using BatchState = DeviceBatchState;
    using State = PagedState;

    static std::optional<PagedDeviceModel> create(DeviceModel model,
                                                  int block_tokens,
                                                  std::size_t cache_tokens,
                                                  int max_sequences,
                                                  std::string* error = nullptr,
                                                  std::size_t pool_token_cap = 0,
                                                  std::size_t reserve_bytes =
                                                      std::size_t{runtime::KvCacheConfig{}
                                                                      .paged_reserve_mib}
                                                      << 20);
    // Called while the pool is short of blocks: release one cached state and
    // return true, or return false when there is none to release.
    void set_reclaim(std::function<bool()> reclaim) const {
        reclaim_ = std::move(reclaim);
    }

    const Config& config() const { return model_.config(); }
    int block_tokens() const { return pool_.block_tokens; }
    int pool_blocks() const { return pool_.blocks; }
    std::size_t free_blocks() const {
        return static_cast<std::size_t>(manager_.free_blocks());
    }

    State new_state() const { return State(this); }
#ifdef INSTINCT_KV_RESIDENCY
    void enable_residency_cache() { residency_enabled_ = true; }
    bool cache_state(State* state) const;
    std::size_t cached_blocks() const { return residency_.resident_blocks(); }
    std::vector<int> allocation_blocks(const State& state) const {
        if (!state.cached_kv) {
            return state.device.paged ? state.device.paged->blocks : std::vector<int>{};
        }
        const auto& image = *state.cached_kv;
        std::vector<int> ids;
        const int full = manager_.full_blocks(image.length);
        if (image.blocks.size() < static_cast<std::size_t>(full)) return ids;
        ids.reserve(static_cast<std::size_t>(full));
        for (int i = 0; i < full; ++i) {
            const auto& block = image.blocks[static_cast<std::size_t>(i)];
            const auto found = resident_.find(block.get());
            if (found == resident_.end()) continue;
            const int id = found->second;
            if (manager_.refcount(id) > 0 && mirror_[static_cast<std::size_t>(id)] == block) {
                ids.push_back(id);
            }
        }
        return ids;
    }
    std::size_t residency_boundary(const State& state) const {
        if (!state.cached_kv) return 0;
        return residency_.boundary(residency_path(*state.cached_kv, state.cached_kv->blocks.size()));
    }
    void print_residency_stats() const {
        if (!residency_enabled_) return;
        std::fprintf(stderr, "KV residency: cached=%zu nodes=%zu hits=%llu restored=%llu evicted=%llu sources=%llu\n",
                     cached_blocks(), residency_.nodes().size(),
                     static_cast<unsigned long long>(residency_hits_),
                     static_cast<unsigned long long>(residency_restores_),
                     static_cast<unsigned long long>(residency_evictions_),
                     static_cast<unsigned long long>(residency_sources_));
    }
#endif

    bool forward(const std::int32_t* tokens, int seq, State* state,
                 float* logits, std::string* error = nullptr) const;
    bool decode(std::int32_t token, State* state, float* logits,
                std::string* error = nullptr) const;
    bool decode_batch(const std::int32_t* tokens, int batch,
                      State* const* states, BatchState* scratch, float* logits,
                      std::string* error = nullptr) const;
    bool decode_batch_argmax(const std::int32_t* tokens, int batch,
                             State* const* states, BatchState* scratch,
                             std::int32_t* ids,
                             std::string* error = nullptr) const;
    // decode_batch carrying `seq` prompt tokens of `lead` in the same forward;
    // `lead_logits` is null unless the chunk ends the prompt.
    bool forward_mixed(const std::int32_t* lead_tokens, int seq, State* lead,
                       float* lead_logits, const std::int32_t* tokens, int batch,
                       State* const* states, BatchState* scratch, float* logits,
                       std::string* error = nullptr) const;
    bool mtp_decode(std::int32_t token, State* state, float* logits,
                    std::string* error = nullptr) const;
    bool has_draft_head() const { return model_.has_draft_head(); }
    bool forward_all_logits(const std::int32_t* tokens, int seq, State* state,
                            float* logits, std::string* error = nullptr) const;
    bool speculative_step(const float* logits, State* state,
                          Snapshot* scratch, float* next_logits,
                          std::int32_t tokens[2], bool* accepted,
                          std::string* error = nullptr) const;
    bool save_state(const State& state, Snapshot* snapshot) const;
    bool restore_state(State* state, const Snapshot& snapshot) const;
    bool clone_state(const State& source, State* destination) const;
    bool offload_state(const State& source, HostImage* image) const;
    // Paged offloads stay synchronous: the block table release is not
    // stream-ordered yet, so this is the same copy as offload_state.
    bool offload_state_async(const State& source, HostImage* image) const {
        return offload_state(source, image);
    }
    static bool sync_host_images() { return true; }
    bool reload_state(const HostImage& image, State* destination) const;
    static bool write_host_image(std::ostream& out, const HostImage& image) {
        return DeviceModel::write_host_image(out, image);
    }
    static bool read_host_image(std::istream& in, HostImage* image) {
        return DeviceModel::read_host_image(in, image);
    }
    static void set_host_image_pool_limit(std::size_t bytes) {
        DeviceModel::set_host_image_pool_limit(bytes);
    }
    // Populate the same size classes used by offload_state before the first
    // eviction. The host budget covers both recurrent images and KV blocks.
    std::size_t reserve_host_images(std::size_t tokens, std::size_t images) const {
        using runtime::cuda::PinnedBuffer;
        const auto geometry = kv_geometry(config());
        const auto gdn = gdn_state_shape(config());
        if (!geometry || !gdn) return 0;
        const std::size_t budget = tokens * geometry->bytes_per_token;
        const std::size_t block = pool_.block_bytes();
        const std::size_t layers = images * geometry->gdn_layers;
        PinnedBuffer::reserve_pool(gdn->recurrent_values * sizeof(float), layers, budget);
        PinnedBuffer::reserve_pool(gdn->window_values * sizeof(float), layers, budget);
        PinnedBuffer::reserve_pool(config().embedding_length * sizeof(float), images, budget);
        PinnedBuffer::reserve_pool(block, budget / block, budget);
        return PinnedBuffer::pool_free_bytes();
    }
    // Pinned memory the host tier occupies. Images share blocks, so their
    // prompt lengths do not add up to it.
    static std::size_t host_image_bytes() {
        return runtime::cuda::PinnedBuffer::live_bytes();
    }
    // Drops host copies that only device blocks still refer to, until the tier
    // pins at most `bytes`. They save a later copy and nothing else, so they go
    // before any parked image.
    void trim_host_mirrors(std::size_t bytes) const {
#ifdef INSTINCT_KV_RESIDENCY
        prune_residency();
#endif
        for (int id = 0; id < pool_.blocks && host_image_bytes() > bytes; ++id) {
            if (mirror_[static_cast<std::size_t>(id)].use_count() == 1) {
#ifdef INSTINCT_KV_RESIDENCY
                invalidate_residency(id);
#endif
                forget_mirror(id);
            }
        }
    }

    PagedDeviceModel(PagedDeviceModel&&) noexcept = default;
    PagedDeviceModel& operator=(PagedDeviceModel&&) noexcept = default;
    PagedDeviceModel(const PagedDeviceModel&) = delete;
    PagedDeviceModel& operator=(const PagedDeviceModel&) = delete;

private:
    friend struct PagedState;
    PagedDeviceModel(DeviceModel model, DevicePagedKvPool pool);

    mutable std::function<bool()> reclaim_;
    void set_mirror(int id, std::shared_ptr<const HostKvBlock> block) const;
    void forget_mirror(int id) const;
    bool reload_blocks(const HostImage& image, State* destination) const;
    bool offload_blocks(const State& source, HostImage* image) const;
#ifdef INSTINCT_KV_RESIDENCY
    std::vector<scheduler::ResidencyTree::Key> residency_path(const HostImage& image, std::size_t count) const;
    void touch_residency(const HostImage& image) const;
    bool observe_residency(const HostImage& image, const std::vector<int>& ids) const;
    void prune_residency() const;
    void invalidate_residency(int id) const;
    bool materialize_cached(const State& state) const;
#endif

    std::vector<int> allocate_blocks(int count) const;
    // Frees blocks until `count` are available, asking the owner of cached
    // states to give some up. False when nothing is left to give.
    bool reclaim_blocks(int count) const;
    void release_ids(const std::vector<int>& ids) const;
    void release_state_blocks(PagedState* state) const;
    bool prepare_state(PagedState* state, int tokens) const;
#ifdef INSTINCT_PROACTIVE_BACKUP
    bool backup_full_blocks(PagedState* state, std::string* error) const;
#endif
    bool prepare_batch(State* const* states, int batch,
                       DeviceModelState** devices, std::string* error) const;
    bool fresh_destination(State* destination) const;
    void reset_destination(State* destination) const;
    DeviceModelState* device_state(PagedState* state, std::string* error) const;

    DeviceModel model_;
    DevicePagedKvPool pool_;
    // Block id/refcount ownership lives in the scheduler's BlockManager so the
    // paged radix cache can share the same block pool once wired into serving;
    // the device KV slabs remain in pool_.
    mutable scheduler::BlockManager manager_;
    // By physical block: the host copy of a live, unchanged device block; and
    // the reverse, to find a parked block that is still on the device.
    mutable std::vector<std::shared_ptr<const HostKvBlock>> mirror_;
#ifdef INSTINCT_LAYER_RELOAD
    mutable std::vector<std::weak_ptr<DevicePagedReload>> pending_reload_;
#endif
    mutable std::unordered_map<const HostKvBlock*, int> resident_;
#ifdef INSTINCT_KV_RESIDENCY
    bool residency_enabled_ = false;
    mutable scheduler::ResidencyTree residency_;
    mutable std::unordered_map<scheduler::ResidencyTree::Key, std::weak_ptr<const HostKvBlock>> host_nodes_;
    mutable std::uint64_t residency_hits_ = 0, residency_restores_ = 0;
    mutable std::uint64_t residency_evictions_ = 0, residency_sources_ = 0;
#endif
};

inline PagedState::PagedState(const PagedDeviceModel* model)
    : device(model == nullptr ? DeviceModelState{} : model->model_.new_state()),
      owner(model) {}

inline PagedState::~PagedState() { release(); }

inline PagedState::PagedState(PagedState&& other) noexcept
    : device(std::move(other.device)),
#ifdef INSTINCT_KV_RESIDENCY
      cached_kv(std::move(other.cached_kv)),
#endif
      owner(other.owner) {
    other.owner = nullptr;
}

inline PagedState& PagedState::operator=(PagedState&& other) noexcept {
    if (this != &other) {
        release();
        device = std::move(other.device);
#ifdef INSTINCT_KV_RESIDENCY
        cached_kv = std::move(other.cached_kv);
#endif
        owner = other.owner;
        other.owner = nullptr;
    }
    return *this;
}

inline void PagedState::release() {
    if (owner != nullptr) {
        owner->release_state_blocks(this);
        owner = nullptr;
    }
}

inline PagedDeviceModel::PagedDeviceModel(DeviceModel model,
                                          DevicePagedKvPool pool)
    : model_(std::move(model)),
      pool_(std::move(pool)),
      manager_(pool_.block_tokens, pool_.blocks),
      mirror_(static_cast<std::size_t>(pool_.blocks))
#ifdef INSTINCT_LAYER_RELOAD
      , pending_reload_(static_cast<std::size_t>(pool_.blocks))
#endif
      {}

inline std::optional<PagedDeviceModel> PagedDeviceModel::create(
    DeviceModel model, int block_tokens, std::size_t cache_tokens,
    int max_sequences, std::string* error, std::size_t pool_token_cap,
    std::size_t reserve_bytes) {
    if (block_tokens <= 0 || max_sequences <= 0) {
        return detail::reject(error, "invalid paged KV pool parameters");
    }
    const Config& config = model.config();
    const auto geometry = kv_geometry(config, error);
    if (!geometry) return std::nullopt;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        return detail::reject(error,
                              "cannot query free device memory for paged KV pool");
    }
    const std::int64_t available =
        free_bytes > reserve_bytes
            ? static_cast<std::int64_t>(free_bytes - reserve_bytes)
            : 0;
    // The pool's rows are PagedKv, whatever the contiguous geometry says.
    KvGeometry pooled = *geometry;
    pooled.bytes_per_token = pooled.bytes_per_token / sizeof(float) *
                             sizeof(instinct::kernel::cuda::PagedKv);
    const auto budget =
        kv_budget(pooled, available, block_tokens, max_sequences);
    if (!budget) {
        return detail::reject(error,
                              "not enough free device memory for paged KV pool");
    }
    const std::int64_t context_blocks = scheduler::blocks_for(
        block_tokens, static_cast<std::int64_t>(config.context_length));
    const std::int64_t cache_blocks =
        scheduler::blocks_for(block_tokens,
                              static_cast<std::int64_t>(cache_tokens));
    std::int64_t cap = context_blocks * max_sequences + cache_blocks + 64;
    if (pool_token_cap > 0) {
        cap = std::min(
            cap, static_cast<std::int64_t>(scheduler::blocks_for(
                     block_tokens, static_cast<std::int64_t>(pool_token_cap))));
    }
    const std::int64_t blocks = std::min(budget->blocks, cap);
    if (blocks <= 0) return detail::reject(error, "paged KV pool has no blocks");
    auto pool = DevicePagedKvPool::allocate(config, block_tokens, blocks, error);
    if (!pool) return std::nullopt;
    std::fprintf(stderr, "paged KV pool: %lld blocks, %lld tokens\n",
                 static_cast<long long>(blocks),
                 static_cast<long long>(blocks * block_tokens));
    return PagedDeviceModel(std::move(model), std::move(*pool));
}

inline bool PagedDeviceModel::reclaim_blocks(int count) const {
#ifdef INSTINCT_KV_RESIDENCY
    prune_residency();
#endif
    while (count > manager_.free_blocks()) {
#ifdef INSTINCT_KV_RESIDENCY
        if (residency_enabled_) {
            const auto removed = residency_.reclaim(count - manager_.free_blocks(),
                [&](int id) { return manager_.refcount(id) == 1; });
            for (const auto& node : removed) {
                release_ids({node.physical});
                ++residency_evictions_;
            }
            if (!removed.empty()) continue;
        }
#endif
        if (!reclaim_ || !reclaim_()) return false;
    }
    return true;
}

inline std::vector<int> PagedDeviceModel::allocate_blocks(int count) const {
    if (count <= 0 || !reclaim_blocks(count)) return {};
    std::vector<int> ids;
    ids.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        const int id = manager_.allocate();
        if (id < 0) {
            release_ids(ids);
            return {};
        }
        ids.push_back(id);
    }
    return ids;
}

inline void PagedDeviceModel::release_ids(
    const std::vector<int>& ids) const {
    for (int id : ids) {
        manager_.release(id);
        if (manager_.refcount(id) == 0) forget_mirror(id);
    }
}

inline void PagedDeviceModel::set_mirror(
    int id, std::shared_ptr<const HostKvBlock> block) const {
#ifdef INSTINCT_KV_RESIDENCY
    if (mirror_[static_cast<std::size_t>(id)] == block) return;
    invalidate_residency(id);
#endif
    forget_mirror(id);
    resident_[block.get()] = id;
    mirror_[static_cast<std::size_t>(id)] = std::move(block);
}

inline void PagedDeviceModel::forget_mirror(int id) const {
#ifdef INSTINCT_LAYER_RELOAD
    pending_reload_[static_cast<std::size_t>(id)].reset();
#endif
    auto& mirror = mirror_[static_cast<std::size_t>(id)];
    if (!mirror) return;
    const auto found = resident_.find(mirror.get());
    if (found != resident_.end() && found->second == id) resident_.erase(found);
    mirror.reset();
}

inline void PagedDeviceModel::release_state_blocks(PagedState* state) const {
#ifdef INSTINCT_KV_RESIDENCY
    if (state && state->cached_kv) {
        state->device.paged.reset();
        state->cached_kv.reset();
        prune_residency();
        return;
    }
#endif
    if (state != nullptr && state->device.paged.has_value()) {
#ifdef INSTINCT_LAYER_RELOAD
        state->device.paged->reload.reset();
#endif
        release_ids(state->device.paged->blocks);
        state->device.paged.reset();
    }
}

inline bool PagedDeviceModel::prepare_state(PagedState* state, int tokens) const {
    if (state == nullptr || state->owner != this || state->device.failed) {
        return false;
    }
    if (tokens <= 0) return true;
#ifdef INSTINCT_KV_RESIDENCY
    if (!materialize_cached(*state)) return false;
#endif
    const int need = manager_.blocks_for(tokens);
    if (need <= 0 || need > pool_.blocks) return false;
    if (!state->device.paged.has_value()) {
        std::vector<int> ids = allocate_blocks(need);
        if (ids.empty()) return false;
        if (!model_.bind_paged_kv(&state->device,
                                  const_cast<DevicePagedKvPool*>(&pool_), ids)) {
            release_ids(ids);
            return false;
        }
        return true;
    }
    const int have =
        static_cast<int>(state->device.paged->blocks.size());
    // The append writes from `length` on (which a rewind may have moved back):
    // those blocks no longer match their host copies.
    for (int i = manager_.full_blocks(state->device.length); i < have; ++i) {
#ifdef INSTINCT_KV_RESIDENCY
        invalidate_residency(state->device.paged->blocks[static_cast<std::size_t>(i)]);
#endif
        forget_mirror(state->device.paged->blocks[static_cast<std::size_t>(i)]);
    }
    if (have >= need) return true;
    std::vector<int> extra = allocate_blocks(need - have);
    if (extra.empty()) return false;
    std::vector<int> next = state->device.paged->blocks;
    next.insert(next.end(), extra.begin(), extra.end());
    if (!model_.update_paged_kv_table(&state->device, next)) {
        release_ids(extra);
        return false;
    }
    return true;
}

#ifdef INSTINCT_PROACTIVE_BACKUP
inline bool PagedDeviceModel::backup_full_blocks(PagedState* state, std::string* error) const {
    constexpr int extent_blocks = 32;
    if (!state->device.paged) return true;
    auto& paged = *state->device.paged;
    std::vector<std::pair<int, std::shared_ptr<const HostKvBlock>>> copied;
    bool ok = true;
    for (int index = 0; index < manager_.full_blocks(state->device.length); ++index) {
        const int id = paged.blocks[static_cast<std::size_t>(index)];
        if (mirror_[static_cast<std::size_t>(id)]) continue;
        if (!paged.append_extent || paged.append_extent->used == extent_blocks) {
            auto extent = std::make_shared<runtime::cuda::PinnedBuffer>();
            if (!extent->allocate(extent_blocks * pool_.block_bytes())) {
                std::fprintf(stderr, "proactive KV backup: pinned allocation failed\n");
                break;
            }
            paged.append_extent = std::make_shared<HostKvAppendExtent>();
            paged.append_extent->buffer = std::move(extent);
        }
        auto block = std::make_shared<HostKvBlock>();
        block->extent = paged.append_extent->buffer;
        block->extent_blocks = extent_blocks;
        block->extent_index = paged.append_extent->used++;
        block->slab_bytes = pool_.block_slab_bytes();
        copied.emplace_back(id, block);
        if (!pool_.copy_extent(id, 1, block->extent->data(), extent_blocks, block->extent_index, true)) {
            ok = false;
            break;
        }
    }
    if (copied.empty()) return true;
    if (cudaStreamSynchronize(nullptr) != cudaSuccess || !ok) {
        state->device.failed = true;
        return detail::fail(error, "paged KV backup failed");
    }
    for (auto& [id, block] : copied) set_mirror(id, std::move(block));
    return true;
}
#endif

inline bool PagedDeviceModel::prepare_batch(State* const* states, int batch,
                                            DeviceModelState** devices,
                                            std::string* error) const {
    if (states == nullptr || devices == nullptr || batch <= 0 ||
        batch > instinct::kernel::cuda::kBatchKernelMax) {
        return detail::fail(error, "invalid paged batch decode");
    }
    for (int i = 0; i < batch; ++i) {
        DeviceModelState* device = device_state(states[i], error);
        if (device == nullptr) return false;
#ifdef INSTINCT_LAYER_RELOAD
        if (device->paged && device->paged->reload && !device->paged->reload->finish()) return false;
#endif
        if (!prepare_state(states[i], device->length + 1)) {
            return detail::fail(error, "paged KV pool exhausted");
        }
        devices[i] = device;
    }
    return true;
}

inline bool PagedDeviceModel::fresh_destination(State* destination) const {
    return destination != nullptr && destination->owner == this &&
           destination->device.length == 0 && !destination->device.failed &&
           !destination->device.paged.has_value();
}

inline void PagedDeviceModel::reset_destination(State* destination) const {
    release_state_blocks(destination);
    destination->device = model_.new_state();
}

inline DeviceModelState* PagedDeviceModel::device_state(PagedState* state,
                                                        std::string* error) const {
    if (state == nullptr || state->owner != this) {
        detail::fail(error, "state does not belong to this paged model");
        return nullptr;
    }
    return &state->device;
}

inline bool PagedDeviceModel::forward(const std::int32_t* tokens, int seq,
                                      State* state, float* logits,
                                      std::string* error) const {
    DeviceModelState* device = device_state(state, error);
    if (device == nullptr) return false;
    if (!prepare_state(state, device->length + seq)) {
        return detail::fail(error, "paged KV pool exhausted");
    }
    if (!model_.forward(tokens, seq, device, logits, error)) return false;
#ifdef INSTINCT_PROACTIVE_BACKUP
    return backup_full_blocks(state, error);
#else
    return true;
#endif
}

inline bool PagedDeviceModel::decode(std::int32_t token, State* state,
                                     float* logits, std::string* error) const {
    DeviceModelState* device = device_state(state, error);
    if (device == nullptr) return false;
    if (!prepare_state(state, device->length + 1)) {
        return detail::fail(error, "paged KV pool exhausted");
    }
    if (!model_.decode(token, device, logits, error)) return false;
#ifdef INSTINCT_PROACTIVE_BACKUP
    return backup_full_blocks(state, error);
#else
    return true;
#endif
}

inline bool PagedDeviceModel::decode_batch(const std::int32_t* tokens,
                                           int batch, State* const* states,
                                           BatchState* scratch, float* logits,
                                           std::string* error) const {
    DeviceModelState* devices[instinct::kernel::cuda::kBatchKernelMax];
    if (!prepare_batch(states, batch, devices, error)) return false;
    return model_.decode_batch(tokens, batch, devices, scratch, logits, error);
}

inline bool PagedDeviceModel::decode_batch_argmax(
    const std::int32_t* tokens, int batch, State* const* states,
    BatchState* scratch, std::int32_t* ids, std::string* error) const {
    DeviceModelState* devices[instinct::kernel::cuda::kBatchKernelMax];
    if (!prepare_batch(states, batch, devices, error)) return false;
    return model_.decode_batch_argmax(tokens, batch, devices, scratch, ids,
                                      error);
}

inline bool PagedDeviceModel::forward_mixed(
    const std::int32_t* lead_tokens, int seq, State* lead, float* lead_logits,
    const std::int32_t* tokens, int batch, State* const* states, BatchState* scratch,
    float* logits, std::string* error) const {
    DeviceModelState* device = device_state(lead, error);
    if (device == nullptr) return false;
#ifdef INSTINCT_KV_RESIDENCY
    if (!materialize_cached(*lead)) return false;
#endif
    if (!prepare_state(lead, device->length + seq)) {
        return detail::fail(error, "paged KV pool exhausted");
    }
    DeviceModelState* devices[instinct::kernel::cuda::kBatchKernelMax];
    if (!prepare_batch(states, batch, devices, error)) return false;
    const DeviceBatchLead chunk{lead_tokens, seq, device, lead_logits};
    if (!model_.forward_mixed(chunk, tokens, batch, devices, scratch, logits, error)) {
        return false;
    }
#ifdef INSTINCT_PROACTIVE_BACKUP
    return backup_full_blocks(lead, error);
#else
    return true;
#endif
}

inline bool PagedDeviceModel::mtp_decode(std::int32_t token, State* state,
                                         float* logits,
                                         std::string* error) const {
    DeviceModelState* device = device_state(state, error);
    if (device == nullptr) return false;
    return model_.mtp_decode(token, device, logits, error);
}

inline bool PagedDeviceModel::forward_all_logits(const std::int32_t* tokens,
                                                 int seq, State* state,
                                                 float* logits,
                                                 std::string* error) const {
    DeviceModelState* device = device_state(state, error);
    if (device == nullptr) return false;
    if (!prepare_state(state, device->length + seq)) {
        return detail::fail(error, "paged KV pool exhausted");
    }
    return model_.forward_all_logits(tokens, seq, device, logits, error);
}

inline bool PagedDeviceModel::speculative_step(
    const float* logits, State* state, Snapshot* scratch, float* next_logits,
    std::int32_t tokens[2], bool* accepted, std::string* error) const {
    DeviceModelState* device = device_state(state, error);
    if (device == nullptr) return false;
    if (!prepare_state(state, device->length + 2)) {
        return detail::fail(error, "paged KV pool exhausted");
    }
    return model_.speculative_step(logits, device, scratch, next_logits, tokens,
                                   accepted, error);
}

inline bool PagedDeviceModel::save_state(const State& state,
                                         Snapshot* snapshot) const {
    if (state.owner != this) return false;
#ifdef INSTINCT_KV_RESIDENCY
    if (!materialize_cached(state)) return false;
#endif
#ifdef INSTINCT_LAYER_RELOAD
    if (state.device.paged && state.device.paged->reload &&
        !state.device.paged->reload->finish()) return false;
#endif
    return model_.save_state(state.device, snapshot);
}

inline bool PagedDeviceModel::restore_state(State* state,
                                            const Snapshot& snapshot) const {
    if (state == nullptr || state->owner != this) return false;
#ifdef INSTINCT_KV_RESIDENCY
    if (!materialize_cached(*state)) return false;
#endif
#ifdef INSTINCT_LAYER_RELOAD
    if (state->device.paged && state->device.paged->reload &&
        !state->device.paged->reload->finish()) return false;
#endif
    return model_.restore_state(&state->device, snapshot);
}

inline bool PagedDeviceModel::clone_state(const State& source,
                                          State* destination) const {
    if (source.owner != this || destination == &source ||
        !fresh_destination(destination)) {
        return false;
    }
    const int length = source.device.length;
#ifdef INSTINCT_KV_RESIDENCY
    if (source.cached_kv) {
        if (!reload_blocks(*source.cached_kv, destination)) {
            reset_destination(destination);
            return false;
        }
        if (!model_.clone_state(source.device, &destination->device, false)) {
            reset_destination(destination);
            return false;
        }
        destination->device.paged->append_extent = source.cached_kv->append_extent;
#ifdef INSTINCT_KV_TOUCH
        touch_residency(*source.cached_kv);
#endif
        return true;
    }
#endif
    if (length > 0) {
        if (!source.device.paged.has_value()) return false;
        const int full = manager_.full_blocks(length);
        const int need = manager_.blocks_for(length);
        const bool partial = need > full;
#ifdef INSTINCT_LAYER_RELOAD
        if (partial && source.device.paged->reload &&
            !source.device.paged->reload->finish()) return false;
#endif
        const std::vector<int>& source_blocks = source.device.paged->blocks;
        if (static_cast<int>(source_blocks.size()) < need) return false;
        std::vector<int> blocks;
        blocks.reserve(static_cast<std::size_t>(need));
        for (int i = 0; i < full; ++i) {
            const int block = source_blocks[static_cast<std::size_t>(i)];
            manager_.retain(block);
            blocks.push_back(block);
        }
        if (partial) {
            const int tail = reclaim_blocks(1) ? manager_.allocate() : -1;
            if (tail < 0) {
                release_ids(blocks);
                return false;
            }
            blocks.push_back(tail);
        }
        if (!model_.bind_paged_kv(&destination->device,
                                  const_cast<DevicePagedKvPool*>(&pool_),
                                  blocks)) {
            release_ids(blocks);
            return false;
        }
    }
    if (!model_.clone_state(source.device, &destination->device)) {
        reset_destination(destination);
        return false;
    }
#ifdef INSTINCT_LAYER_RELOAD
    if (source.device.paged && destination->device.paged) {
        destination->device.paged->reload = source.device.paged->reload;
    }
#endif
#ifdef INSTINCT_PROACTIVE_BACKUP
    if (source.device.paged && destination->device.paged) {
        destination->device.paged->append_extent = source.device.paged->append_extent;
    }
#endif
    return true;
}

inline bool PagedDeviceModel::offload_state(const State& source,
                                            HostImage* image) const {
    if (source.owner != this || image == nullptr) return false;
#ifdef INSTINCT_LAYER_RELOAD
    if (source.device.paged && source.device.paged->reload &&
        !source.device.paged->reload->finish()) return false;
#endif
    HostImage parked;
    if (!model_.offload_state(source.device, &parked, false)) return false;
#ifdef INSTINCT_KV_RESIDENCY
    if (source.cached_kv) {
        parked.blocks = source.cached_kv->blocks;
        parked.append_extent = source.cached_kv->append_extent;
    } else
#endif
    if (!offload_blocks(source, &parked)) return false;
    *image = std::move(parked);
    return true;
}

inline bool PagedDeviceModel::offload_blocks(const State& source, HostImage* image) const {
    auto& parked = *image;
    const int length = source.device.length;
    const int need = length > 0 ? manager_.blocks_for(length) : 0;
    if (need > 0 && (!source.device.paged.has_value() ||
                     static_cast<int>(source.device.paged->blocks.size()) < need)) {
        return false;
    }
    std::vector<std::pair<int, std::shared_ptr<const HostKvBlock>>> copied;
    bool ok = true;
#ifdef INSTINCT_HOST_EXTENTS
    parked.blocks.resize(static_cast<std::size_t>(need));
    std::vector<std::pair<int, int>> pending;
    for (int i = 0; i < need; ++i) {
        const int id = source.device.paged->blocks[static_cast<std::size_t>(i)];
        if (i < manager_.full_blocks(length) && mirror_[static_cast<std::size_t>(id)]) {
            parked.blocks[static_cast<std::size_t>(i)] = mirror_[static_cast<std::size_t>(id)];
        } else {
            pending.emplace_back(id, i);
        }
    }
    std::sort(pending.begin(), pending.end());
    for (std::size_t start = 0; ok && start < pending.size();) {
        std::size_t end = start + 1;
        while (end < pending.size() && end - start < 32 &&
               pending[end].first == pending[end - 1].first + 1) ++end;
        const int count = static_cast<int>(end - start);
        auto extent = std::make_shared<runtime::cuda::PinnedBuffer>();
        ok = extent->allocate(static_cast<std::size_t>(count) * pool_.block_bytes());
        if (!ok) break;
        for (std::size_t index = start; index < end; ++index) {
            auto block = std::make_shared<HostKvBlock>();
            block->extent = extent;
            block->extent_blocks = count;
            block->extent_index = static_cast<int>(index - start);
            block->slab_bytes = pool_.block_slab_bytes();
            parked.blocks[static_cast<std::size_t>(pending[index].second)] = block;
            if (pending[index].second < manager_.full_blocks(length)) {
                copied.emplace_back(pending[index].first, std::move(block));
            }
        }
        ok = pool_.copy_extent(pending[start].first, count, extent->data(), count, 0, true);
        start = end;
    }
#else
    for (int i = 0; ok && i < need; ++i) {
        const int id = source.device.paged->blocks[static_cast<std::size_t>(i)];
        const bool full = i < manager_.full_blocks(length);
        auto& mirror = mirror_[static_cast<std::size_t>(id)];
        if (full && mirror) {
            parked.blocks.push_back(mirror);
            continue;
        }
        auto block = std::make_shared<HostKvBlock>();
        ok = block->rows.allocate(pool_.block_bytes()) &&
             pool_.copy_block(id, block->rows.data(), true);
        if (full) copied.emplace_back(id, block);
        parked.blocks.push_back(std::move(block));
    }
#endif
    // Also on failure: enqueued copies must land before their buffers go.
    if (cudaStreamSynchronize(nullptr) != cudaSuccess || !ok) return false;
    for (auto& [id, block] : copied) set_mirror(id, std::move(block));
#ifdef INSTINCT_PROACTIVE_BACKUP
    if (source.device.paged) parked.append_extent = source.device.paged->append_extent;
#endif
    return true;
}

inline bool PagedDeviceModel::reload_blocks(const HostImage& image,
                                            State* destination) const {
    const int need = manager_.blocks_for(image.length);
    if (static_cast<int>(image.blocks.size()) != need) return false;
    const int full = manager_.full_blocks(image.length);
    // Take what is still on the device before allocating, which may evict.
    std::vector<int> held;
    std::vector<int> ids(static_cast<std::size_t>(need), -1);
    for (int i = 0; i < full; ++i) {
        const auto found = resident_.find(image.blocks[static_cast<std::size_t>(i)].get());
        if (found == resident_.end()) continue;
#ifdef INSTINCT_LAYER_RELOAD
        if (auto pending = pending_reload_[static_cast<std::size_t>(found->second)].lock()) {
            if (!pending->finish()) {
                release_ids(held);
                return false;
            }
        }
#endif
        manager_.retain(found->second);
        held.push_back(found->second);
        ids[static_cast<std::size_t>(i)] = found->second;
    }
    const int missing = need - static_cast<int>(held.size());
#ifdef INSTINCT_KV_RESIDENCY
    if (residency_enabled_) {
        residency_hits_ += held.size();
        residency_restores_ += static_cast<std::uint64_t>(missing);
    }
#endif
    std::vector<int> fresh = allocate_blocks(missing);
    if (static_cast<int>(fresh.size()) != missing) {
        release_ids(held);
        return false;
    }
    bool ok = true;
#ifdef INSTINCT_HOST_EXTENTS
    std::sort(fresh.begin(), fresh.end());
    std::vector<int> pending;
    for (int i = 0; i < need; ++i) {
        if (ids[static_cast<std::size_t>(i)] < 0) pending.push_back(i);
    }
    std::sort(pending.begin(), pending.end(), [&](int first, int second) {
        const auto& left = image.blocks[static_cast<std::size_t>(first)];
        const auto& right = image.blocks[static_cast<std::size_t>(second)];
        if (left->extent != right->extent) {
            return std::less<const void*>{}(left->extent.get(), right->extent.get());
        }
        return left->extent_index < right->extent_index;
    });
    for (std::size_t index = 0; index < pending.size(); ++index) {
        ids[static_cast<std::size_t>(pending[index])] = fresh[index];
    }
#ifndef INSTINCT_LAYER_RELOAD
    for (std::size_t start = 0; ok && start < pending.size();) {
        const auto& block = image.blocks[static_cast<std::size_t>(pending[start])];
        std::size_t end = start + 1;
        if (block->extent) {
            while (end < pending.size()) {
                const auto& next = image.blocks[static_cast<std::size_t>(pending[end])];
                if (next->extent != block->extent ||
                    next->extent_index != block->extent_index + static_cast<int>(end - start) ||
                    fresh[end] != fresh[end - 1] + 1) break;
                ++end;
            }
            ok = pool_.copy_extent(fresh[start], static_cast<int>(end - start),
                                   const_cast<void*>(block->extent->data()),
                                   block->extent_blocks, block->extent_index, false);
        } else {
            ok = pool_.copy_block(fresh[start], const_cast<void*>(block->rows.data()), false);
        }
        start = end;
    }
#endif
#else
    for (int i = 0, next = 0; ok && i < need; ++i) {
        int& id = ids[static_cast<std::size_t>(i)];
        if (id >= 0) continue;
        id = fresh[static_cast<std::size_t>(next++)];
        ok = pool_.copy_block(
            id, const_cast<void*>(image.blocks[static_cast<std::size_t>(i)]->rows.data()),
            false);
    }
#endif
    ok = cudaStreamSynchronize(nullptr) == cudaSuccess && ok &&
         model_.bind_paged_kv(&destination->device,
                              const_cast<DevicePagedKvPool*>(&pool_), ids);
    if (!ok) {
        release_ids(held);
        release_ids(fresh);
        return false;
    }
#ifdef INSTINCT_LAYER_RELOAD
    if (!fresh.empty()) {
        std::vector<std::shared_ptr<const HostKvBlock>> restore;
        for (int index : pending) restore.push_back(image.blocks[static_cast<std::size_t>(index)]);
        for (int id : fresh) manager_.retain(id);
        destination->device.paged->reload = std::make_shared<LayerHostReload>(
            &pool_, std::move(restore), fresh, [this, fresh] { release_ids(fresh); });
    }
#endif
    for (int i = 0; i < full; ++i) {
        set_mirror(ids[static_cast<std::size_t>(i)],
                   image.blocks[static_cast<std::size_t>(i)]);
    }
#ifdef INSTINCT_LAYER_RELOAD
    for (int id : fresh) pending_reload_[static_cast<std::size_t>(id)] = destination->device.paged->reload;
#endif
    return true;
}

inline bool PagedDeviceModel::reload_state(const HostImage& image,
                                           State* destination) const {
    if (!fresh_destination(destination)) return false;
    // Without blocks the KV, if any, is one row range per layer.
    if (!image.blocks.empty()) {
        if (!reload_blocks(image, destination)) return false;
    } else if (image.length > 0 && !prepare_state(destination, image.length)) {
        return false;
    }
    if (!model_.reload_state(image, &destination->device)) {
        reset_destination(destination);
        return false;
    }
#ifdef INSTINCT_PROACTIVE_BACKUP
    if (destination->device.paged) destination->device.paged->append_extent = image.append_extent;
#endif
    return true;
}

#ifdef INSTINCT_KV_RESIDENCY
inline void PagedDeviceModel::prune_residency() const {
    if (!residency_enabled_) return;
    for (;;) {
        scheduler::ResidencyTree::Key victim = 0;
        for (const auto& [key, node] : residency_.nodes()) {
            if (!node.children.empty()) continue;
            const auto found = host_nodes_.find(key);
            if ((node.physical >= 0 && mirror_[static_cast<std::size_t>(node.physical)].use_count() == 1) ||
                (node.physical < 0 && (found == host_nodes_.end() || found->second.expired()))) {
                victim = key;
                break;
            }
        }
        if (!victim) break;
        const auto removed = residency_.erase_leaf(victim);
        host_nodes_.erase(victim);
        if (removed->physical >= 0) release_ids({removed->physical});
    }
}

inline void PagedDeviceModel::invalidate_residency(int id) const {
    if (!residency_enabled_ || !mirror_[static_cast<std::size_t>(id)]) return;
    const auto key = reinterpret_cast<scheduler::ResidencyTree::Key>(mirror_[static_cast<std::size_t>(id)].get());
    const auto removed = residency_.erase_subtree(key);
    for (const auto& node : removed) {
        host_nodes_.erase(node.key);
        if (node.physical >= 0) {
            manager_.release(node.physical);
            if (node.physical != id) forget_mirror(node.physical);
        }
    }
}

inline std::vector<scheduler::ResidencyTree::Key> PagedDeviceModel::residency_path(
    const HostImage& image, std::size_t count) const {
    std::vector<scheduler::ResidencyTree::Key> path;
    if (image.blocks.size() < count) return path;
    path.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        path.push_back(reinterpret_cast<scheduler::ResidencyTree::Key>(
            image.blocks[i].get()));
    }
    return path;
}

inline void PagedDeviceModel::touch_residency(const HostImage& image) const {
    const auto path = residency_path(image, static_cast<std::size_t>(manager_.full_blocks(image.length)));
    for (std::size_t i = 0; i < path.size(); ++i) {
        const auto found = host_nodes_.find(path[i]);
        if (found == host_nodes_.end() || found->second.lock() != image.blocks[i]) return;
    }
    residency_.touch(path);
}

inline bool PagedDeviceModel::observe_residency(const HostImage& image,
                                               const std::vector<int>& ids) const {
    const int full = manager_.full_blocks(image.length);
    if (static_cast<int>(ids.size()) < full || static_cast<int>(image.blocks.size()) < full) return false;
    prune_residency();
    const auto path = residency_path(image, static_cast<std::size_t>(full));
    std::vector<int> slots;
    for (int i = 0; i < full; ++i) {
        const auto& block = image.blocks[static_cast<std::size_t>(i)];
        const auto key = path[static_cast<std::size_t>(i)];
        const auto known = host_nodes_.find(key);
        if (known != host_nodes_.end() && known->second.lock() != block) return false;
        slots.push_back(ids[static_cast<std::size_t>(i)]);
    }
    auto retained = residency_.observe(path, slots);
    if (!retained) return false;
    for (int id : *retained) manager_.retain(id);
    for (int i = 0; i < full; ++i) host_nodes_[path[static_cast<std::size_t>(i)]] = image.blocks[static_cast<std::size_t>(i)];
    return true;
}

inline bool PagedDeviceModel::cache_state(State* state) const {
    if (!residency_enabled_) return true;
    if (!state || state->owner != this || state->device.failed) return false;
    if (state->cached_kv) return true;
    if (!state->device.paged) return false;
    if (state->device.paged->reload && !state->device.paged->reload->finish()) return false;
    auto image = std::make_shared<HostImage>();
    image->length = state->device.length;
    if (!offload_blocks(*state, image.get()) ||
        !observe_residency(*image, state->device.paged->blocks)) return false;
    state->device.paged->reload.reset();
    release_ids(state->device.paged->blocks);
    state->device.paged.reset();
    state->cached_kv = std::move(image);
    ++residency_sources_;
    return true;
}

inline bool PagedDeviceModel::materialize_cached(const State& state) const {
    if (!state.cached_kv) return true;
    State restored = new_state();
    if (!reload_blocks(*state.cached_kv, &restored)) return false;
    restored.device.paged->append_extent = state.cached_kv->append_extent;
    state.device.paged = std::move(restored.device.paged);
    restored.device.paged.reset();
    state.cached_kv.reset();
    return true;
}
#endif
}  // namespace instinct::models::qwen38::cuda
