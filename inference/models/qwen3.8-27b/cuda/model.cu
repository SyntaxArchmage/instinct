#include "qwen3.8-27b/cuda/model.h"

#include "qwen3.8-27b/block_utils.h"
#include "qwen3.8-27b/error.h"
#include "qwen3.8-27b/speculative.h"
#include "qwen3.8-27b/weights.h"

#include "kernel/cuda/embedding.h"
#include "kernel/cuda/launch.cuh"
#include "kernel/cuda/linear.h"
#include "kernel/cuda/paged_attention.h"
#include "kernel/cuda/rms_norm.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "runtime/cuda/module_loading.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <utility>

namespace instinct::models::qwen38::cuda {
namespace kc = instinct::kernel::cuda;
using detail::fail;
using detail::reject;

namespace {
std::optional<AttentionGeometry> paged_pool_geometry(const Config& config,
                                                     DevicePagedKvPool* pool) {
    if (pool == nullptr || pool->blocks <= 0 || pool->block_tokens <= 0) {
        return std::nullopt;
    }
    const auto shape = attention_geometry(config);
    if (!shape || pool->kv_dim != shape->kv_dim ||
        pool->layers.size() != main_layer_count(config)) {
        return std::nullopt;
    }
    for (std::uint32_t layer = 0; layer < pool->layers.size(); ++layer) {
        if (is_full_attention_layer(config, layer) != pool->has_layer(layer)) {
            return std::nullopt;
        }
    }
    return shape;
}

bool valid_paged_blocks(const std::vector<int>& blocks, int pool_blocks) {
    std::vector<int> sorted(blocks);
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        return false;
    }
    for (int block : blocks) {
        if (block < 0 || block >= pool_blocks) return false;
    }
    return true;
}

bool clone_mixed_kv(const DeviceModelState& source,
                    DeviceModelState& destination) {
    const bool gather = source.paged.has_value();
    const auto& paged = gather ? *source.paged : *destination.paged;
    const int kv_dim = paged.pool->kv_dim;
    for (std::size_t layer = 0; layer < source.layers.size(); ++layer) {
        if (!paged.pool->has_layer(layer)) continue;
        if (gather) {
            auto& dense = destination.layers[layer].attention;
            if (!dense.reserve(source.length, kv_dim, 0)) return false;
        } else {
            const auto& dense = source.layers[layer].attention;
            const std::size_t bytes =
                static_cast<std::size_t>(source.length) * kv_dim * sizeof(float);
            if (dense.kv_dim != kv_dim || dense.capacity < source.length ||
                dense.k.size() < bytes || dense.v.size() < bytes) {
                return false;
            }
        }
    }
    kc::DeferSync defer;
    kc::Status status = kc::Status::Ok;
    for (std::size_t layer = 0; layer < source.layers.size(); ++layer) {
        if (!paged.pool->has_layer(layer)) continue;
        if (gather) {
            auto& dense = destination.layers[layer].attention;
            status = kc::attention_kv_gather_paged(
                paged.pool->k(layer), paged.pool->v(layer), paged.table(),
                paged.pool->block_tokens, 0, source.length, kv_dim,
                static_cast<float*>(dense.k.data()),
                static_cast<float*>(dense.v.data()));
        } else {
            const auto& dense = source.layers[layer].attention;
            status = kc::attention_kv_append_paged(
                static_cast<const float*>(dense.k.data()),
                static_cast<const float*>(dense.v.data()), paged.pool->k(layer),
                paged.pool->v(layer), paged.table(), paged.pool->block_tokens,
                0, source.length, kv_dim);
        }
        if (status != kc::Status::Ok) break;
    }
    return defer.finish(status) == kc::Status::Ok;
}

// Direct per-block paged pool <-> pinned host image transfer (no dense device
// staging): one copy per logical block per K/V; `async` skips the stream sync.
bool paged_kv_to_host(const Config& config, const DevicePagedState& source,
                      int length, std::vector<DeviceHostLayer>* layers, bool async) {
    // Layer images are f32 rows; an f16 pool parks by block instead.
    if (!instinct::kernel::cuda::kPagedKvIsF32) return false;
    const auto shape = paged_pool_geometry(config, source.pool);
    if (!shape || length < 0 || layers == nullptr ||
        layers->size() != main_layer_count(config) ||
        !source.covers(length, 0)) {
        return false;
    }
    const int kv_dim = shape->kv_dim;
    const int block_tokens = source.pool->block_tokens;
    const std::size_t row_bytes = static_cast<std::size_t>(kv_dim) * sizeof(float);
    const std::size_t bytes = static_cast<std::size_t>(length) * row_bytes;
    const int logical_blocks =
        length == 0 ? 0 : (length + block_tokens - 1) / block_tokens;
    if (logical_blocks > source.table_blocks()) return false;
    for (std::size_t layer = 0; layer < layers->size(); ++layer) {
        if (!is_full_attention_layer(config, layer)) continue;
        DeviceHostLayer& to = (*layers)[layer];
        to.kv_dim = 0;
        if (length == 0) continue;
        if (!to.k.allocate(bytes) || !to.v.allocate(bytes)) return false;
        const void* k_base = source.pool->k(layer);
        const void* v_base = source.pool->v(layer);
        if (k_base == nullptr || v_base == nullptr) return false;
        to.kv_dim = kv_dim;
        for (int block = 0; block < logical_blocks; ++block) {
            const int physical = source.blocks[static_cast<std::size_t>(block)];
            if (physical < 0 || physical >= source.pool->blocks) return false;
            const int slots =
                std::min(block_tokens, length - block * block_tokens);
            const std::size_t block_bytes =
                static_cast<std::size_t>(slots) * row_bytes;
            const std::size_t host_offset =
                static_cast<std::size_t>(block) * block_tokens * row_bytes;
            const std::size_t device_offset =
                static_cast<std::size_t>(physical) * block_tokens * row_bytes;
            if (cudaMemcpyAsync(
                    static_cast<char*>(to.k.data()) + host_offset,
                    static_cast<const char*>(k_base) + device_offset,
                    block_bytes, cudaMemcpyDeviceToHost, nullptr) != cudaSuccess ||
                cudaMemcpyAsync(
                    static_cast<char*>(to.v.data()) + host_offset,
                    static_cast<const char*>(v_base) + device_offset,
                    block_bytes, cudaMemcpyDeviceToHost, nullptr) != cudaSuccess) {
                return false;
            }
        }
    }
    return async || cudaStreamSynchronize(nullptr) == cudaSuccess;
}

bool paged_kv_from_host(const Config& config,
                        const std::vector<DeviceHostLayer>& layers, int length,
                        const DevicePagedState& destination) {
    // Layer images are f32 rows; an f16 pool parks by block instead.
    if (!instinct::kernel::cuda::kPagedKvIsF32) return false;
    const auto shape = paged_pool_geometry(config, destination.pool);
    if (!shape || length < 0 || layers.size() != main_layer_count(config) ||
        !destination.covers(length, 0)) {
        return false;
    }
    if (length == 0) return true;
    const int kv_dim = shape->kv_dim;
    const int block_tokens = destination.pool->block_tokens;
    const std::size_t row_bytes = static_cast<std::size_t>(kv_dim) * sizeof(float);
    const std::size_t bytes = static_cast<std::size_t>(length) * row_bytes;
    const int logical_blocks = (length + block_tokens - 1) / block_tokens;
    if (logical_blocks > destination.table_blocks()) return false;
    bool launched = false;
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        if (!is_full_attention_layer(config, layer)) continue;
        const DeviceHostLayer& from = layers[layer];
        if (from.kv_dim != kv_dim || from.k.size() != bytes ||
            from.v.size() != bytes) {
            return false;
        }
        void* k_base = destination.pool->k(layer);
        void* v_base = destination.pool->v(layer);
        if (k_base == nullptr || v_base == nullptr) return false;
        for (int block = 0; block < logical_blocks; ++block) {
            const int physical =
                destination.blocks[static_cast<std::size_t>(block)];
            if (physical < 0 || physical >= destination.pool->blocks) {
                return false;
            }
            const int slots =
                std::min(block_tokens, length - block * block_tokens);
            const std::size_t block_bytes =
                static_cast<std::size_t>(slots) * row_bytes;
            const std::size_t host_offset =
                static_cast<std::size_t>(block) * block_tokens * row_bytes;
            const std::size_t device_offset =
                static_cast<std::size_t>(physical) * block_tokens * row_bytes;
            if (cudaMemcpyAsync(
                    static_cast<char*>(k_base) + device_offset,
                    static_cast<const char*>(from.k.data()) + host_offset,
                    block_bytes, cudaMemcpyHostToDevice, nullptr) != cudaSuccess ||
                cudaMemcpyAsync(
                    static_cast<char*>(v_base) + device_offset,
                    static_cast<const char*>(from.v.data()) + host_offset,
                    block_bytes, cudaMemcpyHostToDevice, nullptr) != cudaSuccess) {
                return false;
            }
            launched = true;
        }
    }
    return !launched || cudaStreamSynchronize(nullptr) == cudaSuccess;
}

std::optional<DeviceLayerWeights> upload_layer_weights(const Config& config,
                                                       const BlockWeights& block,
                                                       std::string* error) {
    DeviceLayerWeights device_layer;
    auto mlp = upload_mlp_weights(config, block.mlp_view(), error);
    if (!mlp) return std::nullopt;
    device_layer.mlp = std::move(*mlp);
    if (block.full_attention) {
        auto attention =
            upload_attention_weights(config, block.attention_view(), error);
        if (!attention) return std::nullopt;
        device_layer.attention = std::move(*attention);
    } else {
        auto gdn = upload_gdn_weights(config, block.gdn_view(), error);
        if (!gdn) return std::nullopt;
        device_layer.gdn = std::move(*gdn);
    }
    return device_layer;
}

// Attention/GDN block plus the SwiGLU MLP; `position` separates the RoPE
// position from the KV cursor (see the host run_layer). Paged selects the
// block-table attention path and uses the binding for pool/table/workspace.
struct PagedLayerBinding {
    DevicePagedKvPool* pool = nullptr;
    const int* block_table = nullptr;
    std::uint32_t layer = 0;
    DevicePagedAttentionWorkspace* workspace = nullptr;
    std::optional<std::size_t> write_offset;
};

template <bool Paged>
kc::Status run_device_layer(const Config& config, const DeviceLayerWeights& weights,
                            const DeviceRopeTables& rope, const float* x, int seq,
                            int past, DeviceLayerState* state,
                            DeviceAttentionWorkspace* attention_workspace,
                            DeviceGdnWorkspace* gdn_workspace,
                            DeviceMlpWorkspace* mlp_workspace, float* scratch,
                            float* out, int position = -1,
                            const PagedLayerBinding* paged = nullptr) {
    kc::Status status;
    if (!weights.attention) {
        status = gdn_block(config, *weights.gdn, x, seq, past,
                           state->writable_gdn(), gdn_workspace, scratch);
    } else if constexpr (Paged) {
        status = full_attention_block_paged(
            config, *weights.attention, rope, x, seq, past, paged->pool,
            paged->layer, paged->block_table, paged->workspace, scratch,
            position, paged->write_offset);
    } else {
        status = full_attention_block(config, *weights.attention, rope, x, seq,
                                      past, &state->attention,
                                      attention_workspace, scratch, position);
    }
    if (status != kc::Status::Ok) return status;
    return swiglu_mlp_block(config, weights.mlp, scratch, seq, mlp_workspace, out);
}

std::optional<DeviceMtpWeights> upload_mtp_weights(const Config& config,
                                                   const MtpWeights& weights,
                                                   std::string* error) {
    const int hidden = static_cast<int>(config.embedding_length);
    if (hidden <= 0) return reject(error, "invalid hidden size");
    auto block = upload_layer_weights(config, weights.block, error);
    if (!block) return std::nullopt;
    DeviceMtpWeights result;
    result.block = std::move(*block);
    if (!result.eh_proj.upload(weights.eh_proj.data, weights.eh_proj.type, hidden,
                               2 * hidden)) {
        return reject(error, "cannot upload MTP eh_proj");
    }
    const std::size_t norm_bytes = static_cast<std::size_t>(hidden) * sizeof(float);
    auto upload_norm = [&](const std::vector<float>& values,
                           runtime::cuda::DeviceBuffer* buffer) {
        return buffer->allocate(norm_bytes) &&
               buffer->upload(values.data(), norm_bytes);
    };
    if (!upload_norm(weights.enorm, &result.enorm)) {
        return reject(error, "cannot upload MTP enorm");
    }
    if (!upload_norm(weights.hnorm, &result.hnorm)) {
        return reject(error, "cannot upload MTP hnorm");
    }
    if (!upload_norm(weights.shared_head_norm, &result.shared_head_norm)) {
        return reject(error, "cannot upload MTP shared_head_norm");
    }
    return result;
}
}  // namespace

std::optional<DeviceModel> DeviceModel::load(const loader::GgufModel& model,
                                             const loader::MappedFile& file,
                                             std::string* error) {
    // The plan arms would otherwise load lazily inside the first timed prefill.
    runtime::cuda::prefer_eager_module_loading();
    const auto config = parse_config(model, error);
    if (!config) return std::nullopt;
    if (config->nextn_predict_layers > config->block_count) {
        return reject(error, "nextn_predict_layers exceeds block_count");
    }
    const std::uint32_t main_layers = main_layer_count(*config);
    if (main_layers == 0) return reject(error, "no main layers");

    const auto tensors = resolve_model(model, *config, error);
    if (!tensors) return std::nullopt;
    const auto embedding = loader::tensor_data(model, *tensors->token_embd, file);
    const auto output_head = loader::tensor_data(model, *tensors->output, file);
    if (!embedding || !output_head) return reject(error, "model tensor out of range");
    const auto output_norm = materialize_output_norm(model, file, *tensors, error);
    if (!output_norm) return std::nullopt;

    DeviceModel result;
    result.config_ = *config;
    const int hidden = static_cast<int>(result.config_.embedding_length);
    const int vocab = static_cast<int>(result.config_.vocab_size);
    if (hidden <= 0 || vocab <= 0) return reject(error, "invalid model dimensions");
    if (!upload_rope_tables(result.config_, &result.rope_, error)) {
        return std::nullopt;
    }
    if (!result.embedding_.upload(embedding->data, tensors->token_embd->type, vocab,
                                  hidden)) {
        return reject(error, "cannot upload embedding");
    }
    if (!result.output_.upload(output_head->data, tensors->output->type, vocab,
                              hidden)) {
        return reject(error, "cannot upload output head");
    }
    const std::size_t norm_bytes = static_cast<std::size_t>(hidden) * sizeof(float);
    if (!result.output_norm_.allocate(norm_bytes) ||
        !result.output_norm_.upload(output_norm->data(), norm_bytes)) {
        return reject(error, "cannot upload output norm");
    }

    if (result.config_.nextn_predict_layers > 0) {
        const auto host_mtp = bind_mtp(model, file, result.config_, error);
        if (!host_mtp) return std::nullopt;
        result.mtp_ = upload_mtp_weights(result.config_, *host_mtp, error);
        if (!result.mtp_) return std::nullopt;
    }

    result.layers_.reserve(main_layers);
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        const auto block = bind_block(model, file, result.config_, layer, error);
        if (!block) return std::nullopt;
        auto device_layer = upload_layer_weights(result.config_, *block, error);
        if (!device_layer) return std::nullopt;
        result.layers_.push_back(std::move(*device_layer));
    }
    return result;
}

bool DeviceModel::bind_paged_kv(DeviceModelState* state,
                               DevicePagedKvPool* pool,
                               const std::vector<int>& blocks) const {
    if (state == nullptr || state->failed || state->length != 0 ||
        state->paged.has_value() || pool == nullptr || blocks.empty() ||
        state->layers.size() != layers_.size() || pool->blocks <= 0 ||
        pool->block_tokens <= 0) {
        return false;
    }
    if (!paged_pool_geometry(config_, pool) ||
        !valid_paged_blocks(blocks, pool->blocks)) {
        return false;
    }
    DevicePagedState bound;
    bound.pool = pool;
    const std::size_t bytes = blocks.size() * sizeof(int);
    const std::int64_t context_blocks =
        (static_cast<std::int64_t>(config_.context_length) +
         pool->block_tokens - 1) /
        pool->block_tokens;
    const std::int64_t capacity_blocks = std::max<std::int64_t>(
        static_cast<std::int64_t>(blocks.size()),
        std::min<std::int64_t>(context_blocks, pool->blocks));
    bound.blocks.reserve(static_cast<std::size_t>(capacity_blocks));
    bound.blocks.insert(bound.blocks.end(), blocks.begin(), blocks.end());
    const std::size_t capacity_bytes =
        static_cast<std::size_t>(capacity_blocks) * sizeof(int);
    if (!bound.block_table.allocate(capacity_bytes) ||
        !bound.block_table.upload(bound.blocks.data(), bytes)) {
        return false;
    }
    state->paged.emplace(std::move(bound));
    return true;
}

bool DeviceModel::update_paged_kv_table(DeviceModelState* state,
                                        const std::vector<int>& blocks) const {
    if (state == nullptr || state->failed || !state->paged.has_value() ||
        blocks.empty()) {
        return false;
    }
    DevicePagedState& paged = *state->paged;
    if (!paged_pool_geometry(config_, paged.pool) ||
        static_cast<long long>(state->length) >
            static_cast<long long>(blocks.size()) * paged.pool->block_tokens) {
        return false;
    }
    const std::size_t kept =
        std::min(paged.blocks.size(), blocks.size());
    for (std::size_t i = 0; i < kept; ++i) {
        if (paged.blocks[i] != blocks[i]) return false;
    }
    const std::size_t old_size = paged.blocks.size();
    if (blocks.size() == old_size) return true;
    if (blocks.size() < old_size) {
        // Device table prefix already matches; later entries are never read.
        paged.blocks.resize(blocks.size());
        return true;
    }
    std::vector<int> suffix(blocks.begin() + static_cast<std::ptrdiff_t>(kept),
                            blocks.end());
    if (!valid_paged_blocks(suffix, paged.pool->blocks)) return false;
    for (std::size_t i = 0; i < kept; ++i) {
        if (std::find(suffix.begin(), suffix.end(), blocks[i]) != suffix.end()) {
            return false;
        }
    }
    const std::size_t bytes = blocks.size() * sizeof(int);
    if (!paged.block_table.reserve(bytes)) return false;
    const std::size_t offset = old_size * sizeof(int);
    const std::size_t suffix_bytes = suffix.size() * sizeof(int);
    if (cudaMemcpy(static_cast<char*>(paged.block_table.data()) + offset,
                   suffix.data(), suffix_bytes, cudaMemcpyHostToDevice) !=
        cudaSuccess) {
        return false;
    }
    paged.blocks.insert(paged.blocks.end(), suffix.begin(), suffix.end());
    return true;
}

DeviceGdnState& DeviceLayerState::overwrite_gdn() {
    if (gdn_.use_count() != 1) gdn_ = std::make_shared<DeviceGdnState>();
    return *gdn_;
}

DeviceGdnState* DeviceLayerState::writable_gdn() {
    if (gdn_.use_count() == 1) return gdn_.get();
    if (!gdn_) return &overwrite_gdn();
    auto detached = std::make_shared<DeviceGdnState>();
    if (!detached->window.copy_from(gdn_->window) ||
        !detached->recurrent.allocate(gdn_->recurrent.size())) {
        return nullptr;
    }
    detached->scan_source = std::move(gdn_);
    gdn_ = std::move(detached);
    return gdn_.get();
}

DeviceModelState DeviceModel::new_state() const {
    DeviceModelState state;
    state.layers.resize(layers_.size());
    return state;
}

bool DeviceModel::forward(const std::int32_t* tokens, int seq, DeviceModelState* state,
                          float* logits, std::string* error) const {
    if (!run(tokens, seq, state, logits != nullptr ? 1 : 0, logits, error)) {
        return false;
    }
    // The final prompt chunk (the one that requests logits) of a long prompt
    // sizes each KV cache for the first decode tokens. A prompt that ends at a
    // capacity boundary otherwise makes decode step 0 reallocate every cache.
    // Short prompts keep the existing path. Grow-only and exact; decode past the
    // margin still grows through reserve().
    if (logits != nullptr && state->length >= kHeadroomMinPrompt &&
        !state->paged.has_value()) {
        for (DeviceLayerState& layer : state->layers) {
            if (!layer.attention.grow_exact(state->length + kDecodeKvMargin)) {
                state->failed = true;
                return fail(error, "cannot grow KV cache for decode");
            }
        }
        if (!reserve_decode_split_scratch(config_, &state->attention_workspace)) {
            state->failed = true;
            return fail(error, "cannot reserve decode scratch");
        }
    }
    return true;
}

bool DeviceModel::forward_all_logits(const std::int32_t* tokens, int seq,
                                     DeviceModelState* state, float* logits,
                                     std::string* error) const {
    return run(tokens, seq, state, seq, logits, error);
}

bool DeviceModel::run(const std::int32_t* tokens, int seq, DeviceModelState* state,
                      int logit_rows, float* logits, std::string* error) const {
    if (tokens == nullptr || state == nullptr || seq <= 0) {
        return fail(error, "invalid tokens, sequence length, or state");
    }
    if (state->failed) return fail(error, "state is invalid after a failed forward");
    if (layers_.empty() || state->layers.size() != layers_.size()) {
        return fail(error, "state does not match model");
    }
    if (state->length < 0 ||
        static_cast<std::int64_t>(state->length) + seq >
            static_cast<std::int64_t>(config_.context_length)) {
        return fail(error, "sequence exceeds context_length");
    }
    if (logit_rows < 0 || logit_rows > seq ||
        (logit_rows > 0 && logits == nullptr) ||
        (logit_rows > 1 && logit_rows != seq)) {
        return fail(error, "invalid logit rows");
    }
    std::optional<PagedLayerBinding> binding;
    if (state->paged.has_value()) {
        DevicePagedState& paged = *state->paged;
        if (!paged.covers(state->length, seq)) {
            return fail(error, "paged state table does not cover the sequence");
        }
        binding = PagedLayerBinding{paged.pool, paged.table(), 0,
                                    &paged.attention_workspace, std::nullopt};
        if (seq == 1) {
            binding->write_offset = paged.decode_offset(state->length);
            if (!binding->write_offset) {
                return fail(error, "invalid paged KV row");
            }
        }
    }
    const int hidden = static_cast<int>(config_.embedding_length);
    const int vocab = static_cast<int>(config_.vocab_size);
    for (int t = 0; t < seq; ++t) {
        if (tokens[t] < 0 || tokens[t] >= vocab) {
            return fail(error, "token out of range: " + std::to_string(tokens[t]));
        }
    }
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(seq) * hidden * sizeof(float);
    const std::size_t token_bytes =
        static_cast<std::size_t>(seq) * sizeof(std::int32_t);
    const std::size_t vocab_bytes = static_cast<std::size_t>(vocab) * sizeof(float);
    if (!state->hidden_a.reserve(hidden_bytes) ||
        !state->hidden_b.reserve(hidden_bytes) ||
        !state->tokens.reserve(token_bytes) ||
        (logit_rows > 0 &&
         !state->logits.reserve(static_cast<std::size_t>(logit_rows) * vocab_bytes)) ||
        (logit_rows > 1 && !state->normed_all.reserve(hidden_bytes))) {
        return fail(error, "cannot reserve forward buffers");
    }
    if (!state->tokens.upload(tokens, token_bytes)) {
        return fail(error, "cannot upload tokens");
    }
    float* current = static_cast<float*>(state->hidden_a.data());
    float* temporary = static_cast<float*>(state->hidden_b.data());
    runtime::cuda::DeferredFreeScope deferred_frees;
    kc::DeferSync defer;
    const auto fail_forward = [&](std::string message) {
        state->failed = true;
        (void)defer.finish(kc::Status::Error);
        runtime::cuda::flush_deferred_frees();
        return fail(error, std::move(message));
    };
    kc::Status status = kc::embedding_lookup(
        embedding_.data(), embedding_.type(),
        static_cast<const std::int32_t*>(state->tokens.data()), seq, hidden, current);
    if (status != kc::Status::Ok) return fail_forward("embedding lookup failed");

    for (std::size_t layer = 0; layer < layers_.size(); ++layer) {
#ifdef INSTINCT_LAYER_RELOAD
        if (state->paged && state->paged->reload &&
            !state->paged->reload->wait_layer(layer)) {
            return fail_forward("paged host layer reload failed");
        }
#endif
        if (binding.has_value()) {
            binding->layer = static_cast<std::uint32_t>(layer);
            status = run_device_layer<true>(
                config_, layers_[layer], rope_, current, seq, state->length,
                &state->layers[layer], &state->attention_workspace,
                &state->gdn_workspace, &state->mlp_workspace, temporary, current,
                -1, &*binding);
        } else {
            status = run_device_layer<false>(
                config_, layers_[layer], rope_, current, seq, state->length,
                &state->layers[layer], &state->attention_workspace,
                &state->gdn_workspace, &state->mlp_workspace, temporary, current);
        }
        if (status != kc::Status::Ok) {
            return fail_forward(std::string(binding.has_value() ? "paged layer "
                                                                 : "layer ") +
                                std::to_string(layer) + " failed");
        }
    }

    if (logit_rows == 1) {
        const float* last = current + static_cast<std::size_t>(seq - 1) * hidden;
        status = kc::rms_norm(last, static_cast<const float*>(output_norm_.data()), 1,
                              hidden, config_.rms_epsilon, temporary);
        if (status != kc::Status::Ok) return fail_forward("output norm failed");
        status = lm_head(temporary, 1, static_cast<float*>(state->logits.data()));
        if (status != kc::Status::Ok) return fail_forward("lm_head failed");
        state->last_hidden_position = state->length + seq - 1;
    } else if (logit_rows > 1) {
        float* normed = static_cast<float*>(state->normed_all.data());
        status = kc::rms_norm(current, static_cast<const float*>(output_norm_.data()),
                              logit_rows, hidden, config_.rms_epsilon, normed);
        if (status != kc::Status::Ok) return fail_forward("output norm failed");
        status = lm_head(normed, logit_rows, static_cast<float*>(state->logits.data()));
        if (status != kc::Status::Ok) return fail_forward("lm_head failed");
        const std::size_t hidden_bytes =
            static_cast<std::size_t>(hidden) * sizeof(float);
        if (!state->hidden_b.copy_range_from(
                state->normed_all,
                static_cast<std::size_t>(logit_rows - 1) * hidden_bytes,
                hidden_bytes)) {
            return fail_forward("cannot copy last hidden");
        }
        state->last_hidden_position = state->length + seq - 1;
    }
    status = defer.finish(status);
    runtime::cuda::flush_deferred_frees();
#ifdef INSTINCT_LAYER_RELOAD
    if (state->paged && state->paged->reload) {
        if (!state->paged->reload->finish()) status = kc::Status::Error;
        state->paged->reload.reset();
    }
#endif
    if (status != kc::Status::Ok) {
        state->failed = true;
        return fail(error, "CUDA execution failed");
    }
    if (logit_rows > 0 &&
        !state->logits.download(
            logits, static_cast<std::size_t>(logit_rows) * vocab_bytes)) {
        state->failed = true;
        return fail(error, "cannot download logits");
    }
    state->length += seq;
    return true;
}

bool DeviceModel::save_state(const DeviceModelState& state,
                             DeviceSnapshot* snapshot) const {
    if (snapshot == nullptr) return false;
    snapshot->length = state.length;
    snapshot->mtp_length = state.mtp_length;
    snapshot->paged_pool =
        state.paged.has_value() ? state.paged->pool : nullptr;
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(config_.embedding_length) * sizeof(float);
    snapshot->has_last_hidden =
        state.last_hidden_position == state.length - 1 &&
        state.hidden_b.size() >= hidden_bytes;
    if (snapshot->has_last_hidden &&
        !snapshot->last_hidden.copy_prefix_from(state.hidden_b, hidden_bytes)) {
        return false;
    }
    snapshot->gdn.resize(state.layers.size());
    for (std::size_t layer = 0; layer < state.layers.size(); ++layer) {
        const auto* gdn = state.layers[layer].gdn();
        if (!gdn) {
            snapshot->gdn[layer] = {};
            continue;
        }
        if (!snapshot->gdn[layer].window.copy_from(gdn->window) ||
            !snapshot->gdn[layer].recurrent.copy_from(gdn->recurrent)) {
            return false;
        }
    }
    return true;
}

bool DeviceModel::restore_state(DeviceModelState* state,
                                const DeviceSnapshot& snapshot) const {
    if (state == nullptr || snapshot.gdn.size() != state->layers.size()) {
        return false;
    }
    if (state->paged.has_value()) {
        if (snapshot.paged_pool != state->paged->pool ||
            !state->paged->covers(snapshot.length, 0)) {
            return false;
        }
    } else if (snapshot.paged_pool != nullptr) {
        return false;
    }
    if (snapshot.length < 0 || snapshot.length > state->length ||
        snapshot.mtp_length < 0 || snapshot.mtp_length > state->mtp_length) {
        return false;
    }
    for (std::size_t layer = 0; layer < state->layers.size(); ++layer) {
        const auto* current = state->layers[layer].gdn();
        const auto& saved = snapshot.gdn[layer];
        if (!current) {
            if (saved.window.size() || saved.recurrent.size()) return false;
            continue;
        }
        if (current->window.size() != saved.window.size() ||
            current->recurrent.size() != saved.recurrent.size()) {
            return false;
        }
        auto& gdn = state->layers[layer].overwrite_gdn();
        if (!gdn.window.copy_from(saved.window) ||
            !gdn.recurrent.copy_from(saved.recurrent)) {
            return false;
        }
    }
    if (snapshot.has_last_hidden) {
        const std::size_t hidden_bytes =
            static_cast<std::size_t>(config_.embedding_length) * sizeof(float);
        if (!state->hidden_b.copy_prefix_from(snapshot.last_hidden, hidden_bytes)) {
            return false;
        }
        state->last_hidden_position = snapshot.length - 1;
    } else {
        state->last_hidden_position = -1;
    }
    state->length = snapshot.length;
    state->mtp_length = snapshot.mtp_length;
    return true;
}

bool DeviceModel::clone_state(const DeviceModelState& source,
                              DeviceModelState* destination, bool copy_paged_kv) const {
    if (destination == nullptr || source.failed || destination->failed ||
        source.layers.size() != layers_.size() ||
        destination->layers.size() != layers_.size() || source.length < 0) {
        return false;
    }
    const auto valid_binding = [&](const auto& binding) {
        return !binding || (paged_pool_geometry(config_, binding->pool) &&
                            binding->covers(source.length, 0));
    };
    if (!valid_binding(source.paged) || !valid_binding(destination->paged)) {
        return false;
    }
    const bool src_paged = source.paged.has_value();
    const bool dst_paged = destination->paged.has_value();
    if (!copy_paged_kv && !dst_paged) return false;
    const bool copy_dense_kv = !src_paged && !dst_paged;
    if (copy_paged_kv && src_paged != dst_paged && source.length > 0 &&
        !clone_mixed_kv(source, *destination)) {
        return false;
    }
    const auto copy_layer = [&](const DeviceLayerState& from, DeviceLayerState* to,
                                int copy_length) {
        const auto& from_attention = from.attention;
        auto& to_attention = to->attention;
        if (from_attention.kv_dim > 0 && copy_length > 0) {
            if (!to_attention.reserve(from_attention.capacity,
                                      from_attention.kv_dim, 0)) {
                return false;
            }
            const std::size_t bytes = static_cast<std::size_t>(copy_length) *
                                      from_attention.kv_dim * sizeof(float);
            if (!to_attention.k.copy_prefix_from(from_attention.k, bytes) ||
                !to_attention.v.copy_prefix_from(from_attention.v, bytes)) {
                return false;
            }
        }
        to->gdn_ = from.gdn_;
        return true;
    };
    for (std::size_t layer = 0; layer < source.layers.size(); ++layer) {
        if (!copy_layer(source.layers[layer], &destination->layers[layer],
                        copy_dense_kv ? source.length : 0)) {
            return false;
        }
    }
    if (!copy_layer(source.mtp, &destination->mtp, source.mtp_length)) {
        return false;
    }
    if (copy_paged_kv && src_paged && dst_paged && source.length > 0) {
        const auto shape = paged_pool_geometry(config_, source.paged->pool);
        if (!shape) return false;
        const DevicePagedState& src = *source.paged;
        DevicePagedState& dst = *destination->paged;
        int start_row = 0;
        if (src.pool == dst.pool &&
            src.pool->block_tokens == dst.pool->block_tokens) {
            const int bt = src.pool->block_tokens;
            const int used = (source.length + bt - 1) / bt;
            std::size_t common = 0;
            while (common < static_cast<std::size_t>(used) &&
                   common < src.blocks.size() && common < dst.blocks.size() &&
                   src.blocks[common] == dst.blocks[common]) {
                ++common;
            }
            start_row = std::min(source.length,
                                 static_cast<int>(common) * bt);
        }
        const int rows = source.length - start_row;
        bool overlap = false;
        if (rows > 0 && src.pool == dst.pool) {
            const int sbt = src.pool->block_tokens;
            const int dbt = dst.pool->block_tokens;
            const int sb = (start_row / sbt) * sbt;
            const int db = (start_row / dbt) * dbt;
            const int s_begin = sb / sbt;
            const int s_end =
                (source.length + sbt - 1) / sbt;
            const int d_begin = db / dbt;
            const int d_end = (source.length + dbt - 1) / dbt;
            for (int i = s_begin; i < s_end && !overlap; ++i) {
                for (int j = d_begin; j < d_end; ++j) {
                    if (src.blocks[static_cast<std::size_t>(i)] ==
                        dst.blocks[static_cast<std::size_t>(j)]) {
                        overlap = true;
                        break;
                    }
                }
            }
        }
        kc::DeferSync defer;
        kc::Status status = kc::Status::Ok;
        if (rows > 0 && !overlap) {
            for (std::size_t layer = 0;
                 layer < layers_.size() && status == kc::Status::Ok; ++layer) {
                if (!is_full_attention_layer(config_, layer)) continue;
                status = kc::attention_paged_kv_copy(
                    src.pool->k(layer), src.pool->v(layer), src.table(),
                    src.pool->block_tokens, dst.pool->k(layer),
                    dst.pool->v(layer), dst.table(), dst.pool->block_tokens,
                    start_row, rows, shape->kv_dim);
            }
        } else if (rows > 0) {
            const std::size_t kv_bytes =
                static_cast<std::size_t>(rows) * shape->kv_dim *
                sizeof(float);
            runtime::cuda::DeviceBuffer stage_k;
            runtime::cuda::DeviceBuffer stage_v;
            if (!stage_k.allocate(kv_bytes) || !stage_v.allocate(kv_bytes)) {
                return false;
            }
            const int* src_table = src.table();
            const int* dst_table = dst.table();
            for (std::size_t layer = 0;
                 layer < layers_.size() && status == kc::Status::Ok; ++layer) {
                if (!is_full_attention_layer(config_, layer)) continue;
                status = kc::attention_kv_gather_paged(
                    src.pool->k(layer), src.pool->v(layer), src_table,
                    src.pool->block_tokens, start_row, rows, shape->kv_dim,
                    static_cast<float*>(stage_k.data()),
                    static_cast<float*>(stage_v.data()));
                if (status == kc::Status::Ok) {
                    status = kc::attention_kv_append_paged(
                        static_cast<const float*>(stage_k.data()),
                        static_cast<const float*>(stage_v.data()),
                        dst.pool->k(layer), dst.pool->v(layer), dst_table,
                        dst.pool->block_tokens, start_row, rows, shape->kv_dim);
                }
            }
        }
        if (defer.finish(status) != kc::Status::Ok) return false;
    }
    if (source.last_hidden_position >= 0) {
        const std::size_t hidden_bytes =
            static_cast<std::size_t>(config_.embedding_length) * sizeof(float);
        if (!destination->hidden_b.copy_prefix_from(source.hidden_b, hidden_bytes)) {
            return false;
        }
        destination->last_hidden_position = source.last_hidden_position;
    } else {
        destination->last_hidden_position = -1;
    }
    destination->length = source.length;
    destination->mtp_length = source.mtp_length;
    return true;
}

namespace {
constexpr std::uint64_t kMaxImageBuffer = std::uint64_t{1} << 40;

void put_u64(std::ostream& out, std::uint64_t value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
bool get_u64(std::istream& in, std::uint64_t* value) {
    in.read(reinterpret_cast<char*>(value), sizeof(*value));
    return static_cast<bool>(in);
}
void put_buffer(std::ostream& out, const runtime::cuda::PinnedBuffer& buffer) {
    put_u64(out, buffer.size());
    if (buffer.size() != 0) {
        out.write(static_cast<const char*>(buffer.data()),
                  static_cast<std::streamsize>(buffer.size()));
    }
}
bool get_buffer(std::istream& in, runtime::cuda::PinnedBuffer* buffer) {
    std::uint64_t size = 0;
    if (!get_u64(in, &size) || size > kMaxImageBuffer) return false;
    if (size == 0) return true;
    if (!buffer->allocate(static_cast<std::size_t>(size))) return false;
    in.read(static_cast<char*>(buffer->data()), static_cast<std::streamsize>(size));
    return static_cast<bool>(in);
}
void put_layer(std::ostream& out, const DeviceHostLayer& layer) {
    put_u64(out, static_cast<std::uint64_t>(layer.kv_dim));
    put_buffer(out, layer.k);
    put_buffer(out, layer.v);
    put_buffer(out, layer.window);
    put_buffer(out, layer.recurrent);
}
bool get_layer(std::istream& in, DeviceHostLayer* layer) {
    std::uint64_t kv_dim = 0;
    if (!get_u64(in, &kv_dim) || kv_dim > (1u << 20)) return false;
    layer->kv_dim = static_cast<int>(kv_dim);
    return get_buffer(in, &layer->k) && get_buffer(in, &layer->v) &&
           get_buffer(in, &layer->window) && get_buffer(in, &layer->recurrent);
}
}  // namespace

bool DeviceModel::write_host_image(std::ostream& out, const DeviceHostImage& image) {
    put_u64(out, static_cast<std::uint64_t>(image.length));
    put_u64(out, static_cast<std::uint64_t>(image.mtp_length));
    put_u64(out, static_cast<std::uint64_t>(static_cast<std::int64_t>(image.last_hidden_position)));
    put_u64(out, image.layers.size());
    for (const DeviceHostLayer& layer : image.layers) put_layer(out, layer);
    put_layer(out, image.mtp);
    put_buffer(out, image.hidden);
    put_u64(out, image.blocks.size());
    for (const auto& block : image.blocks) {
        if (!block->extent) {
            put_buffer(out, block->rows);
            continue;
        }
        const std::size_t bytes = block->extent->size() / block->extent_blocks;
        put_u64(out, bytes);
        for (std::size_t slab = 0; slab < bytes / block->slab_bytes; ++slab) {
            out.write(block->slab_data(static_cast<int>(slab)),
                      static_cast<std::streamsize>(block->slab_bytes));
        }
    }
    return static_cast<bool>(out);
}

bool DeviceModel::read_host_image(std::istream& in, DeviceHostImage* image) {
    std::uint64_t length = 0, mtp_length = 0, hidden_position = 0, layers = 0;
    if (!get_u64(in, &length) || !get_u64(in, &mtp_length) ||
        !get_u64(in, &hidden_position) || !get_u64(in, &layers) || layers > 4096) {
        return false;
    }
    DeviceHostImage loaded;
    loaded.length = static_cast<int>(length);
    loaded.mtp_length = static_cast<int>(mtp_length);
    loaded.last_hidden_position =
        static_cast<int>(static_cast<std::int64_t>(hidden_position));
    loaded.layers.resize(static_cast<std::size_t>(layers));
    for (DeviceHostLayer& layer : loaded.layers) {
        if (!get_layer(in, &layer)) return false;
    }
    std::uint64_t blocks = 0;
    if (!get_layer(in, &loaded.mtp) || !get_buffer(in, &loaded.hidden) ||
        !get_u64(in, &blocks) || blocks > (1u << 24)) {
        return false;
    }
    for (std::uint64_t i = 0; i < blocks; ++i) {
        auto block = std::make_shared<HostKvBlock>();
        if (!get_buffer(in, &block->rows)) return false;
        loaded.blocks.push_back(std::move(block));
    }
    *image = std::move(loaded);
    return true;
}

bool DeviceModel::offload_state(const DeviceModelState& source,
                                DeviceHostImage* image, bool paged_kv) const {
    return offload_copies(source, image, paged_kv, false);
}

bool DeviceModel::offload_state_async(const DeviceModelState& source,
                                      DeviceHostImage* image) const {
    if (offload_copies(source, image, true, true)) return true;
    // Copies enqueued before the failure still write into the pinned
    // destinations that the caller now discards: wait for them first.
    (void)cudaStreamSynchronize(nullptr);
    return false;
}

bool DeviceModel::sync_host_images() {
    return cudaStreamSynchronize(nullptr) == cudaSuccess;
}

bool DeviceModel::offload_copies(const DeviceModelState& source,
                                 DeviceHostImage* image, bool paged_kv,
                                 bool async) const {
    if (image == nullptr || source.failed ||
        source.layers.size() != layers_.size() || source.length < 0) {
        return false;
    }
    const bool paged = source.paged.has_value();
    if (paged &&
        (!paged_pool_geometry(config_, source.paged->pool) ||
         !source.paged->covers(source.length, 0))) {
        return false;
    }
#ifdef INSTINCT_RELOAD_TIMING
    double allocation_ms = 0, copy_ms = 0;
    std::size_t fixed_bytes = 0;
#endif
    const auto allocate_fixed = [&](runtime::cuda::PinnedBuffer& buffer, std::size_t bytes) {
#ifdef INSTINCT_RELOAD_TIMING
        const auto started = std::chrono::steady_clock::now();
#endif
#ifdef INSTINCT_PAGEABLE_ANCHORS
        const bool ok = async ? buffer.allocate(bytes) : buffer.allocate_pageable(bytes);
#else
        const bool ok = buffer.allocate(bytes);
#endif
#ifdef INSTINCT_RELOAD_TIMING
        allocation_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (ok) fixed_bytes += bytes;
#endif
        return ok;
    };
    const auto download_fixed = [&](const runtime::cuda::DeviceBuffer& buffer,
                                     runtime::cuda::PinnedBuffer& host) {
#ifdef INSTINCT_RELOAD_TIMING
        const auto started = std::chrono::steady_clock::now();
#endif
        const bool ok = buffer.download(host.data(), host.size(), async);
#ifdef INSTINCT_RELOAD_TIMING
        copy_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
#endif
        return ok;
    };
    const auto park = [&](const DeviceLayerState& from, DeviceHostLayer* to,
                          int copy_length) {
        const auto& attention = from.attention;
        to->kv_dim = 0;
        if (attention.kv_dim > 0 && copy_length > 0) {
            const std::size_t bytes = static_cast<std::size_t>(copy_length) *
                                      attention.kv_dim * sizeof(float);
            if (!to->k.allocate(bytes) || !to->v.allocate(bytes) ||
                !attention.k.download(to->k.data(), bytes, async) ||
                !attention.v.download(to->v.data(), bytes, async)) {
                return false;
            }
            to->kv_dim = attention.kv_dim;
        }
        if (const auto* gdn = from.gdn()) {
            if (!allocate_fixed(to->window, gdn->window.size()) ||
                !allocate_fixed(to->recurrent, gdn->recurrent.size()) ||
                !download_fixed(gdn->window, to->window) ||
                !download_fixed(gdn->recurrent, to->recurrent)) {
                return false;
            }
        }
        return true;
    };
    DeviceHostImage parked;
    parked.layers.resize(source.layers.size());
    for (std::size_t layer = 0; layer < source.layers.size(); ++layer) {
        if (!park(source.layers[layer], &parked.layers[layer], source.length)) {
            return false;
        }
    }
    if (paged && paged_kv &&
        !paged_kv_to_host(config_, *source.paged, source.length,
                                   &parked.layers, async)) {
        return false;
    }
    if (!park(source.mtp, &parked.mtp, source.mtp_length)) return false;
    if (source.last_hidden_position >= 0) {
        const std::size_t hidden_bytes =
            static_cast<std::size_t>(config_.embedding_length) * sizeof(float);
        if (!parked.hidden.allocate(hidden_bytes) ||
            !source.hidden_b.download(parked.hidden.data(), hidden_bytes, async)) {
            return false;
        }
    }
    parked.length = source.length;
    parked.mtp_length = source.mtp_length;
    parked.last_hidden_position = source.last_hidden_position;
#ifdef INSTINCT_RELOAD_TIMING
    std::fprintf(stderr, "GDN backup profile: bytes=%zu allocation_ms=%.6f copy_ms=%.6f async=%d\n",
                 fixed_bytes, allocation_ms, copy_ms, async ? 1 : 0);
#endif
    *image = std::move(parked);
    return true;
}

bool DeviceModel::reload_state(const DeviceHostImage& image,
                               DeviceModelState* destination) const {
    if (destination == nullptr || destination->failed ||
        destination->layers.size() != layers_.size() ||
        image.layers.size() != layers_.size() || image.length < 0) {
        return false;
    }
    const bool paged = destination->paged.has_value();
    // Blocks can only be restored into a pool.
    if (!paged && !image.blocks.empty()) return false;
    if (paged &&
        (!paged_pool_geometry(config_, destination->paged->pool) ||
         !destination->paged->covers(image.length, 0))) {
        return false;
    }
    const auto unpark = [&](const DeviceHostLayer& from, DeviceLayerState* to,
                            bool skip_attention, int copy_length) {
        if (!skip_attention && from.kv_dim > 0 && copy_length > 0) {
            if (!to->attention.reserve(copy_length, from.kv_dim, 0) ||
                !to->attention.k.upload(from.k.data(), from.k.size()) ||
                !to->attention.v.upload(from.v.data(), from.v.size())) {
                return false;
            }
        }
        if (from.window.size() > 0) {
            auto& gdn = to->overwrite_gdn();
            if (!gdn.window.reserve(from.window.size()) ||
                !gdn.recurrent.reserve(from.recurrent.size()) ||
                !gdn.window.upload(from.window.data(), from.window.size()) ||
                !gdn.recurrent.upload(from.recurrent.data(),
                                      from.recurrent.size())) {
                return false;
            }
        }
        return true;
    };
    for (std::size_t layer = 0; layer < image.layers.size(); ++layer) {
        const bool paged_layer =
            paged && destination->paged->pool->has_layer(layer);
        if (!unpark(image.layers[layer], &destination->layers[layer],
                    paged_layer, image.length)) {
            return false;
        }
    }
    // An image of blocks was copied into the pool by the paged model.
    if (paged && image.blocks.empty() &&
        !paged_kv_from_host(config_, image.layers, image.length,
                                     *destination->paged)) {
        return false;
    }
    if (!unpark(image.mtp, &destination->mtp, false, image.mtp_length)) {
        return false;
    }
    if (image.last_hidden_position >= 0) {
        if (!destination->hidden_b.reserve(image.hidden.size()) ||
            !destination->hidden_b.upload(image.hidden.data(), image.hidden.size())) {
            return false;
        }
    }
    destination->last_hidden_position = image.last_hidden_position;
    destination->length = image.length;
    destination->mtp_length = image.mtp_length;
    return true;
}

bool DeviceModel::speculative_step(const float* logits, DeviceModelState* state,
                                   DeviceSnapshot* scratch, float* next_logits,
                                   std::int32_t tokens[2], bool* accepted,
                                   std::string* error) const {
    if (logits == nullptr || state == nullptr || scratch == nullptr ||
        next_logits == nullptr || tokens == nullptr || accepted == nullptr) {
        return fail(error, "invalid speculative arguments");
    }
    if (state->failed) return fail(error, "state is invalid after a failed forward");
    if (!mtp_) return fail(error, "MTP weights are not loaded");
    if (state->length + 2 > static_cast<int>(config_.context_length)) {
        return fail(error, "sequence exceeds context_length");
    }
    if (state->paged.has_value() && !state->paged->covers(state->length, 2)) {
        return fail(error, "paged block table does not cover speculative step");
    }
    return greedy_speculative_step(*this, logits, state, scratch, next_logits, tokens,
                                   accepted, error);
}

instinct::kernel::cuda::Status DeviceModel::lm_head(const float* normed, int rows,
                                                    float* logits) const {
    return kc::linear(output_.data(), output_.type(), normed, rows,
                      static_cast<int>(config_.vocab_size),
                      static_cast<int>(config_.embedding_length), logits);
}

bool DeviceModel::decode(std::int32_t token, DeviceModelState* state, float* logits,
                         std::string* error) const {
    return run(&token, 1, state, logits != nullptr ? 1 : 0, logits, error);
}

bool DeviceModel::mtp_decode(std::int32_t token, DeviceModelState* state, float* logits,
                             std::string* error) const {
    if (!mtp_) return fail(error, "MTP weights are not loaded");
    if (state == nullptr || logits == nullptr) {
        return fail(error, "invalid state or logits");
    }
    if (state->failed) return fail(error, "state is invalid after a failed forward");
    const int hidden = static_cast<int>(config_.embedding_length);
    const int vocab = static_cast<int>(config_.vocab_size);
    const int context = static_cast<int>(config_.context_length);
    if (token < 0 || token >= vocab) {
        return fail(error, "token out of range: " + std::to_string(token));
    }
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(hidden) * sizeof(float);
    if (state->last_hidden_position != state->length - 1 ||
        state->hidden_b.size() < hidden_bytes) {
        return fail(error, "MTP needs the hidden state of the last token");
    }
    if (state->length >= context) {
        return fail(error, "sequence exceeds context_length");
    }
    if (state->mtp_length >= context) return fail(error, "MTP cache is full");
    if (!state->mtp_embedding.reserve(hidden_bytes) ||
        !state->mtp_concat.reserve(2 * hidden_bytes) ||
        !state->tokens.reserve(sizeof(token)) ||
        !state->logits.reserve(static_cast<std::size_t>(vocab) * sizeof(float))) {
        return fail(error, "cannot reserve MTP buffers");
    }
    if (!state->tokens.upload(&token, sizeof(token))) {
        return fail(error, "cannot upload MTP token");
    }

    runtime::cuda::DeferredFreeScope deferred_frees;
    kc::DeferSync defer;
    // A failed draft keeps the main state valid: mtp_length is not advanced, so
    // the next attempt overwrites the same draft KV row.
    const auto failed_mtp = [&](const char* message) {
        (void)defer.finish(kc::Status::Error);
        runtime::cuda::flush_deferred_frees();
        return fail(error, message);
    };
    float* embedding = static_cast<float*>(state->mtp_embedding.data());
    float* concat = static_cast<float*>(state->mtp_concat.data());
    const float* last_hidden = static_cast<const float*>(state->hidden_b.data());
    kc::Status status = kc::embedding_lookup(
        embedding_.data(), embedding_.type(),
        static_cast<const std::int32_t*>(state->tokens.data()), 1, hidden, embedding);
    if (status != kc::Status::Ok) return failed_mtp("MTP embedding failed");
    status = kc::rms_norm(embedding, static_cast<const float*>(mtp_->enorm.data()), 1,
                          hidden, config_.rms_epsilon, concat);
    if (status != kc::Status::Ok) return failed_mtp("MTP enorm failed");
    status = kc::rms_norm(last_hidden, static_cast<const float*>(mtp_->hnorm.data()), 1,
                          hidden, config_.rms_epsilon, concat + hidden);
    if (status != kc::Status::Ok) return failed_mtp("MTP hnorm failed");
    status = kc::linear(mtp_->eh_proj.data(), mtp_->eh_proj.type(), concat, 1, hidden,
                        2 * hidden, embedding);
    if (status != kc::Status::Ok) return failed_mtp("MTP eh_proj failed");
    status = run_device_layer<false>(config_, mtp_->block, rope_, embedding, 1,
                              state->mtp_length,
                              &state->mtp, &state->attention_workspace,
                              &state->gdn_workspace, &state->mlp_workspace, embedding,
                              embedding, state->length);
    if (status != kc::Status::Ok) return failed_mtp("MTP block failed");
    status = kc::rms_norm(embedding,
                          static_cast<const float*>(mtp_->shared_head_norm.data()), 1,
                          hidden, config_.rms_epsilon, concat);
    if (status != kc::Status::Ok) return failed_mtp("MTP head norm failed");
    status = lm_head(concat, 1, static_cast<float*>(state->logits.data()));
    if (status != kc::Status::Ok) return failed_mtp("MTP head failed");
    status = defer.finish(status);
    runtime::cuda::flush_deferred_frees();
    if (status != kc::Status::Ok) return fail(error, "CUDA MTP execution failed");
    if (!state->logits.download(logits,
                                static_cast<std::size_t>(vocab) * sizeof(float))) {
        return fail(error, "cannot download MTP logits");
    }
    ++state->mtp_length;
    return true;
}
}  // namespace instinct::models::qwen38::cuda
