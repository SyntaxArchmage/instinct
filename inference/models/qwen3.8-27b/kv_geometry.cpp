#include "qwen3.8-27b/kv_geometry.h"

#include "error.h"
#include "qwen3.8-27b/full_attention.h"
#include "qwen3.8-27b/gdn.h"
#include "qwen3.8-27b/weights.h"

namespace instinct::models::qwen38 {
namespace {
using detail::reject;
}  // namespace

std::optional<KvGeometry> kv_geometry(const Config& config, std::string* error) {
    const std::uint32_t main_layers = main_layer_count(config);
    if (main_layers == 0) return reject(error, "config has no main layers");
    // Both shapes come from the modules that allocate them: the attention row
    // and the GDN state are not re-derived here, so a change to either reaches
    // the cache sizing and the allocator from one place.
    const auto attention = attention_geometry(config, error);
    if (!attention) return std::nullopt;
    const auto gdn = gdn_state_shape(config, error);
    if (!gdn) return std::nullopt;

    KvGeometry geometry;
    for (std::uint32_t layer = 0; layer < main_layers; ++layer) {
        if (is_full_attention_layer(config, layer)) {
            ++geometry.full_attention_layers;
        } else {
            ++geometry.gdn_layers;
        }
    }
    if (geometry.full_attention_layers == 0) {
        return reject(error, "config has no full-attention layer");
    }

    geometry.bytes_per_token =
        attention->kv_bytes_per_token * geometry.full_attention_layers;
    // One draft layer's cache, if the model has an MTP head.
    geometry.mtp_bytes_per_token =
        config.nextn_predict_layers == 0 ? 0 : attention->kv_bytes_per_token;

    // Independent of context: a sequence pays this before generating anything.
    geometry.gdn_state_bytes =
        (gdn->window_values + gdn->recurrent_values) * sizeof(float) *
        geometry.gdn_layers;
    return geometry;
}

std::optional<KvBudget> kv_budget(const KvGeometry& geometry,
                                  std::int64_t bytes_budget, int block_tokens,
                                  std::int32_t max_sequences,
                                  std::uint32_t mtp_tokens) {
    if (block_tokens <= 0 || max_sequences <= 0) return std::nullopt;
    const std::int64_t per_block =
        static_cast<std::int64_t>(geometry.bytes_per_token) * block_tokens;
    if (per_block <= 0) return std::nullopt;

    // Every concurrent sequence pays its fixed state (the GDN conv ring and
    // recurrent state, plus however many MTP tokens its draft cache holds)
    // before it generates anything, and that state is not paged. It comes out
    // of the budget first: a pool sized without it would promise memory that
    // another sequence's state already took.
    const std::int64_t mtp = static_cast<std::int64_t>(geometry.mtp_bytes_per_token) *
                             mtp_tokens;
    const std::int64_t fixed = static_cast<std::int64_t>(geometry.gdn_state_bytes) + mtp;
    if (fixed <= 0) return std::nullopt;
    const std::int64_t reserved = fixed * max_sequences;
    if (bytes_budget <= reserved) return std::nullopt;

    const std::int64_t pool = bytes_budget - reserved;
    // Zero blocks means no sequence can hold even one prompt token: refuse
    // rather than hand back a pool that only fails later, less clearly.
    if (pool < per_block) return std::nullopt;
    return KvBudget{pool, pool / per_block};
}
}  // namespace instinct::models::qwen38
