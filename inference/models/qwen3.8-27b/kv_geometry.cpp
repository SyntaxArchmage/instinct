#include "qwen3.8-27b/kv_geometry.h"

#include "error.h"
#include "qwen3.8-27b/gdn.h"
#include "qwen3.8-27b/weights.h"

namespace instinct::models::qwen38 {
namespace {
using detail::reject;
}  // namespace

std::optional<KvGeometry> kv_geometry(const Config& config, std::string* error) {
    const std::uint32_t main_layers = main_layer_count(config);
    if (main_layers == 0) return reject(error, "config has no main layers");
    if (config.head_count_kv == 0 || config.key_length == 0) {
        return reject(error, "config has no attention head width");
    }
    // full_attention_block writes K and V into rows of width head_count_kv *
    // key_length, so a V width that disagrees with it would size the cache off
    // the wrong number.
    if (config.value_length != config.key_length) {
        return reject(error, "value_length differs from key_length");
    }
    // The GDN shape comes from its own module: the same numbers gdn_block uses
    // to allocate, not a second copy of the formula.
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

    const std::size_t kv_row =
        static_cast<std::size_t>(config.head_count_kv) * config.key_length;
    const std::size_t per_layer = 2 * kv_row * sizeof(float);  // K and V
    geometry.bytes_per_token = per_layer * geometry.full_attention_layers;
    geometry.mtp_bytes_per_token =
        config.nextn_predict_layers == 0 ? 0 : per_layer;  // one draft layer

    // Independent of context: a sequence pays this before generating anything.
    geometry.gdn_state_bytes =
        (gdn->window_values + gdn->recurrent_values) * sizeof(float) *
        geometry.gdn_layers;
    return geometry;
}

std::int64_t blocks_for_budget(const KvGeometry& geometry, std::int64_t bytes_budget,
                               int block_tokens) {
    const std::int64_t per_block =
        static_cast<std::int64_t>(geometry.bytes_per_token) * block_tokens;
    if (per_block <= 0 || bytes_budget <= 0) return 0;
    return bytes_budget / per_block;
}
}  // namespace instinct::models::qwen38