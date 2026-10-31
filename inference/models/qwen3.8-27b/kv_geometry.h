#pragma once

#include "qwen3.8-27b/config.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace instinct::models::qwen38 {
// How much memory one sequence's KV costs this model, and how many paged blocks
// that buys. The scheduler cannot size its block pool without this: `BlockManager`
// takes a block count, and the per-block byte size is a model property, not the
// scheduler's (see docs/design/11).
//
// Full attention stores K and V at f32 per token; GDN keeps a fixed recurrent
// state that does not grow with context, which is why long contexts on this
// model cost far less than a dense 64-layer cache would.
struct KvGeometry {
    std::uint32_t full_attention_layers = 0;  // main layers with a KV cache
    std::uint32_t gdn_layers = 0;             // main layers with recurrent state
    // K+V for every full-attention main layer, per token.
    std::size_t bytes_per_token = 0;
    // One MTP draft layer's K+V per token; 0 when the model has no MTP head.
    // The MTP cache is per-sequence, so a state can hold this on top.
    std::size_t mtp_bytes_per_token = 0;
    // Conv ring plus recurrent state for every GDN main layer. Independent of
    // context: this is what a sequence pays before it has generated anything.
    std::size_t gdn_state_bytes = 0;
};

// Derives the geometry from the parsed config. nullopt with `error` when the
// config cannot describe a cache (zero head width, no full-attention layer).
std::optional<KvGeometry> kv_geometry(const Config& config,
                                      std::string* error = nullptr);

// How many blocks of `block_tokens` tokens fit a `bytes_budget` slice of KV, at
// the main layers only. Blocks are whole, so this rounds down: a budget that
// cannot hold one block buys none, and the caller must refuse rather than admit
// a sequence it cannot keep.
std::int64_t blocks_for_budget(const KvGeometry& geometry, std::int64_t bytes_budget,
                               int block_tokens);
}  // namespace instinct::models::qwen38