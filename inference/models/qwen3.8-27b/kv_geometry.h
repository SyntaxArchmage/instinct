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

// The split of one KV byte budget into what the running sequences need and
// what the block pool may hold. The two are separate budgets that must add up:
// the block pool only ever holds paged rows, while every live sequence also
// owns unpaged fixed state (GDN, and the MTP cache if it drafts).
struct KvBudget {
    // What is left for paged KV once the sequence cap's fixed state is set
    // aside. The caller's budget minus this is the fixed state; it is not a
    // field because the caller already knows both of its inputs.
    std::int64_t pool_bytes = 0;
    // Whole blocks that pool holds. Always at least one, or the budget is
    // refused: a pool that cannot hold one prompt token is not a budget.
    std::int64_t blocks = 0;
};

// nullopt when the budget cannot afford the sequence cap's fixed state plus one
// block -- the caller must refuse rather than start a server that cannot admit
// a request. `mtp_tokens` is how many draft tokens a sequence's MTP cache may
// hold; 0 when the request path never drafts.
std::optional<KvBudget> kv_budget(const KvGeometry& geometry,
                                  std::int64_t bytes_budget, int block_tokens,
                                  std::int32_t max_sequences,
                                  std::uint32_t mtp_tokens = 0);
}  // namespace instinct::models::qwen38
