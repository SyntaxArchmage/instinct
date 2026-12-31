#pragma once

#include <cstdint>
#include <string>

// KV cache backend and mechanism switches, loaded from a JSON file. See
// docs/design/23-kv-cache-backend-config.md. Defaults are the server's built-in
// policy: the whole-session PrefillCache, with shared_prefix_snapshot on, so a
// missing config file is never required.
namespace instinct::runtime {

enum class KvBackend { ContiguousSnapshot, PagedRadix };
enum class KvTier { F32, HostOffload };
// Which waiting request the executor takes next: arrival order, or the one whose
// prompt matches the most cached tokens (SGLang's longest-prefix-match policy).
enum class SchedulePolicy { Fcfs, Lpm };

struct KvCacheConfig {
    KvBackend backend = KvBackend::ContiguousSnapshot;
    // Prompt tokens per prefill forward. 0 keeps the server's --prefill-chunk.
    // Recorded with the config because the engine's prefill numerics depend on
    // the chunk split, and a cache hit changes where the suffix is split.
    std::uint32_t prefill_chunk = 0;
    // Every N prompt tokens during a prefill, snapshot the prefix as a cache
    // entry so later requests can reuse a shared prefix at that boundary.
    // 0 disables periodic checkpoints.
    std::uint32_t prefix_checkpoint_tokens = 0;
    SchedulePolicy schedule_policy = SchedulePolicy::Fcfs;
    // Snapshot the prefix a request shares with a stored prompt, so later
    // sessions with the same system prompt or tools start from it. On by default.
    bool shared_prefix_snapshot = true;
    // Demotions to the host tier only enqueue their device-to-host copies. The
    // executor waits only when a parked entry is dropped or the cache is saved.
    // Needs kv_tier host_offload to do anything.
    bool async_offload = false;
    bool idle_prefetch = false;
    // While idle, copy to the host tier the cached prompts next in line for
    // demotion, up to this many tokens, so that demoting them copies nothing.
    // 0 is off. No effect without kv_tier host_offload.
    std::uint32_t preclean_tokens = 32768;
    // Run a prompt chunk in the same forward as the decodes it is scheduled
    // with. Paged backend with prefill_chunk set.
    bool mixed_prefill = false;
    // After a request finishes, cache its prompt plus the tokens it generated,
    // so the next turn (which repeats them) starts from there.
    bool cache_generated_tokens = false;
    bool pending_dedup = false;
    bool semantic_pin = false;
    KvTier kv_tier = KvTier::F32;
    // Device memory the paged_radix pool leaves free for activations and for the
    // recurrent states of cached entries. The pool takes the rest.
    std::uint32_t paged_reserve_mib = 8192;
    // Experimental, and not faithful: let a request start from the state of a
    // cached prompt that differs from it in at most this many tokens. Outputs
    // can then follow the other prompt's values. 0 disables it.
    std::uint32_t approx_reuse_mismatches = 0;
    // Prompt tokens the host tier may hold when kv_tier is host_offload.
    std::uint32_t host_cache_tokens = 524288;
    // Save the prompt cache here on shutdown and restore it at startup.
    // Needs kv_tier host_offload (restored entries land in the host tier).
    bool persist = false;
    std::string persist_path;
};

// Parses a `kv-cache-config.v1` JSON document. Returns false and sets `error`
// on a read failure, malformed JSON, a wrong schema, an unknown key, or an
// unknown value. Unknown keys are rejected so typos in an ablation config
// cannot silently fall back to a default.
bool load_kv_cache_config(const std::string& path, KvCacheConfig* out,
                          std::string* error);

// The canonical JSON text of a config, written next to each result so a
// measurement can always be traced to the exact switches that produced it.
std::string kv_cache_config_json(const KvCacheConfig& config);

}  // namespace instinct::runtime
