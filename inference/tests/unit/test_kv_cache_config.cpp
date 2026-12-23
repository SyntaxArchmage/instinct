#include "runtime/kv_cache_config.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

using instinct::runtime::KvBackend;
using instinct::runtime::KvCacheConfig;
using instinct::runtime::load_kv_cache_config;

namespace {

int failures = 0;

#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::cerr << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
            ++failures;                                                \
        }                                                              \
    } while (0)

std::string write_temp(const std::string& name, const std::string& text) {
    const std::string path = "/tmp/" + name;
    std::ofstream out(path, std::ios::binary);
    out << text;
    return path;
}

void check_minimal_file_uses_defaults() {
    const auto path = write_temp("kvcfg-minimal.json",
                                 R"({"schema": "kv-cache-config.v1"})");
    KvCacheConfig config;
    std::string error;
    CHECK(load_kv_cache_config(path, &config, &error));
    CHECK(config.backend == KvBackend::ContiguousSnapshot);
    CHECK(config.shared_prefix_snapshot && !config.pending_dedup &&
          !config.semantic_pin && !config.persist);
    CHECK(config.prefix_checkpoint_tokens == 0);
    CHECK(!config.idle_prefetch);
}

void check_full_file_is_parsed() {
    const auto path = write_temp(
        "kvcfg-full.json",
        R"({"schema": "kv-cache-config.v1", "backend": "paged_radix",
            "kv_tier": "f32", "schedule_policy": "lpm", "prefill_chunk": 256, "prefix_checkpoint_tokens": 512,
            "shared_prefix_snapshot": true, "cache_generated_tokens": true,
            "async_offload": true, "pending_dedup": true,
            "semantic_pin": true, "persist": true,
            "persist_path": "/tmp/kv.bin"})");
    KvCacheConfig config;
    std::string error;
    CHECK(load_kv_cache_config(path, &config, &error));
    CHECK(config.backend == KvBackend::PagedRadix);
    CHECK(config.prefill_chunk == 256);
    CHECK(config.prefix_checkpoint_tokens == 512);
    CHECK(config.schedule_policy == instinct::runtime::SchedulePolicy::Lpm);
    CHECK(config.shared_prefix_snapshot && config.cache_generated_tokens &&
          config.async_offload &&
          config.pending_dedup &&
          config.semantic_pin && config.persist);
    const std::string text = instinct::runtime::kv_cache_config_json(config);
    CHECK(text.find("\"prefix_checkpoint_tokens\": 512") != std::string::npos);
}

void check_host_tier_is_parsed() {
    const auto path = write_temp(
        "kvcfg-host.json",
        R"({"schema": "kv-cache-config.v1", "kv_tier": "host_offload",
            "host_cache_tokens": 65536, "idle_prefetch": true})");
    KvCacheConfig config;
    std::string error;
    CHECK(load_kv_cache_config(path, &config, &error));
    CHECK(config.kv_tier == instinct::runtime::KvTier::HostOffload);
    CHECK(config.host_cache_tokens == 65536);
    CHECK(config.idle_prefetch);
    CHECK(instinct::runtime::kv_cache_config_json(config).find("\"idle_prefetch\": true") !=
          std::string::npos);
    CHECK(!load_kv_cache_config(write_temp("kvcfg-prefetch-bad.json",
        R"({"schema": "kv-cache-config.v1", "idle_prefetch": 1})"), &config, &error));
}

void check_bad_integer_fields_are_rejected() {
    struct BadField {
        const char* key;
        const char* value;
    };
    const BadField bad[] = {
        {"host_cache_tokens", "0"}, {"prefill_chunk", "0"},
        {"host_cache_tokens", "-5"}, {"prefill_chunk", "-5"},
        {"prefix_checkpoint_tokens", "-5"},
        {"host_cache_tokens", "1.5"}, {"prefill_chunk", "1.5"},
        {"prefix_checkpoint_tokens", "1.5"},
        {"host_cache_tokens", "\"many\""}, {"prefill_chunk", "\"many\""},
        {"prefix_checkpoint_tokens", "\"many\""},
    };
    for (const BadField& field : bad) {
        const auto path = write_temp(
            "kvcfg-numbad.json",
            std::string(R"({"schema": "kv-cache-config.v1", ")") + field.key +
                "\": " + field.value + "}");
        KvCacheConfig config;
        std::string error;
        CHECK(!load_kv_cache_config(path, &config, &error));
    }
}

void check_unknown_schedule_policy_is_rejected() {
    const auto path = write_temp("kvcfg-policy.json",
                                 R"({"schema": "kv-cache-config.v1", "schedule_policy": "random"})");
    KvCacheConfig config;
    std::string error;
    CHECK(!load_kv_cache_config(path, &config, &error));
}

void check_persist_needs_a_path() {
    const auto path = write_temp("kvcfg-persist.json",
                                 R"({"schema": "kv-cache-config.v1", "persist": true})");
    KvCacheConfig config;
    std::string error;
    CHECK(!load_kv_cache_config(path, &config, &error));
    CHECK(error.find("persist_path") != std::string::npos);
}

void check_unknown_key_is_rejected() {
    const auto path = write_temp(
        "kvcfg-typo.json",
        R"({"schema": "kv-cache-config.v1", "pending_dedupp": true})");
    KvCacheConfig config;
    std::string error;
    CHECK(!load_kv_cache_config(path, &config, &error));
    CHECK(error.find("pending_dedupp") != std::string::npos);
}

void check_wrong_schema_is_rejected() {
    const auto path = write_temp("kvcfg-schema.json",
                                 R"({"schema": "kv-cache-config.v9"})");
    KvCacheConfig config;
    std::string error;
    CHECK(!load_kv_cache_config(path, &config, &error));
}

void check_malformed_json_is_rejected() {
    const auto path = write_temp("kvcfg-bad.json", R"({"schema": )");
    KvCacheConfig config;
    std::string error;
    CHECK(!load_kv_cache_config(path, &config, &error));
}

void check_missing_file_is_rejected() {
    KvCacheConfig config;
    std::string error;
    CHECK(!load_kv_cache_config("/tmp/kvcfg-does-not-exist.json", &config, &error));
}

}  // namespace

int main() {
    check_unknown_schedule_policy_is_rejected();
    check_persist_needs_a_path();
    check_host_tier_is_parsed();
    check_bad_integer_fields_are_rejected();
    check_minimal_file_uses_defaults();
    check_full_file_is_parsed();
    check_unknown_key_is_rejected();
    check_wrong_schema_is_rejected();
    check_malformed_json_is_rejected();
    check_missing_file_is_rejected();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "kv_cache_config: ok\n";
    return 0;
}
