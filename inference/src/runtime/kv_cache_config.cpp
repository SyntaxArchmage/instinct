#include "runtime/kv_cache_config.h"

#include <cJSON.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

namespace instinct::runtime {
namespace {

constexpr const char* kSchema = "kv-cache-config.v1";

bool fail(std::string* error, const std::string& message) {
    if (error != nullptr) *error = message;
    return false;
}

bool read_file(const std::string& path, std::string* text, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail(error, "cannot open " + path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    *text = buffer.str();
    return true;
}

bool read_bool(const cJSON* item, const char* key, bool* out, std::string* error) {
    if (!cJSON_IsBool(item)) return fail(error, std::string(key) + " must be true or false");
    *out = cJSON_IsTrue(item) != 0;
    return true;
}

bool read_string(const cJSON* item, const char* key, std::string* out, std::string* error) {
    if (!cJSON_IsString(item) || item->valuestring == nullptr) {
        return fail(error, std::string(key) + " must be a string");
    }
    *out = item->valuestring;
    return true;
}

bool read_uint32(const cJSON* item, const char* key, std::uint32_t minimum,
                 std::uint32_t maximum, std::uint32_t* out, std::string* error) {
    if (!cJSON_IsNumber(item) || item->valuedouble < static_cast<double>(minimum) ||
        item->valuedouble > static_cast<double>(maximum) ||
        item->valuedouble != static_cast<double>(
            static_cast<std::uint32_t>(item->valuedouble))) {
        return fail(error, std::string(key) + " must be an integer in [" +
                               std::to_string(minimum) + ", " +
                               std::to_string(maximum) + "]");
    }
    *out = static_cast<std::uint32_t>(item->valuedouble);
    return true;
}

std::string json_escape(const std::string& text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += c;
    }
    return out;
}

}  // namespace

bool load_kv_cache_config(const std::string& path, KvCacheConfig* out,
                          std::string* error) {
    std::string text;
    if (!read_file(path, &text, error)) return false;

    cJSON* root = cJSON_ParseWithLength(text.data(), text.size());
    if (root == nullptr) {
        const char* at = cJSON_GetErrorPtr();
        std::string where = at != nullptr ? " near: " + std::string(at, at + std::min<std::size_t>(20, std::strlen(at))) : "";
        return fail(error, "malformed JSON in " + path + where);
    }
    if (!cJSON_IsObject(root)) {
        cJSON_Delete(root);
        return fail(error, "top level of " + path + " must be an object");
    }

    KvCacheConfig config;
    bool ok = true;
    std::string message;

    const cJSON* schema = cJSON_GetObjectItemCaseSensitive(root, "schema");
    std::string schema_text;
    ok = read_string(schema, "schema", &schema_text, &message);
    if (ok && schema_text != kSchema) {
        ok = fail(&message, "unsupported schema '" + schema_text + "', expected " + kSchema);
    }

    cJSON* item = nullptr;
    cJSON_ArrayForEach(item, root) {
        const char* key = item->string;
        if (key == nullptr) continue;
        const std::string name = key;
        if (name == "schema") continue;
        if (name == "backend") {
            std::string value;
            ok = ok && read_string(item, "backend", &value, &message);
            if (ok && value == "contiguous_snapshot") {
                config.backend = KvBackend::ContiguousSnapshot;
            } else if (ok && value == "paged_radix") {
                config.backend = KvBackend::PagedRadix;
            } else if (ok) {
                ok = fail(&message, "unknown backend '" + value + "'");
            }
        } else if (name == "kv_tier") {
            std::string value;
            ok = ok && read_string(item, "kv_tier", &value, &message);
            if (ok && value == "f32") {
                config.kv_tier = KvTier::F32;
            } else if (ok && value == "host_offload") {
                config.kv_tier = KvTier::HostOffload;
            } else if (ok) {
                ok = fail(&message, "unknown kv_tier '" + value + "'");
            }
        } else if (name == "schedule_policy") {
            std::string value;
            ok = ok && read_string(item, "schedule_policy", &value, &message);
            if (ok && value == "fcfs") {
                config.schedule_policy = SchedulePolicy::Fcfs;
            } else if (ok && value == "lpm") {
                config.schedule_policy = SchedulePolicy::Lpm;
            } else if (ok) {
                ok = fail(&message, "unknown schedule_policy '" + value + "'");
            }
        } else if (name == "prefill_chunk") {
            ok = ok && read_uint32(item, "prefill_chunk", 1, 1048576,
                                   &config.prefill_chunk, &message);
        } else if (name == "prefix_checkpoint_tokens") {
            ok = ok && read_uint32(item, "prefix_checkpoint_tokens", 0, 1048576,
                                   &config.prefix_checkpoint_tokens, &message);
        } else if (name == "host_cache_tokens") {
            ok = ok && read_uint32(item, "host_cache_tokens", 1, 4294967295u,
                                   &config.host_cache_tokens, &message);
        } else if (name == "paged_reserve_mib") {
            ok = ok && read_uint32(item, "paged_reserve_mib", 0, 1048576,
                                   &config.paged_reserve_mib, &message);
        } else if (name == "approx_reuse_mismatches") {
            ok = ok && read_uint32(item, "approx_reuse_mismatches", 0, 64,
                                   &config.approx_reuse_mismatches, &message);
        } else if (name == "cache_generated_tokens") {
            ok = ok && read_bool(item, "cache_generated_tokens",
                                 &config.cache_generated_tokens, &message);
        } else if (name == "shared_prefix_snapshot") {
            ok = ok && read_bool(item, "shared_prefix_snapshot",
                                 &config.shared_prefix_snapshot, &message);
        } else if (name == "async_offload") {
            ok = ok && read_bool(item, "async_offload", &config.async_offload, &message);
        } else if (name == "idle_prefetch") {
            ok = ok && read_bool(item, "idle_prefetch", &config.idle_prefetch, &message);
        } else if (name == "mixed_prefill") {
            ok = ok && read_bool(item, "mixed_prefill", &config.mixed_prefill, &message);
        } else if (name == "preclean_tokens") {
            ok = ok && read_uint32(item, "preclean_tokens", 0, 1u << 30,
                                   &config.preclean_tokens, &message);
        } else if (name == "pending_dedup") {
            ok = ok && read_bool(item, "pending_dedup", &config.pending_dedup, &message);
        } else if (name == "semantic_pin") {
            ok = ok && read_bool(item, "semantic_pin", &config.semantic_pin, &message);
        } else if (name == "persist_path") {
            ok = ok && read_string(item, "persist_path", &config.persist_path, &message);
        } else if (name == "persist") {
            ok = ok && read_bool(item, "persist", &config.persist, &message);
        } else {
            ok = fail(&message, "unknown key '" + name + "'");
        }
        if (!ok) break;
    }

    cJSON_Delete(root);
    if (ok && config.persist && config.persist_path.empty()) {
        ok = fail(&message, "persist needs persist_path");
    }
    if (!ok) return fail(error, message + " (in " + path + ")");
    *out = config;
    return true;
}

std::string kv_cache_config_json(const KvCacheConfig& config) {
    const char* backend = config.backend == KvBackend::PagedRadix ? "paged_radix"
                                                                  : "contiguous_snapshot";
    const char* tier = config.kv_tier == KvTier::HostOffload ? "host_offload" : "f32";
    std::ostringstream out;
    out << "{\n"
        << "  \"schema\": \"" << kSchema << "\",\n"
        << "  \"backend\": \"" << backend << "\",\n"
        << "  \"kv_tier\": \"" << tier << "\",\n"
        << "  \"schedule_policy\": \""
        << (config.schedule_policy == SchedulePolicy::Lpm ? "lpm" : "fcfs") << "\",\n"
        << "  \"prefill_chunk\": " << config.prefill_chunk << ",\n"
        << "  \"prefix_checkpoint_tokens\": "
        << config.prefix_checkpoint_tokens << ",\n"
        << "  \"host_cache_tokens\": " << config.host_cache_tokens << ",\n"
        << "  \"paged_reserve_mib\": " << config.paged_reserve_mib << ",\n"
        << "  \"approx_reuse_mismatches\": " << config.approx_reuse_mismatches << ",\n"
        << "  \"cache_generated_tokens\": " << (config.cache_generated_tokens ? "true" : "false") << ",\n"
        << "  \"shared_prefix_snapshot\": " << (config.shared_prefix_snapshot ? "true" : "false") << ",\n"
        << "  \"async_offload\": " << (config.async_offload ? "true" : "false") << ",\n"
        << "  \"idle_prefetch\": " << (config.idle_prefetch ? "true" : "false") << ",\n"
        << "  \"preclean_tokens\": " << config.preclean_tokens << ",\n"
        << "  \"mixed_prefill\": " << (config.mixed_prefill ? "true" : "false") << ",\n"
        << "  \"pending_dedup\": " << (config.pending_dedup ? "true" : "false") << ",\n"
        << "  \"semantic_pin\": " << (config.semantic_pin ? "true" : "false") << ",\n"
        << "  \"persist_path\": \"" << json_escape(config.persist_path) << "\",\n"
        << "  \"persist\": " << (config.persist ? "true" : "false") << "\n"
        << "}\n";
    return out.str();
}

}  // namespace instinct::runtime
