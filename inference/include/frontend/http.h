#pragma once

#include "frontend/parse.h"
#include "frontend/types.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace instinct::frontend {
// Route decision for the internal HTTP server, kept out of the socket loop so it
// can be tested without a listener.
enum class Route {
    Health,
    Generate,
    NotFound,
    MethodNotAllowed,
};

inline Route route_request(std::string_view path, std::string_view method) {
    if (path == "/health") {
        return method == "GET" ? Route::Health : Route::MethodNotAllowed;
    }
    if (path == "/generate") {
        return (method == "GET" || method == "POST") ? Route::Generate
                                                     : Route::MethodNotAllowed;
    }
    return Route::NotFound;
}

// Query-driven token-ID protocol for the internal HTTP/SSE server:
//   /generate?tokens=1,2,3&max_new_tokens=8&stream=1
// Values are plain (no percent-decoding); this is not the OpenAI schema yet.
struct GenerateQuery {
    std::vector<std::int32_t> tokens;
    int max_new_tokens = 1;
    std::int32_t eos_token = -1;
    SamplingParams sampling;
    bool stream = false;
};

inline std::optional<GenerateQuery> parse_generate_query(std::string_view query,
                                                         std::int32_t default_eos,
                                                         std::string* error) {
    GenerateQuery result;
    result.eos_token = default_eos;
    result.sampling.temperature = 0.0f;
    bool tokens_seen = false;
    bool max_seen = false;
    bool eos_seen = false;
    bool temperature_seen = false;
    bool top_k_seen = false;
    bool top_p_seen = false;
    bool seed_seen = false;
    bool penalty_last_n_seen = false;
    bool penalty_repeat_seen = false;
    bool penalty_freq_seen = false;
    bool penalty_present_seen = false;
    bool stream_seen = false;

    auto fail = [&](const char* message) {
        if (error != nullptr) *error = message;
        return std::nullopt;
    };
    std::size_t begin = 0;
    while (begin < query.size()) {
        const std::size_t amp = query.find('&', begin);
        const std::string_view pair =
            query.substr(begin, amp == std::string_view::npos ? query.size() - begin
                                                              : amp - begin);
        const std::size_t eq = pair.find('=');
        if (eq == std::string_view::npos) return fail("query entry without '='");
        const std::string_view key = pair.substr(0, eq);
        const std::string_view value = pair.substr(eq + 1);

        if (key == "tokens") {
            if (tokens_seen) return fail("duplicate tokens");
            tokens_seen = true;
            if (!parse_tokens(value, &result.tokens)) return fail("invalid tokens");
        } else if (key == "max_new_tokens") {
            if (max_seen) return fail("duplicate max_new_tokens");
            max_seen = true;
            long parsed = 0;
            if (!parse_integer(value, 1, 1 << 20, &parsed)) {
                return fail("invalid max_new_tokens");
            }
            result.max_new_tokens = static_cast<int>(parsed);
        } else if (key == "eos") {
            if (eos_seen) return fail("duplicate eos");
            eos_seen = true;
            long parsed = 0;
            if (!parse_integer(value, -1,
                                       std::numeric_limits<std::int32_t>::max(), &parsed)) {
                return fail("invalid eos");
            }
            result.eos_token = static_cast<std::int32_t>(parsed);
        } else if (key == "temperature") {
            if (temperature_seen) return fail("duplicate temperature");
            temperature_seen = true;
            double parsed = 0.0;
            if (!parse_float(value, 0.0, 1e6, &parsed)) {
                return fail("invalid temperature");
            }
            result.sampling.temperature = static_cast<float>(parsed);
        } else if (key == "top_k") {
            if (top_k_seen) return fail("duplicate top_k");
            top_k_seen = true;
            long parsed = 0;
            if (!parse_integer(value, 0, 1 << 20, &parsed)) {
                return fail("invalid top_k");
            }
            result.sampling.top_k = static_cast<int>(parsed);
        } else if (key == "top_p") {
            if (top_p_seen) return fail("duplicate top_p");
            top_p_seen = true;
            double parsed = 0.0;
            if (!parse_float(value, 0.0, 1.0, &parsed) || parsed <= 0.0) {
                return fail("invalid top_p");
            }
            result.sampling.top_p = static_cast<float>(parsed);
        } else if (key == "seed") {
            if (seed_seen) return fail("duplicate seed");
            seed_seen = true;
            if (!parse_unsigned(value, &result.sampling.seed)) {
                return fail("invalid seed");
            }
        } else if (key == "penalty_last_n") {
            if (penalty_last_n_seen) return fail("duplicate penalty_last_n");
            penalty_last_n_seen = true;
            long parsed = 0;
            if (!parse_integer(value, 0, 1 << 20, &parsed)) {
                return fail("invalid penalty_last_n");
            }
            result.sampling.penalty_last_n = static_cast<int>(parsed);
        } else if (key == "penalty_repeat") {
            if (penalty_repeat_seen) return fail("duplicate penalty_repeat");
            penalty_repeat_seen = true;
            double parsed = 0.0;
            if (!parse_float(value, 0.0, 1e6, &parsed) || parsed <= 0.0) {
                return fail("invalid penalty_repeat");
            }
            result.sampling.penalty_repeat = static_cast<float>(parsed);
        } else if (key == "penalty_freq") {
            if (penalty_freq_seen) return fail("duplicate penalty_freq");
            penalty_freq_seen = true;
            double parsed = 0.0;
            if (!parse_float(value, -1e6, 1e6, &parsed)) {
                return fail("invalid penalty_freq");
            }
            result.sampling.penalty_freq = static_cast<float>(parsed);
        } else if (key == "penalty_present") {
            if (penalty_present_seen) return fail("duplicate penalty_present");
            penalty_present_seen = true;
            double parsed = 0.0;
            if (!parse_float(value, -1e6, 1e6, &parsed)) {
                return fail("invalid penalty_present");
            }
            result.sampling.penalty_present = static_cast<float>(parsed);
        } else if (key == "stream") {
            if (stream_seen) return fail("duplicate stream");
            stream_seen = true;
            long parsed = 0;
            if (!parse_integer(value, 0, 1, &parsed)) return fail("invalid stream");
            result.stream = parsed != 0;
        } else {
            return fail("unknown query key");
        }

        if (amp == std::string_view::npos) break;
        begin = amp + 1;
        if (begin == query.size()) return fail("empty query entry");
    }
    if (!tokens_seen) return fail("missing tokens");
    return result;
}

inline void append_float(std::string& out, float value) {
    char buffer[32];
    const int length = std::snprintf(buffer, sizeof buffer, "%.9g",
                                     static_cast<double>(value));
    if (length > 0) out.append(buffer, static_cast<std::size_t>(length));
}

inline std::string json_generate_result(const GenerateResult& result) {
    std::string out;
    out.reserve(result.tokens.size() * 12 + result.logprobs.size() * 16 + 64);
    out += "{\"tokens\":[";
    for (std::size_t i = 0; i < result.tokens.size(); ++i) {
        if (i != 0) out += ',';
        out += std::to_string(result.tokens[i]);
    }
    out += "],\"logprobs\":[";
    for (std::size_t i = 0; i < result.logprobs.size(); ++i) {
        if (i != 0) out += ',';
        append_float(out, result.logprobs[i]);
    }
    out += "],\"finish_reason\":\"";
    out += finish_reason_name(result.finish_reason);
    out += "\"}";
    return out;
}

inline void append_sse_token_event(std::string& out, const StepResult& step) {
    out.clear();
    out += "data: {\"token\":";
    out += std::to_string(step.token);
    out += ",\"logprob\":";
    append_float(out, step.logprob);
    out += step.done ? ",\"done\":true}\n\n" : ",\"done\":false}\n\n";
}

inline std::string sse_token_event(const StepResult& step) {
    std::string out;
    out.reserve(64);
    append_sse_token_event(out, step);
    return out;
}

inline std::string sse_finish_event(FinishReason reason) {
    std::string out = "data: {\"finish_reason\":\"";
    out += finish_reason_name(reason);
    out += "\"}\n\n";
    return out;
}
}  // namespace instinct::frontend
