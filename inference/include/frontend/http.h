#pragma once

#include "frontend/parse.h"
#include "frontend/types.h"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace instinct::frontend {
namespace http_detail {
inline bool ascii_iequals(std::string_view left, std::string_view right) {
    if (left.size() != right.size()) return false;
    for (std::size_t i = 0; i < left.size(); ++i) {
        const auto a = static_cast<unsigned char>(left[i]);
        const auto b = static_cast<unsigned char>(right[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

inline bool is_tchar(unsigned char character) {
    if ((character >= '0' && character <= '9') ||
        (character >= 'a' && character <= 'z') ||
        (character >= 'A' && character <= 'Z')) {
        return true;
    }
    constexpr std::string_view extra = "!#$%&'*+-.^_`|~";
    return extra.find(static_cast<char>(character)) != std::string_view::npos;
}

inline bool all_tchars(std::string_view text) {
    for (const char character : text) {
        if (!is_tchar(static_cast<unsigned char>(character))) return false;
    }
    return true;
}

inline std::string_view trim_ows(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) {
        text.remove_prefix(1);
    }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) {
        text.remove_suffix(1);
    }
    return text;
}

inline void append_json_uint(std::string& out, std::string_view key,
                             std::uint64_t value) {
    out += ",\"";
    out += key;
    out += "\":";
    out += std::to_string(value);
}

// Signed variant: the chat sentinel is -1, which an unsigned writer would wrap.
inline void append_json_int(std::string& out, std::string_view key,
                            std::int32_t value) {
    out += ",\"";
    out += key;
    out += "\":";
    out += std::to_string(value);
}

// True when a comma-separated header value contains `token` (case-insensitive).
inline bool header_has_token(std::string_view value, std::string_view token) {
    while (!value.empty()) {
        const std::size_t comma = value.find(',');
        const std::string_view item = trim_ows(value.substr(0, comma));
        if (ascii_iequals(item, token)) return true;
        if (comma == std::string_view::npos) break;
        value.remove_prefix(comma + 1);
    }
    return false;
}
}  // namespace http_detail

// One HTTP/1.x request framed out of a buffer by parse_http_request. Every view
// points into that buffer and stays valid until it is modified.
struct HttpRequest {
    std::string_view method;
    std::string_view target;
    std::string_view path;
    std::string_view query;
    std::string_view version;
    std::string_view body;
    // Length of the whole request frame: header block + Content-Length body.
    // Set as soon as the headers frame, so a caller that is still reading the
    // body can count bytes instead of re-parsing the head; 0 until then.
    std::size_t consumed = 0;
    // Bytes still missing from the frame, for a caller feeding the parser
    // incrementally: 0 means the request is complete. Also set as soon as the
    // headers frame, so the caller never has to know the framing rule.
    std::size_t bytes_needed = 0;
    bool keep_alive = false;
    // Set once the headers frame, even if the body is still pending, so the
    // caller can send the interim response before the upload starts.
    bool expect_continue = false;
};

enum class HttpParseStatus {
    Complete,    // request filled; `consumed` bytes may be dropped
    Incomplete,  // headers or body not fully buffered yet
    BadRequest,  // malformed framing; the stream cannot be resynchronized
    TooLarge,    // header block or body exceeds the caller's limits
    ExpectationFailed,  // Expect other than 100-continue
};

// True when the framed request is fully buffered. The parser's own completion
// test, so a caller feeding it incrementally never re-derives the framing rule.
inline bool request_frame_complete(const HttpRequest& request,
                                   std::string_view buffer) {
    return request.consumed != 0 && buffer.size() >= request.consumed;
}

// Parses one request from the front of `buffer`. Request bodies are framed by
// an explicit Content-Length only: chunked transfer encoding and header
// folding are rejected, and a body without Content-Length belongs to the next
// pipelined request. HTTP/1.1 is keep-alive unless the request says close;
// HTTP/1.0 closes unless it asks for keep-alive. `Expect: 100-continue` marks
// the request (`expect_continue`) when the headers frame, so the caller can
// answer the interim response before the body arrives; every other
// expectation is ExpectationFailed (417) and the body is not read.
inline HttpParseStatus parse_http_request(std::string_view buffer,
                                          std::size_t max_header_bytes,
                                          std::size_t max_body_bytes,
                                          HttpRequest* request,
                                          std::string* error) {
    auto fail = [error](HttpParseStatus status, std::string_view message) {
        *error = std::string(message);
        return status;
    };
    request->consumed = 0;
    request->bytes_needed = 0;
    const std::size_t header_end = buffer.find("\r\n\r\n");
    if (header_end == std::string_view::npos) {
        // No terminator yet: the head can still arrive only while it still
        // fits. Every terminator ending at or before the cap would already be
        // inside `buffer`, so at the cap with none found no further byte can
        // complete the head -- waiting would stall until the socket timeout.
        if (buffer.size() >= max_header_bytes) {
            return fail(HttpParseStatus::TooLarge, "request header too large");
        }
        return HttpParseStatus::Incomplete;
    }
    const std::size_t header_size = header_end + 4;
    if (header_size > max_header_bytes) {
        return fail(HttpParseStatus::TooLarge, "request header too large");
    }
    const std::string_view head = buffer.substr(0, header_end);

    // Request line: METHOD SP request-target SP HTTP-version.
    const std::size_t line_end = head.find("\r\n");
    const std::string_view line =
        head.substr(0, line_end == std::string_view::npos ? head.size() : line_end);
    const std::size_t first = line.find(' ');
    const std::size_t second =
        first == std::string_view::npos ? std::string_view::npos : line.find(' ', first + 1);
    if (first == std::string_view::npos || second == std::string_view::npos ||
        line.find(' ', second + 1) != std::string_view::npos) {
        return fail(HttpParseStatus::BadRequest, "malformed request line");
    }
    const std::string_view method = line.substr(0, first);
    const std::string_view target = line.substr(first + 1, second - first - 1);
    const std::string_view version = line.substr(second + 1);
    if (method.empty() || target.empty()) {
        return fail(HttpParseStatus::BadRequest, "malformed request line");
    }
    if (!http_detail::all_tchars(method)) {
        return fail(HttpParseStatus::BadRequest, "malformed request line");
    }
    for (const char character : target) {
        const auto value = static_cast<unsigned char>(character);
        if (value < 0x21 || value > 0x7e) {
            return fail(HttpParseStatus::BadRequest, "unsupported request target");
        }
    }
    if (version != "HTTP/1.1" && version != "HTTP/1.0") {
        return fail(HttpParseStatus::BadRequest, "unsupported HTTP version");
    }
    if (target.front() != '/') {
        return fail(HttpParseStatus::BadRequest, "unsupported request target");
    }

    bool has_content_length = false;
    std::size_t content_length = 0;
    bool connection_close = false;
    bool connection_keep_alive = false;
    bool expect_continue = false;
    std::size_t position =
        line_end == std::string_view::npos ? head.size() : line_end + 2;
    while (position < head.size()) {
        const std::size_t end = head.find("\r\n", position);
        const std::string_view header =
            head.substr(position, end == std::string_view::npos ? head.size() - position
                                                                : end - position);
        if (header.empty() || header.front() == ' ' || header.front() == '\t') {
            return fail(HttpParseStatus::BadRequest, "malformed header");
        }
        const std::size_t colon = header.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            return fail(HttpParseStatus::BadRequest, "malformed header");
        }
        const std::string_view name = header.substr(0, colon);
        if (!http_detail::all_tchars(name)) {
            return fail(HttpParseStatus::BadRequest, "malformed header name");
        }
        const std::string_view value =
            http_detail::trim_ows(header.substr(colon + 1));
        for (const char character : value) {
            const auto code = static_cast<unsigned char>(character);
            if ((code < 0x20 && code != '\t') || code == 0x7f) {
                return fail(HttpParseStatus::BadRequest, "malformed header value");
            }
        }
        if (http_detail::ascii_iequals(name, "content-length")) {
            if (has_content_length) {
                return fail(HttpParseStatus::BadRequest, "duplicate Content-Length");
            }
            std::uint64_t length = 0;
            if (!parse_unsigned(value, &length)) {
                return fail(HttpParseStatus::BadRequest, "invalid Content-Length");
            }
            if (length > max_body_bytes) {
                return fail(HttpParseStatus::TooLarge, "request body too large");
            }
            content_length = static_cast<std::size_t>(length);
            has_content_length = true;
        } else if (http_detail::ascii_iequals(name, "transfer-encoding")) {
            return fail(HttpParseStatus::BadRequest,
                        "chunked request bodies are not supported");
        } else if (http_detail::ascii_iequals(name, "expect")) {
            if (!http_detail::ascii_iequals(value, "100-continue")) {
                return fail(HttpParseStatus::ExpectationFailed,
                            "unsupported Expect");
            }
            expect_continue = true;
        } else if (http_detail::ascii_iequals(name, "connection")) {
            connection_close =
                connection_close || http_detail::header_has_token(value, "close");
            connection_keep_alive = connection_keep_alive ||
                                    http_detail::header_has_token(value, "keep-alive");
        }
        position = end == std::string_view::npos ? head.size() : end + 2;
    }

    // Header-derived fields are valid as soon as the head frames: a pending
    // body is the caller's cue to send the interim response, not an error.
    request->consumed = header_size + content_length;
    request->expect_continue = expect_continue;
    // A pipelined buffer can already hold the next request, so the missing
    // count is clamped rather than computed by subtraction.
    request->bytes_needed = request->consumed > buffer.size()
                                ? request->consumed - buffer.size()
                                : 0;
    if (request->bytes_needed != 0) return HttpParseStatus::Incomplete;

    const std::size_t question = target.find('?');
    request->method = method;
    request->target = target;
    request->path = target.substr(0, question);
    request->query = question == std::string_view::npos ? std::string_view{}
                                                        : target.substr(question + 1);
    request->version = version;
    request->body = buffer.substr(header_size, content_length);
    request->keep_alive = version == "HTTP/1.1"
                              ? !connection_close
                              : connection_keep_alive && !connection_close;
    error->clear();
    return HttpParseStatus::Complete;
}

// Route decision for the internal HTTP server, kept out of the socket loop so it
// can be tested without a listener.
// Splits a query string into `key=value` pairs. A pair without '=' or a
// trailing '&' is a framing error; the visitor returns false to stop.
template <typename Fn>
inline bool for_each_query_pair(std::string_view query, std::string* error,
                                Fn&& fn) {
    std::size_t begin = 0;
    while (begin < query.size()) {
        const std::size_t amp = query.find('&', begin);
        const std::string_view pair =
            query.substr(begin, amp == std::string_view::npos ? query.size() - begin
                                                              : amp - begin);
        const std::size_t eq = pair.find('=');
        if (eq == std::string_view::npos) {
            if (error != nullptr) *error = "query entry without '='";
            return false;
        }
        if (!fn(pair.substr(0, eq), pair.substr(eq + 1))) return false;
        if (amp == std::string_view::npos) break;
        begin = amp + 1;
        if (begin == query.size()) {
            if (error != nullptr) *error = "empty query entry";
            return false;
        }
    }
    return true;
}

inline bool path_accepts_post(std::string_view path) {
    return path == "/generate" || path == "/score";
}

// Shared timeout_ms grammar for /generate and /score.
inline bool parse_timeout_ms(std::string_view value, bool* seen, int* timeout_ms,
                             std::string* error) {
    if (*seen) {
        if (error != nullptr) *error = "duplicate timeout_ms";
        return false;
    }
    *seen = true;
    long parsed = 0;
    if (!parse_integer(value, 0, kMaxTimeoutMs, &parsed)) {
        if (error != nullptr) *error = "invalid timeout_ms";
        return false;
    }
    *timeout_ms = static_cast<int>(parsed);
    return true;
}

enum class Route {
    Health,
    Stats,
    Metrics,
    Model,
    Generate,
    Score,
    NotFound,
    MethodNotAllowed,
};

inline Route route_request(std::string_view path, std::string_view method) {
    if (path == "/health") {
        return method == "GET" ? Route::Health : Route::MethodNotAllowed;
    }
    if (path == "/stats") {
        return method == "GET" ? Route::Stats : Route::MethodNotAllowed;
    }
    if (path == "/metrics") {
        return method == "GET" ? Route::Metrics : Route::MethodNotAllowed;
    }
    if (path == "/model") {
        return method == "GET" ? Route::Model : Route::MethodNotAllowed;
    }
    if (path == "/generate" || path == "/score") {
        if (method != "GET" && method != "POST") return Route::MethodNotAllowed;
        return path == "/generate" ? Route::Generate : Route::Score;
    }
    return Route::NotFound;
}

// The token-ID protocol carries its parameters as a query string. A POST body
// supplies that string when the target has no non-empty query of its own.
inline std::string_view generate_query_text(const HttpRequest& request) {
    if (!request.query.empty() || request.method != "POST") return request.query;
    return request.body;
}

// Largest request body a client may send for a model: one decimal
// comma-separated token list that fills the context, plus 1 MiB of slack for
// the other query keys (that slack is also what keeps a tiny model's limit
// sane). It bounds a single token list, so a /score batch can legitimately want
// more (up to kMaxScoreContinuations lists) and has to be sent in smaller
// batches. The limit follows the model because a fixed 1 MiB capped a
// 248k-vocab / 262k-context model at roughly 150k prompt tokens: a client
// following /model could never send the prompt the context length advertises.
inline std::size_t request_body_limit(std::uint64_t vocab_size,
                                      std::uint64_t context_length) {
    std::uint64_t digits = 1;
    for (std::uint64_t value = vocab_size > 0 ? vocab_size - 1 : 0; value >= 10;
         value /= 10) {
        ++digits;
    }
    return static_cast<std::size_t>(context_length * (digits + 1) + (1u << 20));
}

// Appends a JSON string value; an empty view means "unknown" and prints null,
// so /model and --build-info use one convention for an unstamped build.
inline void append_json_string_or_null(std::string& out,
                                       std::string_view value) {
    if (value.empty()) {
        out += "null";
        return;
    }
    out += '"';
    out += value;
    out += '"';
}

// Static model/server parameters exposed by GET /model. Token-ID clients pick
// the tokens they must act on are included: prompt length and token-range
// bounds, the default EOS, the prefill chunk, whether the checkpoint carries an
// MTP draft head, the backend, the chat turn delimiters, the request body limit
// a long prompt has to fit (derived from the same two bounds, so it is not
// stored), the fixed head cap, the per-request validation limits, and the
// capacity that answers 503 rather than accepting. Tokenizer and
// chat template are absent while tokenizer support is blocked. `serve()` fills
// this once at startup and serializes it once.
struct ModelInfo {
    std::uint64_t context_length = 0;
    std::uint64_t vocab_size = 0;
    std::int32_t eos_token = -1;  // -1 means no default EOS
    int prefill_chunk = 0;
    int max_connections = 0;  // transport capacity, not a request bound
    // Executor shape a client can rely on: how many tasks may run at once and
    // how many may wait behind them. These constants are otherwise only
    // readable in the source.
    int max_concurrency = 0;
    int max_queued = 0;
    int idle_timeout_ms = 0;  // keep-alive wait for the next request
    // The checkpoint carries an MTP draft head, so speculative=1 can run. A
    // client otherwise learns this only from a 400 on its first request.
    bool mtp = false;
    std::string_view backend;
    // Chat turn delimiters resolved from the model's vocab; -1 when absent.
    // A token-ID client needs them to render the model's chat format.
    std::int32_t im_start_token = -1;
    std::int32_t im_end_token = -1;
    // Source commit the running binary was built from, empty when unknown.
    // A client cannot otherwise tell which code answered it.
    std::string_view build_commit;
    bool build_dirty = true;  // built from a tree with uncommitted changes
};

inline std::string json_model_info(const ModelInfo& info) {
    std::string out;
    out.reserve(200);
    out += "{\"context_length\":";
    out += std::to_string(info.context_length);
    http_detail::append_json_uint(out, "vocab_size", info.vocab_size);
    out += ",\"eos_token\":";
    out += std::to_string(info.eos_token);
    http_detail::append_json_uint(
        out, "prefill_chunk", static_cast<std::uint64_t>(info.prefill_chunk));
    out += ",\"backend\":\"";
    out += info.backend;
    out += '"';
    http_detail::append_json_uint(
        out, "max_body_bytes",
        request_body_limit(info.vocab_size, info.context_length));
    http_detail::append_json_uint(out, "max_header_bytes", kMaxHeaderBytes);
    http_detail::append_json_uint(out, "max_samples",
                                  static_cast<std::uint64_t>(kMaxGenerateSamples));
    http_detail::append_json_uint(
        out, "max_score_continuations",
        static_cast<std::uint64_t>(kMaxScoreContinuations));
    http_detail::append_json_uint(out, "max_timeout_ms",
                                  static_cast<std::uint64_t>(kMaxTimeoutMs));
    http_detail::append_json_uint(
        out, "max_connections",
        static_cast<std::uint64_t>(info.max_connections));
    http_detail::append_json_uint(
        out, "max_concurrency",
        static_cast<std::uint64_t>(info.max_concurrency));
    http_detail::append_json_uint(
        out, "max_queued", static_cast<std::uint64_t>(info.max_queued));
    http_detail::append_json_uint(
        out, "idle_timeout_ms", static_cast<std::uint64_t>(info.idle_timeout_ms));
    out += info.mtp ? ",\"mtp\":true" : ",\"mtp\":false";
    // The helpers write a leading comma, so the first key is spelled out.
    out += ",\"chat\":{\"im_start_token\":";
    out += std::to_string(info.im_start_token);
    http_detail::append_json_int(out, "im_end_token", info.im_end_token);
    out += '}';
    out += ",\"build\":{\"commit\":";
    append_json_string_or_null(out, info.build_commit);
    out += info.build_dirty ? ",\"dirty\":true}" : ",\"dirty\":false}";
    out += '}';
    return out;
}

// Process-level telemetry exposed by GET /stats and GET /metrics. Counters are
// cumulative since start; queue_depth, active, prefill_cache_entries, and
// prefill_cache_tokens are instantaneous gauges sampled independently (the
// cache pair may be seen mid-update). prefill_cache_capacity_* echo the startup
// configuration. generation_ns is executor-side time (prefill + decode +
// response serialization), excluding queue wait and writer drain.
struct StatsSnapshot {
    std::uint64_t requests = 0;         // admitted /generate + /score tasks
    std::uint64_t queue_rejected = 0;   // 503 from a full or closing FIFO
    std::uint64_t queue_abandoned = 0;  // queued tasks skipped after disconnect
    std::uint64_t generations = 0;      // generation tasks started by the executor
    std::uint64_t speculative_generations = 0;  // subset of generations
    // Returned-result MTP accounting (K=1: one draft token per attempt).
    std::uint64_t speculative_drafts = 0;
    std::uint64_t speculative_accepted = 0;     // draft argmax matched main
    std::uint64_t prefill_cache_hits = 0;        // exact or prefix hit
    std::uint64_t prefill_cache_prefix_hits = 0; // subset: cached prompt is a prefix
    std::uint64_t prefill_cache_reused_tokens = 0;  // prompt tokens not forwarded
    std::uint64_t prefill_cache_misses = 0;
    std::uint64_t prefill_cache_evictions = 0;   // cumulative LRU evictions
    std::uint64_t scores = 0;           // score tasks started by the executor
    std::uint64_t completed = 0;        // generation outcomes
    std::uint64_t cancelled = 0;
    std::uint64_t failed = 0;
    std::uint64_t score_completed = 0;  // score outcomes
    std::uint64_t score_failed = 0;
    std::uint64_t score_cancelled = 0;
    std::uint64_t prompt_tokens = 0;    // generation + score prompts
    std::uint64_t generated_tokens = 0;
    std::uint64_t scored_tokens = 0;
    std::uint64_t generation_ns = 0;
    std::uint64_t score_ns = 0;
    std::uint64_t queue_ns = 0;  // cumulative admission -> executor start
    std::size_t queue_depth = 0;
    std::uint64_t connections_rejected = 0;  // 503 from the connection cap
    // Requests after the first on the same connection: keep-alive reuse.
    std::uint64_t requests_reused = 0;
    int active = 0;                     // generation + score tasks in the executor
    std::uint64_t prefill_cache_entries = 0;     // gauges
    std::uint64_t prefill_cache_tokens = 0;
    std::uint64_t prefill_cache_capacity_tokens = 0;  // config echoes
    std::uint64_t prefill_cache_capacity_entries = 0;
};

inline std::string json_stats(const StatsSnapshot& stats) {
    std::string out;
    out.reserve(1024);
    out += "{\"requests\":";
    out += std::to_string(stats.requests);
    http_detail::append_json_uint(out, "queue_rejected", stats.queue_rejected);
    http_detail::append_json_uint(out, "queue_abandoned", stats.queue_abandoned);
    http_detail::append_json_uint(out, "generations", stats.generations);
    http_detail::append_json_uint(out, "speculative_generations",
                                  stats.speculative_generations);
    http_detail::append_json_uint(out, "speculative_drafts", stats.speculative_drafts);
    http_detail::append_json_uint(out, "speculative_accepted",
                                  stats.speculative_accepted);
    http_detail::append_json_uint(out, "prefill_cache_hits",
                                  stats.prefill_cache_hits);
    http_detail::append_json_uint(out, "prefill_cache_prefix_hits",
                                  stats.prefill_cache_prefix_hits);
    http_detail::append_json_uint(out, "prefill_cache_reused_tokens",
                                  stats.prefill_cache_reused_tokens);
    http_detail::append_json_uint(out, "prefill_cache_misses",
                                  stats.prefill_cache_misses);
    http_detail::append_json_uint(out, "prefill_cache_entries",
                                  stats.prefill_cache_entries);
    http_detail::append_json_uint(out, "prefill_cache_tokens",
                                  stats.prefill_cache_tokens);
    http_detail::append_json_uint(out, "prefill_cache_evictions",
                                  stats.prefill_cache_evictions);
    http_detail::append_json_uint(out, "prefill_cache_capacity_tokens",
                                  stats.prefill_cache_capacity_tokens);
    http_detail::append_json_uint(out, "prefill_cache_capacity_entries",
                                  stats.prefill_cache_capacity_entries);
    http_detail::append_json_uint(out, "scores", stats.scores);
    http_detail::append_json_uint(out, "completed", stats.completed);
    http_detail::append_json_uint(out, "cancelled", stats.cancelled);
    http_detail::append_json_uint(out, "failed", stats.failed);
    http_detail::append_json_uint(out, "score_completed", stats.score_completed);
    http_detail::append_json_uint(out, "score_failed", stats.score_failed);
    http_detail::append_json_uint(out, "score_cancelled", stats.score_cancelled);
    http_detail::append_json_uint(out, "prompt_tokens", stats.prompt_tokens);
    http_detail::append_json_uint(out, "generated_tokens", stats.generated_tokens);
    http_detail::append_json_uint(out, "scored_tokens", stats.scored_tokens);
    http_detail::append_json_uint(out, "generation_ns", stats.generation_ns);
    http_detail::append_json_uint(out, "score_ns", stats.score_ns);
    http_detail::append_json_uint(out, "queue_ns", stats.queue_ns);
    http_detail::append_json_uint(out, "queue_depth",
                                  static_cast<std::uint64_t>(stats.queue_depth));
    http_detail::append_json_uint(out, "connections_rejected",
                                  stats.connections_rejected);
    http_detail::append_json_uint(out, "requests_reused",
                                  stats.requests_reused);
    http_detail::append_json_uint(out, "active", static_cast<std::uint64_t>(stats.active));
    out += '}';
    return out;
}

// Fixed-point float formatting shared by the JSON and Prometheus serializers.
inline void append_fixed(std::string& out, double value, const char* format) {
    char buffer[32];
    const int length = std::snprintf(buffer, sizeof buffer, format, value);
    if (length > 0) out.append(buffer, static_cast<std::size_t>(length));
}

inline void append_metric_header(std::string& out, const char* name,
                                 const char* type, const char* help) {
    out += "# HELP ";
    out += name;
    out += ' ';
    out += help;
    out += "\n# TYPE ";
    out += name;
    out += ' ';
    out += type;
    out += '\n';
}

inline void append_metric(std::string& out, const char* name, const char* type,
                          const char* help, std::uint64_t value) {
    append_metric_header(out, name, type, help);
    out += name;
    out += ' ';
    out += std::to_string(value);
    out += '\n';
}

inline void append_counter(std::string& out, const char* name, const char* help,
                           std::uint64_t value) {
    append_metric(out, name, "counter", help, value);
}

inline void append_gauge(std::string& out, const char* name, const char* help,
                         std::uint64_t value) {
    append_metric(out, name, "gauge", help, value);
}

inline void append_metric_seconds(std::string& out, const char* name,
                                  const char* help, std::uint64_t nanoseconds) {
    append_metric_header(out, name, "counter", help);
    out += name;
    out += ' ';
    append_fixed(out, static_cast<double>(nanoseconds) / 1e9, "%.6f");
    out += '\n';
}

// Prometheus text exposition (version 0.0.4) of the same counters and gauges
// as /stats. Durations use seconds, following Prometheus naming.
inline std::string prometheus_metrics(const StatsSnapshot& stats) {
    std::string out;
    out.reserve(5120);
    append_counter(out, "instinct_requests_total",
                  "Admitted /generate and /score tasks", stats.requests);
    append_counter(out, "instinct_queue_rejected_total",
                  "Tasks rejected because the FIFO was full or closing",
                  stats.queue_rejected);
    append_counter(out, "instinct_queue_abandoned_total",
                  "Queued tasks skipped after the client disconnected",
                  stats.queue_abandoned);
    append_counter(out, "instinct_generations_total",
                  "Generation tasks started by the executor", stats.generations);
    append_counter(out, "instinct_speculative_generations_total",
                  "Generation tasks using MTP drafts",
                  stats.speculative_generations);
    append_counter(out, "instinct_speculative_drafts_total",
                  "MTP draft tokens attempted", stats.speculative_drafts);
    append_counter(out, "instinct_speculative_accepted_total",
                  "MTP draft tokens matching the main model",
                  stats.speculative_accepted);
    append_counter(out, "instinct_prefill_cache_hits_total",
                  "Prompt-cache hits (exact or prefix)", stats.prefill_cache_hits);
    append_counter(out, "instinct_prefill_cache_prefix_hits_total",
                  "Prompt-cache hits that are strict prefixes",
                  stats.prefill_cache_prefix_hits);
    append_counter(out, "instinct_prefill_cache_reused_tokens_total",
                  "Prompt tokens served from cache without forwarding",
                  stats.prefill_cache_reused_tokens);
    append_counter(out, "instinct_prefill_cache_misses_total",
                  "Prompt-cache misses", stats.prefill_cache_misses);
    append_counter(out, "instinct_prefill_cache_evictions_total",
                  "Cumulative prompt-cache LRU evictions",
                  stats.prefill_cache_evictions);
    append_counter(out, "instinct_scores_total",
                  "Score tasks started by the executor", stats.scores);
    append_counter(out, "instinct_generation_completed_total",
                  "Generations that finished normally", stats.completed);
    append_counter(out, "instinct_generation_cancelled_total",
                  "Generations cancelled by disconnect or deadline", stats.cancelled);
    append_counter(out, "instinct_generation_failed_total",
                  "Generations that failed", stats.failed);
    append_counter(out, "instinct_score_completed_total",
                  "Score tasks that finished normally", stats.score_completed);
    append_counter(out, "instinct_score_failed_total",
                  "Score tasks that failed", stats.score_failed);
    append_counter(out, "instinct_score_cancelled_total",
                  "Score tasks cancelled by disconnect or deadline",
                  stats.score_cancelled);
    append_counter(out, "instinct_prompt_tokens_total",
                  "Prompt tokens admitted (generation and score)",
                  stats.prompt_tokens);
    append_counter(out, "instinct_generated_tokens_total",
                  "Tokens generated across all generations", stats.generated_tokens);
    append_counter(out, "instinct_scored_tokens_total",
                  "Continuation tokens scored", stats.scored_tokens);
    append_metric_seconds(out, "instinct_generation_seconds_total",
                          "Executor-side generation time", stats.generation_ns);
    append_metric_seconds(out, "instinct_score_seconds_total",
                          "Executor-side score time", stats.score_ns);
    append_metric_seconds(out, "instinct_queue_seconds_total",
                          "Time from admission to executor start", stats.queue_ns);
    append_counter(out, "instinct_connections_rejected_total",
                  "Connections refused because the connection cap was reached",
                  stats.connections_rejected);
    append_counter(out, "instinct_requests_reused_total",
                  "Requests served after the first on the same connection",
                  stats.requests_reused);
    append_gauge(out, "instinct_queue_depth",
                  "Tasks waiting in the executor FIFO", stats.queue_depth);
    append_gauge(out, "instinct_active_requests",
                  "Generation and score tasks currently executing",
                  static_cast<std::uint64_t>(stats.active));
    append_gauge(out, "instinct_prefill_cache_entries",
                  "Resident prompt-cache entries", stats.prefill_cache_entries);
    append_gauge(out, "instinct_prefill_cache_tokens",
                  "Resident prompt-cache tokens", stats.prefill_cache_tokens);
    append_gauge(out, "instinct_prefill_cache_capacity_tokens",
                  "Configured prompt-cache token budget",
                  stats.prefill_cache_capacity_tokens);
    append_gauge(out, "instinct_prefill_cache_capacity_entries",
                  "Configured prompt-cache entry limit",
                  stats.prefill_cache_capacity_entries);
    return out;
}

// Query-driven token-ID protocol for the internal HTTP/SSE server:
//   /generate?tokens=1,2,3&max_new_tokens=8&stream=1
// Values are plain (no percent-decoding); this is not the OpenAI schema yet.
struct GenerateQuery {
    std::vector<std::int32_t> tokens;
    int max_new_tokens = 1;
    std::int32_t eos_token = -1;
    SamplingParams sampling;
    int samples = 1;
    int timeout_ms = 0;  // 0 disables; measured from admission
    bool stream = false;
    bool speculative = false;  // greedy MTP draft; logprobs are reported as 0
    // Hint that the cache entries this request leaves behind should outlive LRU
    // for this many seconds (a parent waiting on its subagents). 0 is no hint.
    // Honored only when the server enables semantic_pin; always accepted.
    int pin_s = 0;
    std::vector<std::int32_t> stop_tokens;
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
    bool min_p_seen = false;
    bool typical_p_seen = false;
    bool seed_seen = false;
    bool penalty_last_n_seen = false;
    bool penalty_repeat_seen = false;
    bool penalty_freq_seen = false;
    bool penalty_present_seen = false;
    bool logit_bias_seen = false;
    bool samples_seen = false;
    bool timeout_seen = false;
    bool stream_seen = false;
    bool speculative_seen = false;
    bool pin_seen = false;
    bool stop_seen = false;

    auto set_error = [&](const char* message) {
        if (error != nullptr) *error = message;
    };
    auto fail = [&](const char* message) {
        set_error(message);
        return false;
    };
    auto parse_flag = [](std::string_view value, bool* out) {
        long parsed = 0;
        if (!parse_integer(value, 0, 1, &parsed)) return false;
        *out = parsed != 0;
        return true;
    };
    if (!for_each_query_pair(
            query, error, [&](std::string_view key, std::string_view value) -> bool {
                if (key == "tokens") {
                    if (tokens_seen) return fail("duplicate tokens");
                    tokens_seen = true;
                    if (!parse_tokens(value, &result.tokens)) {
                        return fail("invalid tokens");
                    }
                } else if (key == "max_new_tokens") {
                    if (max_seen) return fail("duplicate max_new_tokens");
                    max_seen = true;
                    long parsed = 0;
                    // Type bound only; context_length is the semantic limit.
                    if (!parse_integer(value, 1,
                                       std::numeric_limits<int>::max(), &parsed)) {
                        return fail("invalid max_new_tokens");
                    }
                    result.max_new_tokens = static_cast<int>(parsed);
                } else if (key == "eos") {
                    if (eos_seen) return fail("duplicate eos");
                    eos_seen = true;
                    long parsed = 0;
                    if (!parse_integer(value, -1,
                                       std::numeric_limits<std::int32_t>::max(),
                                       &parsed)) {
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
                } else if (key == "min_p") {
                    if (min_p_seen) return fail("duplicate min_p");
                    min_p_seen = true;
                    double parsed = 0.0;
                    if (!parse_float(value, 0.0, 1.0, &parsed)) {
                        return fail("invalid min_p");
                    }
                    result.sampling.min_p = static_cast<float>(parsed);
                } else if (key == "typical_p") {
                    if (typical_p_seen) return fail("duplicate typical_p");
                    typical_p_seen = true;
                    double parsed = 0.0;
                    if (!parse_float(value, 0.0, 1.0, &parsed)) {
                        return fail("invalid typical_p");
                    }
                    result.sampling.typical_p = static_cast<float>(parsed);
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
                } else if (key == "logit_bias") {
                    if (logit_bias_seen) return fail("duplicate logit_bias");
                    logit_bias_seen = true;
                    if (!parse_logit_bias(value, &result.sampling.logit_bias)) {
                        return fail("invalid logit_bias");
                    }
                } else if (key == "stop") {
                    if (stop_seen) return fail("duplicate stop");
                    stop_seen = true;
                    if (!parse_tokens(value, &result.stop_tokens)) {
                        return fail("invalid stop");
                    }
                } else if (key == "n") {
                    if (samples_seen) return fail("duplicate n");
                    samples_seen = true;
                    long parsed = 0;
                    if (!parse_integer(value, 1, kMaxGenerateSamples, &parsed)) {
                        return fail("invalid n");
                    }
                    result.samples = static_cast<int>(parsed);
                } else if (key == "timeout_ms") {
                    if (!parse_timeout_ms(value, &timeout_seen, &result.timeout_ms,
                                          error)) {
                        return false;
                    }
                } else if (key == "stream") {
                    if (stream_seen) return fail("duplicate stream");
                    stream_seen = true;
                    if (!parse_flag(value, &result.stream)) {
                        return fail("invalid stream");
                    }
                } else if (key == "pin") {
                    if (pin_seen) return fail("duplicate pin");
                    pin_seen = true;
                    long seconds = 0;
                    if (!parse_integer(value, 0, 3600, &seconds)) return fail("invalid pin");
                    result.pin_s = static_cast<int>(seconds);
                } else if (key == "speculative") {
                    if (speculative_seen) return fail("duplicate speculative");
                    speculative_seen = true;
                    if (!parse_flag(value, &result.speculative)) {
                        return fail("invalid speculative");
                    }
                } else {
                    return fail("unknown query key");
                }
                return true;
            })) {
        return std::nullopt;
    }
    if (!tokens_seen) {
        set_error("missing tokens");
        return std::nullopt;
    }
    if (result.stream && result.samples > 1) {
        set_error("stream does not support n > 1");
        return std::nullopt;
    }
    if (result.samples > 1 && result.speculative) {
        set_error("speculative does not support n > 1");
        return std::nullopt;
    }
    if (result.samples > 1 && !supports_group_sampling(result.sampling)) {
        set_error("n > 1 requires temperature > 0");
        return std::nullopt;
    }
    if (result.speculative && !is_greedy(result.sampling)) {
        set_error("speculative requires greedy sampling");
        return std::nullopt;
    }
    return result;
}

// /score?tokens=<prompt>&continuation=<ids>[&continuation=<ids>...]:
// teacher-forced scoring under the raw model distribution. Repeated
// continuation keys score several candidates after one prompt prefill.
struct ScoreQuery {
    std::vector<std::int32_t> tokens;
    std::vector<std::vector<std::int32_t>> continuations;
    int timeout_ms = 0;  // 0 disables; measured from admission
};

inline std::optional<ScoreQuery> parse_score_query(std::string_view query,
                                                   std::string* error) {
    ScoreQuery result;
    bool tokens_seen = false;
    bool timeout_seen = false;
    auto set_error = [&](const char* message) {
        if (error != nullptr) *error = message;
    };
    auto fail = [&](const char* message) {
        set_error(message);
        return false;
    };
    if (!for_each_query_pair(
            query, error, [&](std::string_view key, std::string_view value) -> bool {
                if (key == "tokens") {
                    if (tokens_seen) return fail("duplicate tokens");
                    tokens_seen = true;
                    if (!parse_tokens(value, &result.tokens)) {
                        return fail("invalid tokens");
                    }
                } else if (key == "continuation") {
                    if (result.continuations.size() >=
                        static_cast<std::size_t>(kMaxScoreContinuations)) {
                        return fail("too many continuations");
                    }
                    std::vector<std::int32_t> tokens;
                    if (!parse_tokens(value, &tokens)) {
                        return fail("invalid continuation");
                    }
                    result.continuations.push_back(std::move(tokens));
                } else if (key == "timeout_ms") {
                    if (!parse_timeout_ms(value, &timeout_seen, &result.timeout_ms,
                                          error)) {
                        return false;
                    }
                } else {
                    return fail("unknown query key");
                }
                return true;
            })) {
        return std::nullopt;
    }
    if (!tokens_seen) {
        set_error("missing tokens");
        return std::nullopt;
    }
    if (result.continuations.empty()) {
        set_error("missing continuation");
        return std::nullopt;
    }
    return result;
}

inline void append_float(std::string& out, float value) {
    append_fixed(out, static_cast<double>(value), "%.9g");
}

inline void append_milliseconds(std::string& out, std::uint64_t nanoseconds) {
    append_fixed(out, static_cast<double>(nanoseconds) / 1e6, "%.3f");
}

inline void append_json_float_array(std::string& out,
                                    const std::vector<float>& values) {
    out += '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ',';
        append_float(out, values[i]);
    }
    out += ']';
}

inline void append_json_speculative(std::string& out,
                                    const GenerateResult& result) {
    if (!result.speculative) return;
    http_detail::append_json_uint(out, "speculative_drafts",
                                  result.speculative->drafts);
    http_detail::append_json_uint(out, "speculative_accepted",
                                  result.speculative->accepted);
}

inline constexpr std::size_t kTimingsJsonBound = 224;

// Fields shared by /generate and /score timings.
template <typename Timings>
inline void append_json_common_timings(std::string& out,
                                       const Timings& timings) {
    out += "{\"queue_ms\":";
    append_milliseconds(out, timings.queue_ns);
    http_detail::append_json_uint(out, "cache_n", timings.cache_n);
    http_detail::append_json_uint(out, "prompt_n", timings.prompt_n);
    out += ",\"prompt_ms\":";
    append_milliseconds(out, timings.prompt_ns);
}

inline void append_json_timings(std::string& out, const RequestTimings& timings) {
    out += ",\"timings\":";
    append_json_common_timings(out, timings);
    http_detail::append_json_uint(out, "predicted_n", timings.predicted_n);
    out += ",\"predicted_ms\":";
    append_milliseconds(out, timings.predicted_ns);
    http_detail::append_json_uint(out, "decode_steps", timings.decode_steps);
    out += '}';
}

inline std::size_t generate_result_json_bound(const GenerateResult& result) {
    return result.tokens.size() * 12 + result.logprobs.size() * 16 + 112 +
           (result.speculative ? 48 : 0);
}

inline void append_json_generate_result(std::string& out,
                                        const GenerateResult& result,
                                        const RequestTimings* timings = nullptr) {
    out += "{\"tokens\":[";
    for (std::size_t i = 0; i < result.tokens.size(); ++i) {
        if (i != 0) out += ',';
        out += std::to_string(result.tokens[i]);
    }
    out += "],\"logprobs\":";
    append_json_float_array(out, result.logprobs);
    out += ",\"finish_reason\":\"";
    out += finish_reason_name(result.finish_reason);
    out += '"';
    append_json_speculative(out, result);
    if (timings != nullptr) append_json_timings(out, *timings);
    out += '}';
}

inline std::string json_generate_result(const GenerateResult& result,
                                        const RequestTimings& timings) {
    std::string out;
    out.reserve(generate_result_json_bound(result) + kTimingsJsonBound);
    append_json_generate_result(out, result, &timings);
    return out;
}

inline std::string json_generate_results(
    const std::vector<GenerateResult>& results,
    const RequestTimings& timings) {
    std::size_t size = 0;
    for (const auto& result : results) {
        size += generate_result_json_bound(result);
    }
    std::string out = "{\"results\":[";
    out.reserve(size + 16 + kTimingsJsonBound);
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (i != 0) out += ',';
        append_json_generate_result(out, results[i]);
    }
    out += ']';
    append_json_timings(out, timings);
    out += '}';
    return out;
}

inline void append_json_score_timings(std::string& out,
                                      const ScoreTimings& timings) {
    out += ",\"timings\":";
    append_json_common_timings(out, timings);
    http_detail::append_json_uint(out, "scored_n", timings.scored_n);
    http_detail::append_json_uint(out, "forwarded_n", timings.forwarded_n);
    out += ",\"scored_ms\":";
    append_milliseconds(out, timings.scored_ns);
    out += '}';
}

inline std::size_t score_result_json_bound(const ScoreResult& result) {
    return result.logprobs.size() * 16 + 64;
}

inline void append_json_score_result(std::string& out, const ScoreResult& result,
                                     const ScoreTimings* timings = nullptr) {
    out += "{\"logprobs\":";
    append_json_float_array(out, result.logprobs);
    out += ",\"total_logprob\":";
    append_float(out, result.total_logprob());
    out += result.cancelled ? ",\"cancelled\":true" : ",\"cancelled\":false";
    if (timings != nullptr) append_json_score_timings(out, *timings);
    out += '}';
}

inline std::string json_score_result(const ScoreResult& result,
                                     const ScoreTimings& timings) {
    std::string out;
    out.reserve(score_result_json_bound(result) + kTimingsJsonBound);
    append_json_score_result(out, result, &timings);
    return out;
}

inline std::string json_score_results(
    const std::vector<ScoreResult>& results, const ScoreTimings& timings) {
    std::size_t size = 0;
    for (const auto& result : results) {
        size += score_result_json_bound(result);
    }
    std::string out = "{\"results\":[";
    out.reserve(size + 16 + kTimingsJsonBound);
    for (std::size_t i = 0; i < results.size(); ++i) {
        if (i != 0) out += ',';
        append_json_score_result(out, results[i]);
    }
    out += ']';
    append_json_score_timings(out, timings);
    out += '}';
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

// An error frame for a stream that already sent its head: the status line is
// spent, so a failure has to arrive in-band or the client reads a truncated
// stream as a complete one. Both driver paths frame it here, so the frame
// cannot drift between them.
inline std::string sse_error_event(std::string_view message) {
    std::string out = "data: {\"error\":\"";
    out.reserve(32 + message.size());
    out.append(message.data(), message.size());
    out += "\"}\n\n";
    return out;
}

inline std::string sse_finish_event(const GenerateResult& result,
                                    const RequestTimings& timings) {
    std::string out;
    out.reserve(64 + kTimingsJsonBound);
    out += "data: {\"finish_reason\":\"";
    out += finish_reason_name(result.finish_reason);
    out += '"';
    append_json_speculative(out, result);
    append_json_timings(out, timings);
    out += "}\n\n";
    return out;
}
}  // namespace instinct::frontend
