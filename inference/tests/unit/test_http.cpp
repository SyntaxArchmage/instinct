#include "frontend/http.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::frontend::FinishReason;
using instinct::frontend::GenerateResult;
using instinct::frontend::generate_query_text;
using instinct::frontend::HttpParseStatus;
using instinct::frontend::HttpRequest;
using instinct::frontend::json_generate_result;
using instinct::frontend::parse_generate_query;
using instinct::frontend::json_score_result;
using instinct::frontend::kMaxScoreContinuations;
using instinct::frontend::kMaxTimeoutMs;
using instinct::frontend::parse_http_request;
using instinct::frontend::parse_score_query;
using instinct::frontend::RequestTimings;
using instinct::frontend::sse_finish_event;
using instinct::frontend::sse_error_event;
using instinct::frontend::sse_token_event;
using instinct::frontend::StepResult;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

HttpParseStatus parse(std::string_view buffer, HttpRequest* request,
                      std::string* error) {
    return parse_http_request(buffer, instinct::frontend::kMaxHeaderBytes,
                              1 << 20, request, error);
}

void check_valid_query() {
    std::string error;
    const auto query = parse_generate_query(
        "tokens=1,2,3&max_new_tokens=5&temperature=0.5&top_k=10&top_p=0.9"
        "&min_p=0.1&typical_p=0.5&logit_bias=123:1.5,5:-2&seed=42"
        "&timeout_ms=250"
        "&eos=7&stream=1",
        11, &error);
    CHECK(query.has_value());
    CHECK(query->tokens == std::vector<std::int32_t>({1, 2, 3}));
    CHECK(query->max_new_tokens == 5);
    CHECK(query->sampling.temperature == 0.5f);
    CHECK(query->sampling.top_k == 10);
    CHECK(query->sampling.top_p == 0.9f);
    CHECK(query->sampling.min_p == 0.1f);
    CHECK(query->sampling.typical_p == 0.5f);
    const std::vector<std::pair<std::int32_t, float>> expected_bias{{123, 1.5f},
                                                                    {5, -2.0f}};
    CHECK(query->sampling.logit_bias == expected_bias);

    // Duplicate tokens are kept in order; the sampler adds their biases.
    const auto repeated =
        parse_generate_query("tokens=1&logit_bias=1:0.5,1:0.2", 7, &error);
    CHECK(repeated.has_value());
    CHECK(repeated->sampling.logit_bias.size() == 2);
    CHECK(query->sampling.seed == 42);
    CHECK(query->eos_token == 7);
    CHECK(query->samples == 1);
    CHECK(query->timeout_ms == 250);
    CHECK(query->stream);

    // Group sampling is JSON-only; n > 1 with stream is rejected below.
    const auto multi = parse_generate_query("tokens=5&n=3&temperature=1", 11, &error);
    CHECK(multi.has_value());
    CHECK(multi->samples == 3);
    CHECK(!multi->stream);

    const auto with_stop = parse_generate_query("tokens=5&stop=7,9", 11, &error);
    CHECK(with_stop.has_value());
    CHECK(with_stop->stop_tokens == std::vector<std::int32_t>({7, 9}));

    const auto speculative =
        parse_generate_query("tokens=5&speculative=1", 11, &error);
    CHECK(speculative.has_value());
    CHECK(speculative->speculative);
    CHECK(!speculative->stream);
    const auto speculative_stream =
        parse_generate_query("tokens=5&speculative=1&stream=1", 11, &error);
    CHECK(speculative_stream.has_value());
    CHECK(speculative_stream->speculative);
    CHECK(speculative_stream->stream);

    const auto defaults = parse_generate_query("tokens=5", 11, &error);
    CHECK(defaults.has_value());
    CHECK(!defaults->speculative);
    CHECK(defaults->tokens == std::vector<std::int32_t>({5}));
    CHECK(defaults->max_new_tokens == 1);
    CHECK(defaults->eos_token == 11);
    CHECK(defaults->sampling.temperature == 0.0f);
    CHECK(defaults->sampling.top_k == 0);
    CHECK(defaults->sampling.top_p == 1.0f);
    CHECK(defaults->sampling.min_p == 0.0f);
    CHECK(defaults->sampling.typical_p == 1.0f);
    CHECK(defaults->sampling.logit_bias.empty());
    CHECK(defaults->samples == 1);
    CHECK(defaults->timeout_ms == 0);
    CHECK(defaults->sampling.seed == 0);
    CHECK(!defaults->stream);

    // The largest int parses; the frontend, not the parser, bounds the budget.
    const auto largest = parse_generate_query(
        "tokens=5&max_new_tokens=" +
            std::to_string(std::numeric_limits<int>::max()),
        11, &error);
    CHECK(largest.has_value());
    CHECK(largest->max_new_tokens == std::numeric_limits<int>::max());
}

void check_routing() {
    using instinct::frontend::Route;
    using instinct::frontend::route_request;
    CHECK(route_request("/health", "GET") == Route::Health);
    CHECK(route_request("/health", "POST") == Route::MethodNotAllowed);
    CHECK(route_request("/stats", "GET") == Route::Stats);
    CHECK(route_request("/stats", "POST") == Route::MethodNotAllowed);
    CHECK(route_request("/metrics", "GET") == Route::Metrics);
    CHECK(route_request("/metrics", "POST") == Route::MethodNotAllowed);
    CHECK(route_request("/model", "GET") == Route::Model);
    CHECK(route_request("/model", "POST") == Route::MethodNotAllowed);
    // /props is llama.cpp's runtime-config schema; static info must not reuse it.
    CHECK(route_request("/props", "GET") == Route::NotFound);
    CHECK(route_request("/generate", "GET") == Route::Generate);
    CHECK(route_request("/generate", "POST") == Route::Generate);
    CHECK(route_request("/generate", "PUT") == Route::MethodNotAllowed);
    CHECK(route_request("/score", "GET") == Route::Score);
    CHECK(route_request("/score", "POST") == Route::Score);
    CHECK(route_request("/score", "PUT") == Route::MethodNotAllowed);
    CHECK(route_request("/", "GET") == Route::NotFound);
    CHECK(route_request("/generate/", "GET") == Route::NotFound);
}

void check_request_framing() {
    std::string error;
    HttpRequest request;
    const std::string get = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
    CHECK(parse(get, &request, &error) == HttpParseStatus::Complete);
    CHECK(request.method == "GET");
    CHECK(request.target == "/health");
    CHECK(request.path == "/health");
    CHECK(request.query.empty());
    CHECK(request.version == "HTTP/1.1");
    CHECK(request.body.empty());
    CHECK(request.keep_alive);
    CHECK(request.consumed == get.size());

    // HTTP/1.0 closes by default and keeps alive only when it asks.
    const std::string v10 = "POST /generate?tokens=1,2 HTTP/1.0\r\n\r\n";
    CHECK(parse(v10, &request, &error) == HttpParseStatus::Complete);
    CHECK(request.query == "tokens=1,2");
    CHECK(!request.keep_alive);
    const std::string v10_keep =
        "GET /health HTTP/1.0\r\nConnection: Keep-Alive\r\n\r\n";
    CHECK(parse(v10_keep, &request, &error) == HttpParseStatus::Complete);
    CHECK(request.keep_alive);

    // HTTP/1.1 closes on an explicit close token, in any case and position.
    const std::string v11_close =
        "GET /health HTTP/1.1\r\nconnection: Upgrade, Close\r\n\r\n";
    CHECK(parse(v11_close, &request, &error) == HttpParseStatus::Complete);
    CHECK(!request.keep_alive);

    // Content-Length bodies are part of the frame; a short body is incomplete.
    const std::string post =
        "POST /generate HTTP/1.1\r\ncontent-length:  10 \r\n\r\ntokens=1,2";
    CHECK(parse(post, &request, &error) == HttpParseStatus::Complete);
    CHECK(request.body == "tokens=1,2");
    CHECK(request.consumed == post.size());
    CHECK(parse(post.substr(0, post.size() - 1), &request, &error) ==
          HttpParseStatus::Incomplete);
    CHECK(request.consumed == post.size());
    CHECK(request.bytes_needed == 1);

    // The POST body supplies token-ID parameters only when the target has no
    // non-empty query; GET never falls back to its body.
    CHECK(parse(post, &request, &error) == HttpParseStatus::Complete);
    CHECK(generate_query_text(request) == "tokens=1,2");
    const std::string post_both =
        "POST /generate?tokens=9 HTTP/1.1\r\nContent-Length: 10\r\n\r\ntokens=1,2";
    CHECK(parse(post_both, &request, &error) == HttpParseStatus::Complete);
    CHECK(generate_query_text(request) == "tokens=9");
    CHECK(parse(get, &request, &error) == HttpParseStatus::Complete);
    CHECK(generate_query_text(request).empty());
    // A partial head clears the previous request's frame state.
    const std::string partial_header = "GET /health HTTP/1.1\r\nHost: x\r\n";
    CHECK(parse(partial_header, &request, &error) == HttpParseStatus::Incomplete);
    CHECK(request.consumed == 0);
    CHECK(request.bytes_needed == 0);

    // `Expect: 100-continue` is visible while the body is pending, so the
    // server can send the interim response before the client uploads.
    const std::string expects =
        "POST /generate HTTP/1.1\r\nExpect: 100-continue\r\n"
        "Content-Length: 10\r\n\r\ntokens=1,2";
    CHECK(parse(expects.substr(0, expects.size() - 1), &request, &error) ==
          HttpParseStatus::Incomplete);
    CHECK(request.expect_continue);
    CHECK(parse(expects, &request, &error) == HttpParseStatus::Complete);
    CHECK(request.expect_continue);
    CHECK(request.body == "tokens=1,2");
    // Without Content-Length there is no body to wait for.
    const std::string expect_no_body =
        "GET /health HTTP/1.1\r\nexpect: 100-CONTINUE\r\n\r\n";
    CHECK(parse(expect_no_body, &request, &error) == HttpParseStatus::Complete);
    CHECK(request.expect_continue);
    // Only 100-continue is a supported expectation.
    error.clear();
    CHECK(parse("GET /health HTTP/1.1\r\nExpect: something-else\r\n\r\n",
                &request, &error) == HttpParseStatus::ExpectationFailed);
    CHECK(!error.empty());

    // Pipelined requests: consumed covers the first frame only.
    const std::string pipeline = get + v10;
    CHECK(parse(pipeline, &request, &error) == HttpParseStatus::Complete);
    CHECK(request.consumed == get.size());
    // A pipelined buffer holding the next request reports no missing bytes.
    CHECK(request.bytes_needed == 0);
    CHECK(parse(std::string_view(pipeline).substr(request.consumed), &request, &error) ==
          HttpParseStatus::Complete);
    CHECK(request.path == "/generate");
    CHECK(request.consumed == v10.size());

    const char* malformed[] = {
        "GET /health\r\n\r\n",
        "GET /health HTTP/2.0\r\n\r\n",
        "GET health HTTP/1.1\r\n\r\n",
        "GET  HTTP/1.1\r\n\r\n",
        "GET /health HTTP/1.1 extra\r\n\r\n",
        "GET /health HTTP/1.1\r\nNoColon\r\n\r\n",
        "GET /health HTTP/1.1\r\nBad Header: x\r\n\r\n",
        "GET /health HTTP/1.1\r\n X: y\r\n\r\n",
        "GET /health HTTP/1.1\r\nX: a\nb\r\n\r\n",
        "GE\tT /health HTTP/1.1\r\n\r\n",
        "GET /health HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
        "GET /health HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\n1",
        "GET /health HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
    };
    for (const char* text : malformed) {
        error.clear();
        CHECK(parse(text, &request, &error) == HttpParseStatus::BadRequest);
        CHECK(!error.empty());
    }

    constexpr std::size_t kCap = instinct::frontend::kMaxHeaderBytes;
    error.clear();
    std::string large_header = "GET /health HTTP/1.1\r\nX: ";
    large_header.append(kCap, 'a');
    CHECK(parse(large_header, &request, &error) == HttpParseStatus::TooLarge);
    // At the cap with no terminator the head can no longer be completed, so
    // the parser refuses instead of waiting for a byte that cannot help.
    error.clear();
    std::string head_at_cap(kCap, 'a');
    CHECK(parse(head_at_cap, &request, &error) == HttpParseStatus::TooLarge);
    // One byte short of the cap, an unterminated head is still only incomplete:
    // the terminator could still arrive and end the head at the cap.
    error.clear();
    std::string head_below_cap(kCap - 1, 'a');
    CHECK(parse(head_below_cap, &request, &error) ==
          HttpParseStatus::Incomplete);
    // A head that ends exactly at the cap is read and parsed.
    error.clear();
    std::string at_cap = "GET /health HTTP/1.1\r\nX-Pad: ";
    at_cap.append(kCap - at_cap.size() - 4, 'a');
    at_cap += "\r\n\r\n";
    CHECK(parse(at_cap, &request, &error) == HttpParseStatus::Complete);
    CHECK(request.path == "/health");
    error.clear();
    const std::string large_body =
        "POST /generate HTTP/1.1\r\nContent-Length: 1048577\r\n\r\n";
    CHECK(parse(large_body, &request, &error) == HttpParseStatus::TooLarge);
}

void check_metrics_text() {
    using instinct::frontend::prometheus_metrics;
    using instinct::frontend::StatsSnapshot;
    StatsSnapshot zero;
    const std::string zero_text = prometheus_metrics(zero);
    CHECK(zero_text.find("# HELP instinct_requests_total ") != std::string::npos);
    CHECK(zero_text.find("# TYPE instinct_requests_total counter\n") !=
          std::string::npos);
    CHECK(zero_text.find("instinct_requests_total 0\n") != std::string::npos);
    CHECK(zero_text.find("instinct_queue_depth 0\n") != std::string::npos);
    CHECK(zero_text.find("instinct_queue_seconds_total 0.000000\n") !=
          std::string::npos);
    CHECK(!zero_text.empty() && zero_text.back() == '\n');

    StatsSnapshot stats;
    stats.requests = 3;
    stats.generation_ns = 5000000;
    stats.score_ns = 6000000;
    stats.queue_ns = 5000000;
    stats.queue_depth = 10;
    stats.active = 11;
    stats.prefill_cache_capacity_entries = 8;
    const std::string text = prometheus_metrics(stats);
    CHECK(text.find("instinct_requests_total 3\n") != std::string::npos);
    CHECK(text.find("# TYPE instinct_queue_depth gauge\n") != std::string::npos);
    CHECK(text.find("instinct_queue_depth 10\n") != std::string::npos);
    CHECK(text.find("instinct_active_requests 11\n") != std::string::npos);
    CHECK(text.find("instinct_generation_seconds_total 0.005000\n") !=
          std::string::npos);
    CHECK(text.find("instinct_score_seconds_total 0.006000\n") !=
          std::string::npos);
    CHECK(text.find("instinct_queue_seconds_total 0.005000\n") !=
          std::string::npos);
    CHECK(text.find("instinct_prefill_cache_capacity_entries 8\n") !=
          std::string::npos);

    // One HELP line and one sample per metric; the count is pinned so a new
    // StatsSnapshot field cannot silently miss /metrics.
    std::size_t help_lines = 0;
    std::size_t sample_lines = 0;
    for (std::size_t start = 0; start < text.size();) {
        const std::size_t end = text.find('\n', start);
        CHECK(end != std::string::npos);
        if (text.compare(start, 7, "# HELP ") == 0) ++help_lines;
        if (text[start] != '#') ++sample_lines;
        start = end + 1;
    }
    CHECK(help_lines == 33);
    CHECK(sample_lines == 33);
}

void check_model_json() {
    instinct::frontend::ModelInfo info;
    info.context_length = 262144;
    info.vocab_size = 248320;
    info.eos_token = 248044;
    info.prefill_chunk = 128;
    info.max_connections = 128;
    info.max_concurrency = 1;
    info.max_queued = 16;
    info.idle_timeout_ms = 1000;
    info.backend = "cuda";
    info.im_start_token = 151644;
    info.im_end_token = 151645;
    info.build_commit = "0123456789abcdef";
    info.build_dirty = false;
    CHECK(instinct::frontend::json_model_info(info) ==
          "{\"context_length\":262144,\"vocab_size\":248320,"
          "\"eos_token\":248044,\"prefill_chunk\":128,"
          "\"backend\":\"cuda\",\"max_body_bytes\":2883584,"
          "\"max_header_bytes\":" +
              std::to_string(instinct::frontend::kMaxHeaderBytes) + ","
          "\"max_samples\":" + std::to_string(
              instinct::frontend::kMaxGenerateSamples) +
          ",\"max_score_continuations\":" + std::to_string(
              kMaxScoreContinuations) +
          ",\"max_timeout_ms\":" + std::to_string(kMaxTimeoutMs) +
          ",\"max_connections\":128,\"max_concurrency\":1,\"max_queued\":16,"
          "\"idle_timeout_ms\":1000,\"mtp\":false,"
          "\"chat\":{\"im_start_token\":151644,\"im_end_token\":151645},"
          "\"build\":{\"commit\":\"0123456789abcdef\",\"dirty\":false}}");

    // The draft head is a per-checkpoint fact a client needs before it asks
    // for speculative decode; it is advertised, not inferred from a 400.
    info.mtp = true;
    CHECK(instinct::frontend::json_model_info(info).find("\"mtp\":true") !=
          std::string::npos);
    info.mtp = false;

    // A build without a stamp reports an unknown commit rather than a blank.
    info.build_commit = std::string_view{};
    info.build_dirty = true;
    const std::string unstamped = instinct::frontend::json_model_info(info);
    const std::string suffix = "\"build\":{\"commit\":null,\"dirty\":true}}";
    CHECK(unstamped.compare(unstamped.size() - suffix.size(),
                            suffix.size(), suffix) == 0);
}

void check_request_body_limit() {
    using instinct::frontend::request_body_limit;
    // 248320 ids need 6 digits; 262144 tokens at 7 bytes each is 1835008,
    // plus the 1 MiB slack.
    CHECK(request_body_limit(248320, 262144) == 1835008u + (1u << 20));
    // Tiny models: the slack dominates, so the limit stays generous.
    CHECK(request_body_limit(10, 1) == 1u * 2 + (1u << 20));
    CHECK(request_body_limit(0, 0) == 1u << 20);
    // The limit always leaves room for more than the CSV of a full context.
    CHECK(request_body_limit(100000, 4096) > 4096u * 6);
}

void check_stats_json() {
    using instinct::frontend::json_stats;
    using instinct::frontend::StatsSnapshot;
    StatsSnapshot zero;
    CHECK(json_stats(zero) ==
          "{\"requests\":0,\"queue_rejected\":0,\"queue_abandoned\":0,"
          "\"generations\":0,\"speculative_generations\":0,"
          "\"speculative_drafts\":0,\"speculative_accepted\":0,"
          "\"prefill_cache_hits\":0,\"prefill_cache_prefix_hits\":0,"
          "\"prefill_cache_reused_tokens\":0,\"prefill_cache_misses\":0,"
          "\"prefill_cache_entries\":0,\"prefill_cache_tokens\":0,"
          "\"prefill_cache_evictions\":0,\"prefill_cache_capacity_tokens\":0,"
          "\"prefill_cache_capacity_entries\":0,"
          "\"scores\":0,\"completed\":0,\"cancelled\":0,"
          "\"failed\":0,\"score_completed\":0,\"score_failed\":0,"
          "\"score_cancelled\":0,"
          "\"prompt_tokens\":0,\"generated_tokens\":0,\"scored_tokens\":0,"
          "\"generation_ns\":0,\"score_ns\":0,\"queue_ns\":0,"
          "\"queue_depth\":0,\"connections_rejected\":0,"
          "\"requests_reused\":0,\"active\":0}");
    StatsSnapshot stats;
    stats.requests = 3;
    stats.queue_rejected = 4;
    stats.queue_abandoned = 5;
    stats.queue_ns = 20;
    stats.generations = 6;
    stats.speculative_generations = 15;
    stats.speculative_drafts = 16;
    stats.speculative_accepted = 17;
    stats.prefill_cache_hits = 18;
    stats.prefill_cache_prefix_hits = 4;
    stats.prefill_cache_reused_tokens = 2048;
    stats.prefill_cache_misses = 19;
    stats.prefill_cache_entries = 2;
    stats.prefill_cache_tokens = 2048;
    stats.prefill_cache_evictions = 3;
    stats.prefill_cache_capacity_tokens = 32768;
    stats.prefill_cache_capacity_entries = 8;
    stats.scores = 7;
    stats.completed = 8;
    stats.cancelled = 9;
    stats.failed = 10;
    stats.score_completed = 11;
    stats.score_failed = 12;
    stats.score_cancelled = 13;
    stats.prompt_tokens = 14;
    stats.generated_tokens = 34;
    stats.scored_tokens = 35;
    stats.generation_ns = 5000000;
    stats.score_ns = 6000000;
    stats.queue_depth = 10;
    stats.connections_rejected = 12;
    stats.requests_reused = 7;
    stats.active = 11;
    CHECK(json_stats(stats) ==
          "{\"requests\":3,\"queue_rejected\":4,\"queue_abandoned\":5,"
          "\"generations\":6,\"speculative_generations\":15,"
          "\"speculative_drafts\":16,\"speculative_accepted\":17,"
          "\"prefill_cache_hits\":18,\"prefill_cache_prefix_hits\":4,"
          "\"prefill_cache_reused_tokens\":2048,\"prefill_cache_misses\":19,"
          "\"prefill_cache_entries\":2,\"prefill_cache_tokens\":2048,"
          "\"prefill_cache_evictions\":3,\"prefill_cache_capacity_tokens\":32768,"
          "\"prefill_cache_capacity_entries\":8,"
          "\"scores\":7,\"completed\":8,\"cancelled\":9,"
          "\"failed\":10,\"score_completed\":11,\"score_failed\":12,"
          "\"score_cancelled\":13,"
          "\"prompt_tokens\":14,\"generated_tokens\":34,\"scored_tokens\":35,"
          "\"generation_ns\":5000000,\"score_ns\":6000000,\"queue_ns\":20,"
          "\"queue_depth\":10,\"connections_rejected\":12,"
          "\"requests_reused\":7,\"active\":11}");
}

void check_score_query() {
    std::string error;
    const auto query =
        parse_score_query("tokens=1,2,3&continuation=4,5&timeout_ms=250", &error);
    CHECK(query.has_value());
    CHECK(query->tokens == std::vector<std::int32_t>({1, 2, 3}));
    CHECK(query->continuations.size() == 1);
    CHECK(query->continuations[0] == std::vector<std::int32_t>({4, 5}));
    CHECK(query->timeout_ms == 250);

    const auto batch =
        parse_score_query("tokens=1&continuation=2,3&continuation=4", &error);
    CHECK(batch.has_value());
    CHECK(batch->continuations.size() == 2);
    CHECK(batch->continuations[0] == std::vector<std::int32_t>({2, 3}));
    CHECK(batch->continuations[1] == std::vector<std::int32_t>({4}));

    const char* invalid[] = {
        "",
        "tokens=1",
        "continuation=2",
        "tokens=&continuation=1",
        "tokens=1&continuation=",
        "tokens=1&tokens=2&continuation=3",
        "tokens=1&continuation=2&unknown=3",
        "tokens=1&continuation=-1",
        "tokens=1&continuation=2&",
        "tokens=1&continuation=2&timeout_ms=-1",
        "tokens=1&continuation=2&timeout_ms=1&timeout_ms=2",
    };
    for (const char* text : invalid) {
        CHECK(!parse_score_query(text, &error).has_value());
        CHECK(!error.empty());
    }
    const std::string score_over_timeout =
        "tokens=1&continuation=2&timeout_ms=" +
        std::to_string(kMaxTimeoutMs + 1);
    CHECK(!parse_score_query(score_over_timeout, &error).has_value());
    CHECK(!error.empty());

    std::string too_many = "tokens=1";
    for (int i = 0; i <= kMaxScoreContinuations; ++i) {
        too_many += "&continuation=2";
    }
    CHECK(!parse_score_query(too_many, &error).has_value());
    CHECK(error.find("too many continuations") != std::string::npos);

    instinct::frontend::ScoreTimings timings;
    timings.cache_n = 1;
    timings.prompt_n = 2;
    timings.scored_n = 3;
    timings.forwarded_n = 2;
    timings.prompt_ns = 1500000;
    timings.scored_ns = 2400000;
    timings.queue_ns = 3000000;
    const std::string score_timings =
        "\"timings\":{\"queue_ms\":3.000,\"cache_n\":1,\"prompt_n\":2,"
        "\"prompt_ms\":1.500,"
        "\"scored_n\":3,\"forwarded_n\":2,\"scored_ms\":2.400}";

    instinct::frontend::ScoreResult raw;
    raw.logprobs = {0.0f, -1.5f};
    CHECK(json_score_result(raw, timings) ==
          "{\"logprobs\":[0,-1.5],\"total_logprob\":-1.5,"
          "\"cancelled\":false," + score_timings + "}");

    instinct::frontend::ScoreResult first;
    first.logprobs = {0.0f};
    instinct::frontend::ScoreResult second;
    second.logprobs = {-1.5f, -2.0f};
    CHECK(instinct::frontend::json_score_results({first, second}, timings) ==
          "{\"results\":[{\"logprobs\":[0],\"total_logprob\":0,"
          "\"cancelled\":false},{\"logprobs\":[-1.5,-2],"
          "\"total_logprob\":-3.5,\"cancelled\":false}]," +
          score_timings + "}");
}

void check_penalty_query() {
    std::string error;
    const auto query = parse_generate_query(
        "tokens=1&penalty_last_n=64&penalty_repeat=1.2&penalty_freq=0.5"
        "&penalty_present=-0.25",
        7, &error);
    CHECK(query.has_value());
    CHECK(query->sampling.penalty_last_n == 64);
    CHECK(query->sampling.penalty_repeat == 1.2f);
    CHECK(query->sampling.penalty_freq == 0.5f);
    CHECK(query->sampling.penalty_present == -0.25f);

    // Defaults keep every penalty disabled.
    const auto defaults = parse_generate_query("tokens=1", 7, &error);
    CHECK(defaults.has_value());
    CHECK(defaults->sampling.penalty_last_n == 0);
    CHECK(defaults->sampling.penalty_repeat == 1.0f);
    CHECK(defaults->sampling.penalty_freq == 0.0f);
    CHECK(defaults->sampling.penalty_present == 0.0f);

    const char* invalid[] = {
        "tokens=1&penalty_last_n=-1",
        "tokens=1&penalty_repeat=0",
        "tokens=1&penalty_repeat=-1",
        "tokens=1&penalty_freq=nan",
        "tokens=1&penalty_present=inf",
        "tokens=1&penalty_last_n=1&penalty_last_n=2",
    };
    for (const char* text : invalid) {
        CHECK(!parse_generate_query(text, 7, &error).has_value());
        CHECK(!error.empty());
    }
}

void check_invalid_queries() {
    const char* invalid[] = {
        "",
        "max_new_tokens=1",
        "tokens=",
        "tokens=1,",
        "tokens=1,2&tokens=3",
        "tokens=1&unknown=2",
        "tokens=1&max_new_tokens=0",
        "tokens=1&temperature=-1",
        "tokens=1&temperature=nan",
        "tokens=1&temperature=inf",
        "tokens=1&top_k=-1",
        "tokens=1&top_p=0",
        "tokens=1&top_p=1.1",
        "tokens=1&min_p=-0.1",
        "tokens=1&min_p=1.1",
        "tokens=1&min_p=nan",
        "tokens=1&min_p=0.1&min_p=0.2",
        "tokens=1&typical_p=-0.1",
        "tokens=1&typical_p=1.1",
        "tokens=1&typical_p=nan",
        "tokens=1&typical_p=0.5&typical_p=0.6",
        "tokens=1&logit_bias=",
        "tokens=1&logit_bias=123",
        "tokens=1&logit_bias=123:",
        "tokens=1&logit_bias=:1",
        "tokens=1&logit_bias=123:inf",
        "tokens=1&logit_bias=123:1e7",
        "tokens=1&logit_bias=-1:0.5",
        "tokens=1&logit_bias=1:0.5,",
        "tokens=1&logit_bias=1:0.5&logit_bias=2:0.5",
        "tokens=1&n=0",
        "tokens=1&n=65",
        "tokens=1&n=2&n=3",
        "tokens=1&n=2&stream=1",
        "tokens=1&n=2",
        "tokens=1&timeout_ms=-1",
        "tokens=1&timeout_ms=1&timeout_ms=2",
        "tokens=1&seed=-1",
        "tokens=1&eos=-2",
        "tokens=1&stream=2",
        "tokens=1&speculative=2",
        "tokens=1&speculative=1&speculative=1",
        "tokens=1&speculative=1&temperature=1",
        "tokens=1&speculative=1&top_k=1",
        "tokens=1&speculative=1&min_p=0.1",
        "tokens=1&speculative=1&penalty_last_n=1",
        "tokens=1&speculative=1&logit_bias=1:0.5",
        "tokens=1&speculative=1&n=2&temperature=1",
        "tokens=1&stop=",
        "tokens=1&stop=-1",
        "tokens=1&stop=1&stop=2",
        "tokens=1&stop=1,",
        "tokens=1&",
    };
    for (const char* query : invalid) {
        std::string error;
        CHECK(!parse_generate_query(query, 7, &error).has_value());
        CHECK(!error.empty());
    }
    const std::string over_timeout =
        "tokens=1&timeout_ms=" + std::to_string(kMaxTimeoutMs + 1);
    std::string error;
    CHECK(!parse_generate_query(over_timeout, 7, &error).has_value());
    CHECK(!error.empty());
    const std::string over_max_new_tokens =
        "tokens=1&max_new_tokens=" +
        std::to_string(static_cast<long long>(std::numeric_limits<int>::max()) + 1);
    CHECK(!parse_generate_query(over_max_new_tokens, 7, &error).has_value());
    CHECK(!error.empty());
}

void check_output_format() {
    GenerateResult result;
    result.tokens = {1, 2};
    result.logprobs = {0.0f, -1.5f};
    result.finish_reason = FinishReason::MaxTokens;
    RequestTimings timings;
    timings.cache_n = 1;
    timings.prompt_n = 3;
    timings.predicted_n = 2;
    timings.decode_steps = 1;
    timings.queue_ns = 3000000;
    timings.prompt_ns = 1500000;
    timings.predicted_ns = 2400000;
    const std::string timings_json =
        "\"timings\":{\"queue_ms\":3.000,\"cache_n\":1,\"prompt_n\":3,"
        "\"prompt_ms\":1.500,"
        "\"predicted_n\":2,\"predicted_ms\":2.400,\"decode_steps\":1}";
    CHECK(json_generate_result(result, timings) ==
          "{\"tokens\":[1,2],\"logprobs\":[0,-1.5],\"finish_reason\":\"max_tokens\","
          + timings_json + "}");

    result.finish_reason = FinishReason::Eos;
    CHECK(json_generate_result(result, timings).find("\"finish_reason\":\"eos\"") !=
          std::string::npos);
    result.finish_reason = FinishReason::Cancelled;
    CHECK(json_generate_result(result, timings).find("\"finish_reason\":\"cancelled\"") !=
          std::string::npos);

    result.finish_reason = FinishReason::MaxTokens;
    GenerateResult second;
    second.tokens = {2, 3};
    second.logprobs = {-1.5f, -2.0f};
    second.finish_reason = FinishReason::Eos;
    CHECK(instinct::frontend::json_generate_results({result, second}, timings) ==
          "{\"results\":[{\"tokens\":[1,2],\"logprobs\":[0,-1.5],"
          "\"finish_reason\":\"max_tokens\"},{\"tokens\":[2,3],"
          "\"logprobs\":[-1.5,-2],\"finish_reason\":\"eos\"}]," +
          timings_json + "}");

    GenerateResult speculative;
    speculative.tokens = {1, 2};
    speculative.logprobs = {0.0f, 0.0f};
    speculative.finish_reason = FinishReason::MaxTokens;
    speculative.speculative = instinct::frontend::SpeculativeCounts{2, 1};
    CHECK(json_generate_result(speculative, timings) ==
          "{\"tokens\":[1,2],\"logprobs\":[0,0],"
          "\"finish_reason\":\"max_tokens\","
          "\"speculative_drafts\":2,\"speculative_accepted\":1," +
          timings_json + "}");
    CHECK(sse_finish_event(speculative, timings) ==
          "data: {\"finish_reason\":\"max_tokens\","
          "\"speculative_drafts\":2,\"speculative_accepted\":1," +
          timings_json + "}\n\n");

    StepResult step;
    step.token = 5;
    step.logprob = 0.25f;
    CHECK(sse_token_event(step) ==
          "data: {\"token\":5,\"logprob\":0.25,\"done\":false}\n\n");
    step.done = true;
    CHECK(sse_token_event(step) ==
          "data: {\"token\":5,\"logprob\":0.25,\"done\":true}\n\n");
    // A failure after the head went out has no status line left: the frame is
    // the client's only signal that the stream did not end on its own.
    CHECK(sse_error_event("generation failed") ==
          "data: {\"error\":\"generation failed\"}\n\n");
    GenerateResult eos_result;
    eos_result.finish_reason = FinishReason::Eos;
    const RequestTimings zero;
    CHECK(sse_finish_event(eos_result, zero) ==
          "data: {\"finish_reason\":\"eos\",\"timings\":{\"queue_ms\":0.000,"
          "\"cache_n\":0,\"prompt_n\":0,\"prompt_ms\":0.000,\"predicted_n\":0,"
          "\"predicted_ms\":0.000,\"decode_steps\":0}}\n\n");
}
}  // namespace

int main() {
    try {
        check_valid_query();
        check_routing();
        check_request_framing();
        check_stats_json();
        check_metrics_text();
        check_model_json();
        check_request_body_limit();
        check_score_query();
        check_penalty_query();
        check_invalid_queries();
        check_output_format();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "http frontend tests passed\n";
}
