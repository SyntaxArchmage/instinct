#include "frontend/http.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using instinct::frontend::FinishReason;
using instinct::frontend::GenerateResult;
using instinct::frontend::json_generate_result;
using instinct::frontend::parse_generate_query;
using instinct::frontend::sse_finish_event;
using instinct::frontend::sse_token_event;
using instinct::frontend::StepResult;

namespace {
#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (0)

void check_valid_query() {
    std::string error;
    const auto query = parse_generate_query(
        "tokens=1,2,3&max_new_tokens=5&temperature=0.5&top_k=10&top_p=0.9&seed=42"
        "&eos=7&stream=1",
        11, &error);
    CHECK(query.has_value());
    CHECK(query->tokens == std::vector<std::int32_t>({1, 2, 3}));
    CHECK(query->max_new_tokens == 5);
    CHECK(query->sampling.temperature == 0.5f);
    CHECK(query->sampling.top_k == 10);
    CHECK(query->sampling.top_p == 0.9f);
    CHECK(query->sampling.seed == 42);
    CHECK(query->eos_token == 7);
    CHECK(query->stream);

    const auto defaults = parse_generate_query("tokens=5", 11, &error);
    CHECK(defaults.has_value());
    CHECK(defaults->tokens == std::vector<std::int32_t>({5}));
    CHECK(defaults->max_new_tokens == 1);
    CHECK(defaults->eos_token == 11);
    CHECK(defaults->sampling.temperature == 0.0f);
    CHECK(defaults->sampling.top_k == 0);
    CHECK(defaults->sampling.top_p == 1.0f);
    CHECK(defaults->sampling.seed == 0);
    CHECK(!defaults->stream);
}

void check_routing() {
    using instinct::frontend::Route;
    using instinct::frontend::route_request;
    CHECK(route_request("/health", "GET") == Route::Health);
    CHECK(route_request("/health", "POST") == Route::MethodNotAllowed);
    CHECK(route_request("/generate", "GET") == Route::Generate);
    CHECK(route_request("/generate", "POST") == Route::Generate);
    CHECK(route_request("/generate", "PUT") == Route::MethodNotAllowed);
    CHECK(route_request("/", "GET") == Route::NotFound);
    CHECK(route_request("/generate/", "GET") == Route::NotFound);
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
        "tokens=1&max_new_tokens=1048577",
        "tokens=1&temperature=-1",
        "tokens=1&temperature=nan",
        "tokens=1&temperature=inf",
        "tokens=1&top_k=-1",
        "tokens=1&top_p=0",
        "tokens=1&top_p=1.1",
        "tokens=1&seed=-1",
        "tokens=1&eos=-2",
        "tokens=1&stream=2",
        "tokens=1&",
    };
    for (const char* query : invalid) {
        std::string error;
        CHECK(!parse_generate_query(query, 7, &error).has_value());
        CHECK(!error.empty());
    }
}

void check_output_format() {
    GenerateResult result;
    result.tokens = {1, 2};
    result.logprobs = {0.0f, -1.5f};
    result.finish_reason = FinishReason::MaxTokens;
    CHECK(json_generate_result(result) ==
          "{\"tokens\":[1,2],\"logprobs\":[0,-1.5],\"finish_reason\":\"max_tokens\"}");

    result.finish_reason = FinishReason::Eos;
    CHECK(json_generate_result(result).find("\"finish_reason\":\"eos\"") !=
          std::string::npos);
    result.finish_reason = FinishReason::Cancelled;
    CHECK(json_generate_result(result).find("\"finish_reason\":\"cancelled\"") !=
          std::string::npos);

    StepResult step;
    step.token = 5;
    step.logprob = 0.25f;
    CHECK(sse_token_event(step) ==
          "data: {\"token\":5,\"logprob\":0.25,\"done\":false}\n\n");
    step.done = true;
    CHECK(sse_token_event(step) ==
          "data: {\"token\":5,\"logprob\":0.25,\"done\":true}\n\n");
    CHECK(sse_finish_event(FinishReason::Eos) ==
          "data: {\"finish_reason\":\"eos\"}\n\n");
}
}  // namespace

int main() {
    try {
        check_valid_query();
        check_routing();
        check_penalty_query();
        check_invalid_queries();
        check_output_format();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "http frontend tests passed\n";
}
