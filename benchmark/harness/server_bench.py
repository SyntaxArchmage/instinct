#!/usr/bin/env python3
"""Exploratory HTTP readout for the token-ID server and its prompt cache.

Starts `instinct-server`, drives a repeat/alternate/cycle/growth prompt workload
over HTTP (`/generate` or `/score`), and records wall time plus the cache
counters and request timings from the server. This is not a gate; see
docs/design/19-perf-readout.md for the readout policy.

Example:
  python3 benchmark/harness/server_bench.py --model <gguf> \\
      --prompt-tokens 1024 --requests 6 --pattern alternate --compare-cache
"""

from __future__ import annotations

import argparse
import functools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_suite  # noqa: E402

DEFAULT_SERVER = bench.DEFAULT_SERVER
DEFAULT_CACHE_TOKENS = 32768
MAX_CACHE_TOKENS = 1 << 20  # mirrors --prefill-cache-tokens in the server
DEFAULT_CACHE_ENTRIES = 8
MAX_CACHE_ENTRIES = 1024  # mirrors --prefill-cache-entries in the server
# The key `--continuations` is bounded by; read from `/model`, not copied.
MAX_SCORE_LIMIT_KEY = "max_score_continuations"
DEFAULT_HOT_PROMPTS = 4
# The burst uses its own token range so no burst prompt can hit the sequential
# leg's prefix cache and turn a cold prefill into a partial one.
BURST_PROMPT_START = 200000
CACHE_TAGS = ("hit", "prefix", "miss", "uncached", "ineligible")
# The exploratory readout's schema id; the matrix report reads the same id.
READOUT_SCHEMA = "instinct-server-readout.v3"
# Cache-skipped samples are pure prompt prefill; a miss is dominated by the
# fill but still includes clone/store, so its rate is a lower bound.
PREFILL_RATE_TAGS = ("miss", "uncached", "ineligible")
RATE_METRICS = {
    "generate": ("decode_tokens_per_s", "decode"),
    "score": ("scored_forward_tokens_per_s", "scored-fwd"),
}
TIMING_KEYS = {
    "generate": ("predicted_n", "predicted_ms", "decode_steps"),
    "score": ("scored_n", "forwarded_n", "scored_ms"),
}


def parse_cache_count(text: str, name: str, maximum: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{name} must be an integer")
    if not 0 <= value <= maximum:
        raise argparse.ArgumentTypeError(f"{name} must be in [0, {maximum}]")
    return value


def max_queued_value(text: str) -> int:
    """Mirror of the server's --max-queued bound (and of server_parity's)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("max-queued must be an integer")
    if not 1 <= value <= bench.SERVER_MAX_QUEUED_LIMIT:
        raise argparse.ArgumentTypeError(
            f"max-queued must be in [1, {bench.SERVER_MAX_QUEUED_LIMIT}]")
    return value


def parse_cache_budget(text: str) -> int:
    return parse_cache_count(text, "cache budget", MAX_CACHE_TOKENS)


def parse_cache_budgets(text: str) -> list[int]:
    return [parse_cache_budget(value) for value in text.split(",")]


def parse_cache_entries(text: str) -> int:
    return parse_cache_count(text, "cache entries", MAX_CACHE_ENTRIES)


def parse_cache_entry_list(text: str) -> list[int]:
    return [parse_cache_entries(value) for value in text.split(",")]


def cache_disabled(budget_tokens: int, entries: int) -> bool:
    # Mirrors PrefillCache::enabled(): either cap being zero disables the cache.
    return budget_tokens == 0 or entries == 0


def variant_key(budget: int, entries: int | None) -> tuple | str:
    effective = DEFAULT_CACHE_ENTRIES if entries is None else entries
    if cache_disabled(budget, effective):
        return "disabled"
    return budget, effective


def plan_variants(cache_tokens: int | None, cache_budgets: list[int] | None,
                  cache_entries: list[int] | None,
                  compare_cache: bool) -> list[tuple[int, int | None]]:
    """Expands the cache sweep axes into variants. A None entry limit means the
    server default; all cache-disabled specs collapse to one server startup."""
    tokens = DEFAULT_CACHE_TOKENS if cache_tokens is None else cache_tokens
    budgets = cache_budgets if cache_budgets is not None else [tokens]
    entries = cache_entries if cache_entries is not None else [None]
    if compare_cache:
        budgets = [0, *budgets]
    specs = [(budget, entry) for budget in budgets for entry in entries]
    unique = {}
    for spec in specs:
        unique.setdefault(variant_key(*spec), spec)
    return list(unique.values())


def make_prompt(start: int, count: int) -> tuple[str, int]:
    tokens = bench.range_prompt_tokens(start, count)
    return bench.token_csv(tokens), count


def launched_shape(args) -> dict:
    """The flags the readout labels the run with; None means the server default.

    An unset flag is not compared: the server's own value is the effective
    default, and the `/model` snapshot is what records it.
    """
    shape = {"backend": args.backend, "prefill_chunk": args.prefill_chunk}
    for key in ("max_concurrency", "max_queued"):
        value = getattr(args, key)
        if value is not None:
            shape[key] = value
    return shape


def echo_errors(server_model: dict, launched: dict) -> list[str]:
    """Where the server's `/model` disagrees with the shape the run launched."""
    return [f"{key}: launched {value!r}, /model says "
            f"{server_model.get(key)!r}"
            for key, value in launched.items()
            if server_model.get(key) != value]


def consistent_model(runs: list[tuple[dict, dict]]) -> dict:
    """The run-wide `/model`; every variant's server must have seen the same one.

    The cache spec is the only per-variant argv difference today, and `/model`
    has no cache field. Checking the premise instead of trusting a comment keeps
    a future per-variant field from making the top-level snapshot describe only
    the first server.
    """
    model = runs[0][1]
    for offset, (_, other) in enumerate(runs[1:], start=1):
        if other != model:
            bench.fail(f"variant {offset} advertises a different /model shape "
                       f"than variant 0", bench.EXIT_REGRESSION)
    return model


def preflight(args, model: dict, prompts: list[tuple[str, int]]) -> None:
    """Refuse a workload the server's advertised request bounds cannot accept.

    The server rejects these at parse time (400 for a request field, 413 for
    the body); without the preflight the readout would fail request by request
    after the model load. The checks mirror the server's contract: prompt plus
    budget fits the context (n is per-sample, the last score continuation token
    is never consumed), n fits max_samples, and a score batch body fits
    max_body_bytes. A generate body needs no separate check: its cap is derived
    from the context, so a prompt that fits the context also fits the body.
    """
    if not prompts:
        return

    def advertised(key: str) -> int:
        value = bench.positive_cap(model, key)
        if value is None:
            bench.fail(f"/model does not advertise {key}",
                       bench.EXIT_REGRESSION)
        return value

    context = advertised("context_length")
    longest_csv, longest = max(prompts, key=lambda prompt: prompt[1])
    if args.mode == "score":
        # The last continuation token is scored but never consumed.
        needed = longest + args.continuation_tokens - 1
        if needed > context:
            bench.fail(f"prompt {longest} + continuation "
                       f"{args.continuation_tokens} - 1 = {needed} exceeds "
                       f"context_length {context}", bench.EXIT_USAGE)
        body = score_body(longest_csv, args.continuations,
                          args.continuation_tokens).encode()
        max_body = advertised("max_body_bytes")
        if len(body) > max_body:
            bench.fail(f"score request body {len(body)} bytes exceeds "
                       f"max_body_bytes {max_body}", bench.EXIT_USAGE)
        return
    needed = longest + args.max_new_tokens
    if needed > context:
        bench.fail(f"prompt {longest} + max_new_tokens "
                   f"{args.max_new_tokens} = {needed} exceeds context_length "
                   f"{context}", bench.EXIT_USAGE)
    max_samples = advertised("max_samples")
    if args.n > max_samples:
        bench.fail(f"n {args.n} exceeds the server's max_samples "
                   f"{max_samples}", bench.EXIT_USAGE)


CONTINUATION_START = 100000


def make_continuation(index: int, count: int) -> str:
    return make_prompt(CONTINUATION_START + index * (count + 1), count)[0]


def score_body(tokens: str, continuations: int, continuation_tokens: int) -> str:
    return bench.score_body(tokens, [
        make_continuation(index, continuation_tokens)
        for index in range(continuations)
    ])


def generate_request(args, tokens: str, stream: bool = False) -> bytes:
    """The /generate body the sequential and burst legs send; a divergence
    would invalidate the comparison between them. EOS is disabled so every
    request spends its whole budget, whatever the model's default is."""
    return bench.generate_body(
        tokens, args.max_new_tokens, args.n, eos=-1,
        temperature=1.0 if args.n > 1 else 0.0,
        speculative=args.speculative, stream=stream).encode()


def read_stats(port: int) -> dict:
    return bench.http_json(f"http://127.0.0.1:{port}/stats", 5.0)[1]


def burst_tokens(base: int, count: int) -> list[tuple[str, int]]:
    """Prompt token lists for the concurrent leg, disjoint from the others."""
    return [make_prompt(BURST_PROMPT_START + index * (base + 1), base)
            for index in range(count)]


def leg_request(args, tokens: str) -> tuple[str, bytes]:
    """The request both legs send for one prompt, keyed by mode.

    One builder so a per-mode knob cannot change the burst's workload without
    the sequential leg's (and vice versa). `generate_request` already carries
    the same guarantee inside /generate.
    """
    if args.mode == "score":
        return "/score", score_body(tokens, args.continuations,
                                    args.continuation_tokens).encode()
    return "/generate", generate_request(args, tokens, stream=args.stream)


def summarize_burst(result: bench.BurstResult, expected_length: int,
                    samples: int) -> dict:
    """The server readout's additions to the shared burst measurement.

    The queueing decomposition is engine-only, and the per-request ITL stays
    here rather than in `bench.burst_summary`: server_compare validates its
    (JSON-only) burst against a closed schema, where the field would always be
    n=0. Only the per-request median is kept, matching the sequential leg; the
    within-request jitter is not part of this exploratory readout.

    The burst replays the sequential workload, so a reply that did not spend
    the whole budget would silently lower wall, TTFT and req/s; it is refused
    here. The check is per result, not on the total: a group (`n > 1`) or a
    score batch must answer with `samples` per-result lists of
    `expected_length` each, and a sum could hide a short or missing sample
    behind a long one.
    """
    lengths = [[len(stream) for stream in sample["streams"]]
               for sample in result.samples]
    expected = [expected_length] * samples
    if any(length != expected for length in lengths):
        bench.fail(f"a burst reply has per-sample lengths {lengths}, "
                   f"expected {expected}", bench.EXIT_PARTIAL)
    queue_ms = [sample["queue_ms"] for sample in result.samples]
    return {
        **bench.burst_summary(result),
        # One observation per request, like the sequential stream readout.
        # A JSON burst carries none; median_mad then reports n=0.
        "itl_ms": bench.median_mad([sample.get("itl_ms")
                                    for sample in result.samples]),
        "queue_ms": bench.median_mad(queue_ms),
        "max_queue_ms": max(queue_ms),
        "queued": sum(1 for value in queue_ms if value > 0),
        "peak_queue_depth": result.peaks["max_depth"],
    }


def server_command(args, port: int,
                   cache: tuple[int, int | None]) -> list[str]:
    """The server argv every startup in this harness uses.

    One builder so the `/model` read and the measured variant cannot describe
    differently configured servers. The cache spec is the only per-variant
    difference, and `/model` carries no cache field, which is what lets one
    capture describe the whole run.
    """
    command = [str(args.server), "--model", str(args.model),
               "--backend", args.backend, "--port", str(port),
               "--prefill-chunk", str(args.prefill_chunk)]
    cache_tokens, cache_entries = cache
    command += ["--prefill-cache-tokens", str(cache_tokens)]
    if cache_entries is not None:
        command += ["--prefill-cache-entries", str(cache_entries)]
    if args.max_concurrency is not None:
        command += ["--max-concurrency", str(args.max_concurrency)]
    if args.max_queued is not None:
        command += ["--max-queued", str(args.max_queued)]
    return command


def run_variant(args, cache_tokens: int, cache_entries: int | None,
                prompts: list[tuple[str, int]], port: int, hardware: dict,
                burst: bool = False) -> tuple[dict, dict]:
    bench.check_gpu_idle(hardware)
    command = server_command(args, port, (cache_tokens, cache_entries))
    process, log_path = bench.start_server(command, port, args.startup_timeout_s,
                                     "instinct-server-")
    try:
        # The caps are independent of the cache spec, so this server's answer
        # is authoritative for every variant that follows: read it here rather
        # than paying a second model load for a probe.
        model = bench.server_model_info(port, args.request_timeout_s)
        # The server's own advertisement decides whether MTP exists; a copied
        # flag would let the harness run one model's workload against another.
        if args.speculative:
            mtp = bench.mtp_reported(model)
            if mtp is None:
                bench.fail("/model mtp is not a boolean",
                           bench.EXIT_REGRESSION)
            if not mtp:
                bench.fail("--speculative requires a model whose /model "
                           "reports mtp", bench.EXIT_USAGE)
        if args.mode == "score":
            limit = bench.positive_cap(model, MAX_SCORE_LIMIT_KEY)
            if limit is None:
                bench.fail(f"/model does not advertise {MAX_SCORE_LIMIT_KEY}",
                           bench.EXIT_REGRESSION)
            if args.continuations > limit:
                bench.fail(f"continuations {args.continuations} exceeds the "
                           f"server's {MAX_SCORE_LIMIT_KEY} {limit}",
                           bench.EXIT_USAGE)
        burst_prompts = (burst_tokens(args.prompt_tokens, args.concurrency)
                         if burst else [])
        preflight(args, model, prompts + burst_prompts)
        initial = read_stats(port)
        capacity_tokens = int(initial.get("prefill_cache_capacity_tokens",
                                          cache_tokens))
        default_entries = (DEFAULT_CACHE_ENTRIES if cache_entries is None
                           else cache_entries)
        capacity_entries = int(initial.get("prefill_cache_capacity_entries",
                                           default_entries))
        cache_enabled = not cache_disabled(capacity_tokens, capacity_entries)
        previous = initial
        samples = []
        itls_by_tag = {tag: [] for tag in CACHE_TAGS}
        score = args.mode == "score"
        # One request's whole output, shared by the sequential and burst legs so
        # the two cannot price the same workload with different budgets. A
        # score variant has no token budget.
        budget = None if score else args.max_new_tokens * args.n
        rate_key, _ = RATE_METRICS[args.mode]
        timing_keys = TIMING_KEYS[args.mode]
        for index, (tokens, prompt_len) in enumerate(prompts):
            path, body = leg_request(args, tokens)
            url = f"http://127.0.0.1:{port}{path}"
            ttft_s = None
            itl_gaps_ms: list[float] = []
            if args.stream:
                # The SSE leg reads its own wall time and first-token time;
                # the terminal event carries the same `timings` the JSON
                # response does, so the cache and rate math below is shared.
                streamed = bench.instinct_stream(url, args.request_timeout_s,
                                                 body)
                elapsed = streamed.wall_s
                ttft_s = streamed.ttft_s
                payload = {"timings": streamed.timings}
                drafts = streamed.speculative_drafts
                accepted = streamed.speculative_accepted
                # A verified MTP pair is emitted back to back, so an arrival
                # gap measures emission cadence, not decode latency; the
                # server-side predicted_ms/decode_steps is the step figure.
                itl_gaps_ms = ([] if args.speculative else
                               bench.token_gaps_ms(streamed.token_times))
                # EOS is disabled, so a completed request spends the whole
                # budget; anything else would price a different workload.
                if (streamed.finish_reason != "max_tokens"
                        or len(streamed.tokens) != args.max_new_tokens):
                    bench.fail(f"request {index} streamed "
                               f"{len(streamed.tokens)} tokens "
                               f"({streamed.finish_reason!r}), expected "
                               f"{args.max_new_tokens} max_tokens",
                               bench.EXIT_PARTIAL)
            else:
                started = time.monotonic()
                status, response = bench.http_request(
                    url, args.request_timeout_s, body)
                elapsed = time.monotonic() - started
                if status != 200:
                    bench.fail(f"request {index} returned {status}: "
                               f"{response[:200]!r}", bench.EXIT_PARTIAL)
                payload = bench.parse_json_body(
                    response, f"request {index} response")
                drafts = payload.get("speculative_drafts")
                accepted = payload.get("speculative_accepted")
            if score:
                # The burst replays this leg, so a silently short scored row
                # must fail here before the burst quotes a different workload.
                scored = [len(result.get("logprobs") or [])
                          for result in bench.request_results(payload)]
                expected_scored = [args.continuation_tokens] * args.continuations
                if scored != expected_scored:
                    bench.fail(
                        f"request {index} scored {scored} logprobs per "
                        f"continuation, expected {expected_scored}",
                        bench.EXIT_PARTIAL)
            # A speculative request must report the driver's attempt counters,
            # and a plain one must not: a zero-attempt speculative run is a
            # plain generation the benchmark would misprice.
            if not bench.draft_counters_covered(drafts, accepted,
                                                args.speculative):
                bench.fail(f"request {index} draft counters drafts={drafts} "
                           f"accepted={accepted} do not match speculative="
                           f"{args.speculative}", bench.EXIT_PARTIAL)
            try:
                timings = payload["timings"]
                prompt_n = timings["prompt_n"]
                cache_n = timings["cache_n"]
                prompt_ms = timings["prompt_ms"]
                extra = {key: timings[key] for key in timing_keys}
            except (KeyError, TypeError) as error:
                bench.fail(f"request {index} response missing timings: {error}",
                           bench.EXIT_PARTIAL)
            # EOS is disabled for the generate legs, so every sample spends
            # the whole budget; a short response prices another workload.
            if not score and timings.get("predicted_n") != budget:
                bench.fail(
                    f"request {index} generated {timings.get('predicted_n')} "
                    f"tokens, expected {budget}", bench.EXIT_PARTIAL)
            # The response's own decode counter must agree with the draft
            # attempts it reported; the readout prices that counter.
            if args.speculative and not bench.steps_covered(
                    timings.get("decode_steps"), None, drafts,
                    speculative=True):
                bench.fail(
                    f"request {index} decode_steps "
                    f"{timings.get('decode_steps')} != drafts {drafts}",
                    bench.EXIT_PARTIAL)
            current = read_stats(port)
            hits = current["prefill_cache_hits"] - previous["prefill_cache_hits"]
            misses = (current["prefill_cache_misses"] -
                      previous["prefill_cache_misses"])
            prefixes = (current["prefill_cache_prefix_hits"] -
                        previous["prefill_cache_prefix_hits"])
            reused = (current["prefill_cache_reused_tokens"] -
                      previous["prefill_cache_reused_tokens"])
            if not cache_enabled:
                tag = "uncached"
            elif hits + misses == 1:
                tag = "prefix" if hits and prefixes else ("hit" if hits else "miss")
            elif prompt_len > capacity_tokens:
                tag = "ineligible"
            else:
                bench.fail(f"request {index} cache delta hits={hits} misses={misses}",
                           bench.EXIT_PARTIAL)
            # Same rule as the parity gate: the prompt is accounted once, and
            # the reused share is exactly what this request's lookup caused.
            # 0 + 0 is not a valid account.
            # No timeout_ms is ever sent, so a request that completes here
            # cannot be a legitimately cancelled 0 + 0.
            if not bench.reuse_covered(prompt_n, cache_n, prompt_len, reused):
                bench.fail(
                    f"request {index} prompt_n={prompt_n} cache_n={cache_n} "
                    f"does not account for prompt {prompt_len} (reused "
                    f"{reused})", bench.EXIT_PARTIAL)
            if args.pattern == "growth" and tag == "prefix":
                expected = prompts[index - 1][1]
                if cache_n != expected:
                    bench.fail(
                        f"growth request {index} reused {cache_n} tokens, expected {expected}",
                        bench.EXIT_PARTIAL)
            if args.pattern == "cycle" and tag == "prefix":
                bench.fail(f"cycle request {index} unexpectedly hit a prefix",
                           bench.EXIT_PARTIAL)
            if args.pattern == "cycle" and tag in ("hit", "miss"):
                effective = min(capacity_entries, capacity_tokens // prompt_len)
                expected_hit = (effective >= args.hot_prompts and
                                index >= args.hot_prompts)
                if expected_hit != (tag == "hit"):
                    bench.fail(
                        f"cycle request {index} tag={tag}, expected "
                        f"{'hit' if expected_hit else 'miss'} with "
                        f"{capacity_entries} entries / {capacity_tokens} tokens "
                        f"for {args.hot_prompts} hot prompts",
                        bench.EXIT_PARTIAL)
            itl_ms = None
            if itl_gaps_ms:
                itl_ms = bench.median_mad(itl_gaps_ms)["median"]
            samples.append({"time_s": elapsed, "ttft_s": ttft_s,
                            "itl_ms": itl_ms,
                            "speculative_drafts": drafts,
                            "speculative_accepted": accepted,
                            "cache": tag,
                            "prompt_n": prompt_n, "cache_n": cache_n,
                            "prompt_ms": prompt_ms, **extra})
            previous = current
        after = previous
        times_by_tag = {tag: [] for tag in CACHE_TAGS}
        prefill_rates = {tag: [] for tag in PREFILL_RATE_TAGS}
        rate_rates = {tag: [] for tag in CACHE_TAGS}
        ttfts_by_tag = {tag: [] for tag in CACHE_TAGS}
        drafts_total = 0
        accepted_total = 0
        for sample in samples:
            tag = sample["cache"]
            times_by_tag[tag].append(sample["time_s"])
            drafts_total += sample["speculative_drafts"] or 0
            accepted_total += sample["speculative_accepted"] or 0
            if sample["ttft_s"] is not None:
                ttfts_by_tag[tag].append(sample["ttft_s"] * 1000.0)
            # One observation per request, matching every other per-tag stat;
            # the request's own median is already in the sample.
            if sample["itl_ms"] is not None:
                itls_by_tag[tag].append(sample["itl_ms"])
            # Cache-skipped samples are pure prefill; a miss still includes
            # cache fill/clone/store, so its rate is a lower bound.
            if tag in PREFILL_RATE_TAGS and sample["prompt_ms"] > 0:
                prefill_rates[tag].append(
                    bench.tokens_per_s(sample["prompt_n"], sample["prompt_ms"]))
            if score:
                forward, forward_ms = sample["forwarded_n"], sample["scored_ms"]
            else:
                # Tokens over decode time, so the rate is comparable across
                # transports; the MTP attempt count is recorded separately.
                forward, forward_ms = sample["predicted_n"], sample["predicted_ms"]
            if forward > 0 and forward_ms > 0:
                rate_rates[tag].append(bench.tokens_per_s(forward, forward_ms))
        hits = after["prefill_cache_hits"] - initial["prefill_cache_hits"]
        misses = after["prefill_cache_misses"] - initial["prefill_cache_misses"]
        evictions = (after["prefill_cache_evictions"] -
                     initial["prefill_cache_evictions"])
        observed = after["requests"] - initial["requests"]
        if observed != args.requests:
            bench.fail(f"observed {observed} requests, expected {args.requests}",
                       bench.EXIT_PARTIAL)
        # Run after the sequential leg so the cache deltas above stay its own.
        # The burst's prompts are cold for every variant, so it is cache
        # independent and runs on the first variant only.
        burst_result = None
        if burst:
            requests = [leg_request(args, tokens)
                        for tokens, _ in burst_prompts]
            path = requests[0][0]
            if score:
                client = functools.partial(bench.burst_json_sample,
                                           field="logprobs")
                expected_length = args.continuation_tokens
                per_request = args.continuations
            else:
                client = (bench.burst_stream_sample if args.stream
                          else bench.burst_json_sample)
                expected_length = args.max_new_tokens
                per_request = args.n
            bodies = [body for _, body in requests]
            if score:
                # The preflight checks the longest-token prompt; burst ids are
                # wider, so check the bodies actually about to be sent.
                max_body = bench.positive_cap(model, "max_body_bytes")
                oversized = max(len(body) for body in bodies)
                if oversized > max_body:
                    bench.fail(f"score burst body {oversized} bytes exceeds "
                               f"max_body_bytes {max_body}", bench.EXIT_USAGE)
            result = bench.run_burst(port, bodies, args.request_timeout_s,
                                     path, client=client)
            burst_result = {
                **summarize_burst(result, expected_length, per_request),
                "samples": [{"wall_s": sample["wall_s"],
                             "ttft_s": sample.get("ttft_s"),
                             "itl_ms": sample.get("itl_ms"),
                             "queue_ms": sample["queue_ms"]}
                            for sample in result.samples]}
            if score:
                # A score result is one continuation. This is a continuation
                # rate, not the sequential leg's forward-row rate (that one
                # divides model time, this one includes the queue).
                burst_result["continuations"] = (burst_result["requests"]
                                                 * per_request)
                burst_result["continuations_per_s"] = (
                    burst_result["requests_per_s"] * per_request)
            total = read_stats(port)["requests"] - initial["requests"]
            expected = args.requests + len(bodies)
            if total != expected:
                bench.fail(f"observed {total} requests through the burst, "
                           f"expected {expected}", bench.EXIT_PARTIAL)
        rate_stats = {f"{tag}_{rate_key}": bench.median_mad(rates)
                      for tag, rates in rate_rates.items()}
        variant = {
            "cache_tokens": cache_tokens,
            "cache_capacity_tokens": capacity_tokens,
            "cache_entries": cache_entries,
            "cache_capacity_entries": capacity_entries,
            "cache_enabled": cache_enabled,
            "samples": samples,
            **{f"{tag}_wall_s": bench.median_mad(times)
               for tag, times in times_by_tag.items()},
            **{f"{tag}_ttft_ms": bench.median_mad(values)
               for tag, values in ttfts_by_tag.items()},
            # JSON legs never fill it, and median_mad reports n=0, matching the
            # TTFT keys instead of making the key set depend on --stream.
            **{f"{tag}_itl_ms": bench.median_mad(values)
               for tag, values in itls_by_tag.items()},
            **{f"{tag}_prefill_tokens_per_s": bench.median_mad(rates)
               for tag, rates in prefill_rates.items()},
            **rate_stats,
            "prefill_cache_hits": hits,
            "prefill_cache_misses": misses,
            "prefill_cache_evictions": evictions,
            "hit_rate": (hits / (hits + misses)) if (hits + misses) else None,
            "requests_observed": observed,
            "speculative_drafts": drafts_total if args.speculative else None,
            "speculative_accepted": (accepted_total if args.speculative
                                     else None),
            "speculative_accept_rate": (
                accepted_total / drafts_total if args.speculative else None),
            "burst": burst_result,
            "log": log_path,
        }
        # The model file's hash says what was loaded; the server's own answer
        # says what it advertised (context, caps, mtp) while being measured.
        return variant, model
    finally:
        bench.stop_server(process)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", default="cuda", choices=("cuda",))
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=None,
                        help="generate mode: tokens per request (default 1)")
    parser.add_argument("--n", type=int, default=None,
                        help="generate mode: samples per request (default 1)")
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=0,
                        help="after the sequential leg, drive this many "
                             f"requests at once (max {bench.CONCURRENCY_MAX}, "
                             "0 disables); generate follows --stream, score "
                             "stays on JSON")
    parser.add_argument("--mode", choices=("generate", "score"),
                        default="generate", help="request endpoint to drive")
    parser.add_argument("--stream", action="store_true",
                        help="generate mode: drive the sequential and "
                             "concurrent legs over SSE and record "
                             "time-to-first-token (n=1 only)")
    parser.add_argument("--speculative", action="store_true",
                        help="generate mode: drive MTP drafting (greedy n=1 "
                             "only; requires a model whose /model reports mtp)")
    parser.add_argument("--continuations", type=int, default=None,
                        help="score mode: continuation count (default 2, "
                             "bounded by the server's advertised "
                             "max_score_continuations)")
    parser.add_argument("--continuation-tokens", type=int, default=None,
                        help="score mode: tokens per continuation (default 16)")
    parser.add_argument("--pattern",
                        choices=("repeat", "alternate", "growth", "cycle"),
                        default="alternate")
    parser.add_argument("--hot-prompts", type=int, default=DEFAULT_HOT_PROMPTS,
                        help="distinct prompts in the cycle pattern")
    parser.add_argument("--suffix-tokens", type=int,
                        help="growth step in tokens (default prompt-tokens)")
    parser.add_argument("--cache-tokens", type=parse_cache_budget, default=None,
                        help="single cache budget (default 32768); "
                             "conflicts with --cache-budgets")
    parser.add_argument("--compare-cache", action="store_true",
                        help="add a cache-disabled (0) variant")
    parser.add_argument("--cache-budgets", type=parse_cache_budgets,
                        help="comma-separated cache budgets to sweep, e.g. "
                             "0,4096,32768 (0 disables); combines with "
                             "--cache-entries as a matrix; conflicts with "
                             "--cache-tokens")
    parser.add_argument("--cache-entries", type=parse_cache_entry_list,
                        help="comma-separated entry limits to sweep, e.g. "
                             "1,2,4,8 (0 disables); combines with "
                             "--cache-budgets as a matrix")
    parser.add_argument("--max-concurrency", type=int, default=None,
                        help="server --max-concurrency (default: the server's "
                             "own, 1); the sequential leg still sends one "
                             "request at a time either way")
    parser.add_argument("--max-queued", type=max_queued_value, default=None,
                        help="server --max-queued (default: the server's own, "
                             "16); --concurrency must fit inside it")
    parser.add_argument("--port", type=int, default=18180)
    parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--provenance", type=Path,
                        help="reuse a set-level code/hardware/build snapshot "
                             "instead of probing them again")
    parser.add_argument("--spec-digest",
                        help="canonical digest of the resolved recipe to "
                             "attest in the artifact")
    args = parser.parse_args(argv)
    # Resolve mode defaults, then let the shared request contract decide the
    # cross-field rules; the catalog loader calls the same function.
    if args.mode == "generate":
        if args.continuations is not None or args.continuation_tokens is not None:
            parser.error("--continuations/--continuation-tokens are score-only")
        args.max_new_tokens = (1 if args.max_new_tokens is None
                               else args.max_new_tokens)
        args.n = 1 if args.n is None else args.n
        if args.max_new_tokens <= 0 or args.n <= 0:
            parser.error("max-new-tokens and n must be positive")
    else:
        if args.max_new_tokens is not None or args.n is not None:
            parser.error("--max-new-tokens/--n are generate-only")
        args.continuations = (2 if args.continuations is None
                              else args.continuations)
        args.continuation_tokens = (16 if args.continuation_tokens is None
                                    else args.continuation_tokens)
        if args.continuations <= 0:
            parser.error("continuations must be positive")
        if args.continuation_tokens <= 0:
            parser.error("continuation-tokens must be positive")
    shape_errors = server_suite.request_shape_errors(
        mode=args.mode, stream=args.stream,
        n=args.n if args.n is not None else 1,
        speculative=args.speculative, continuations=args.continuations,
        continuation_tokens=args.continuation_tokens,
        max_new_tokens=args.max_new_tokens,
        burst_concurrency=args.concurrency)
    if shape_errors:
        parser.error(shape_errors[0])
    if (args.requests <= 0 or args.prompt_tokens <= 0 or
            args.prefill_chunk <= 0):
        parser.error("requests, prompt-tokens, and prefill-chunk must be positive")
    if not 0 <= args.concurrency <= bench.CONCURRENCY_MAX:
        parser.error(f"concurrency must be in [0, {bench.CONCURRENCY_MAX}]")
    # The burst must fit the queue, otherwise the extra requests are refused
    # and the burst measures shedding instead of queueing.
    queue = (bench.CONCURRENCY_MAX if args.max_queued is None
             else args.max_queued)
    if args.concurrency > queue:
        parser.error(f"concurrency {args.concurrency} exceeds the server's "
                     f"queue depth {queue}")
    if args.suffix_tokens is not None and args.suffix_tokens <= 0:
        parser.error("suffix-tokens must be positive")
    if args.hot_prompts <= 0:
        parser.error("hot-prompts must be positive")
    if args.max_concurrency is not None and args.max_concurrency <= 0:
        parser.error("max-concurrency must be positive")
    if args.pattern != "cycle" and args.hot_prompts != DEFAULT_HOT_PROMPTS:
        parser.error("--hot-prompts requires --pattern cycle")
    if args.cache_budgets is not None and args.cache_tokens is not None:
        parser.error("--cache-tokens and --cache-budgets are mutually exclusive")
    specs = plan_variants(args.cache_tokens, args.cache_budgets,
                          args.cache_entries, args.compare_cache)
    if not args.server.is_file():
        parser.error(f"server not found: {args.server}")
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")

    try:
        if args.provenance is not None:
            provenance = bench.read_json(args.provenance)
            missing = {"code", "hardware", "build"} - set(provenance)
            if missing:
                parser.error(f"--provenance is missing {sorted(missing)}")
            code = provenance["code"]
            hardware = provenance["hardware"]
            build = provenance["build"]
        else:
            hardware = bench.hardware_info()
            code = bench.git_info()
            build = bench.build_info(args.server, None)
        model_sha = bench.model_sha256(args.model)

        base = args.prompt_tokens
        step = args.suffix_tokens or base
        if args.pattern == "growth":
            prompts = [make_prompt(1, base + index * step)
                       for index in range(args.requests)]
        elif args.pattern == "alternate":
            prompt_a, prompt_b = make_prompt(1, base), make_prompt(2, base)
            prompts = [prompt_a if index % 2 == 0 else prompt_b
                       for index in range(args.requests)]
        elif args.pattern == "cycle":
            hot = [make_prompt(1 + index * (base + 1), base)
                   for index in range(args.hot_prompts)]
            prompts = [hot[index % args.hot_prompts]
                       for index in range(args.requests)]
        else:
            prompts = [make_prompt(1, base)] * args.requests
        runs = [
            run_variant(args, budget, entries, prompts, args.port + offset,
                        hardware, burst=offset == 0 and args.concurrency > 0)
            for offset, (budget, entries) in enumerate(specs)
        ]
        variants = [variant for variant, _ in runs]
        server_model = consistent_model(runs)
        errors = echo_errors(server_model, launched_shape(args))
        if errors:
            bench.fail("/model does not echo the launched shape: " +
                       "; ".join(errors), bench.EXIT_REGRESSION)
        if args.mode == "generate":
            request_params = {
                "max_new_tokens": args.max_new_tokens,
                "n": args.n,
                "temperature": 1 if args.n > 1 else 0,
                "seed": 0,
                "speculative": args.speculative,
            }
        else:
            request_params = {
                "continuations": args.continuations,
                "continuation_tokens": args.continuation_tokens,
            }
        result = {
            "schema": READOUT_SCHEMA,
            "created_at": bench.utc_now(),
            "code": code,
            "model": {"path": str(args.model), "sha256": model_sha},
            "server_model": server_model,
            "backend": args.backend,
            "build": build,
            "hardware": hardware,
            "prompt_tokens": args.prompt_tokens,
            "mode": args.mode,
            **request_params,
            "prefill_chunk": args.prefill_chunk,
            "stream": args.stream,
            "pattern": args.pattern,
            "suffix_tokens": step if args.pattern == "growth" else None,
            "hot_prompts": args.hot_prompts if args.pattern == "cycle" else None,
            "requests": args.requests,
            "concurrency": args.concurrency or None,
            "server_max_concurrency": args.max_concurrency,
            "server_max_queued": args.max_queued,
            "variants": variants,
        }
        if args.spec_digest is not None:
            # The resolved recipe this artifact executed; the matrix manifest
            # records the same digest for the scenario, so a mismatch between
            # what was planned and what ran is visible after the fact.
            result["spec_digest"] = args.spec_digest
        out = args.out or (bench.DEFAULT_RESULTS /
                           f"server-{bench.utc_stamp()}.json")
        bench.write_json(out, result)
        print(f"readout: {out}")

        def fmt(stats, spec=".3f", suffix="s"):
            return ("n/a" if stats["median"] is None
                    else f"{stats['median']:{spec}}{suffix}")

        def tag_line(variant, label, key):
            values = [f"{tag}={fmt(variant[f'{tag}_{key}'], '.1f', 'ms')}"
                      for tag in CACHE_TAGS
                      if variant[f"{tag}_{key}"]["median"] is not None]
            if values:
                print(f"    {label} {' '.join(values)}")

        rate_key, rate_label = RATE_METRICS[args.mode]
        rate_header = "rows/s" if args.mode == "score" else "t/s"
        for variant in variants:
            parts = [f"{tag}={fmt(variant[f'{tag}_wall_s'])}"
                     for tag in CACHE_TAGS]
            print(f"  cache={variant['cache_tokens']:>5} "
                  f"entries={variant['cache_capacity_entries']:>4} "
                  f"{' '.join(parts)} hit_rate={variant['hit_rate']} "
                  f"evictions={variant['prefill_cache_evictions']}")
            rates = []
            for tag in CACHE_TAGS:
                rate = variant[f"{tag}_{rate_key}"]
                if tag in PREFILL_RATE_TAGS:
                    prefill = variant[f"{tag}_prefill_tokens_per_s"]
                    if prefill["median"] is None and rate["median"] is None:
                        continue
                    text = f"{tag}:prefill={fmt(prefill, '.1f', '')}"
                    if rate["median"] is not None:
                        text += f" {rate_label}={fmt(rate, '.1f', '')}"
                    rates.append(text)
                elif rate["median"] is not None:
                    rates.append(f"{tag}:{rate_label}={fmt(rate, '.1f', '')}")
            if rates:
                print(f"    {rate_header} {' '.join(rates)}")
            if args.stream:
                tag_line(variant, "ttft", "ttft_ms")
                # Speculative runs record no arrival-gap ITL, so the line
                # simply disappears for them.
                tag_line(variant, "itl", "itl_ms")
            if args.speculative:
                accept = variant["speculative_accept_rate"]
                print(f"    speculative: drafts={variant['speculative_drafts']}"
                      f" accepted={variant['speculative_accepted']}"
                      f" accept={accept:.2f}")
            if variant["burst"]:
                burst = variant["burst"]
                rate = ("n/a" if burst["requests_per_s"] is None
                        else f"{burst['requests_per_s']:.2f} req/s")
                continuations = ""
                if "continuations_per_s" in burst:
                    continuations = (
                        f", {burst['continuations']} continuations "
                        f"({burst['continuations_per_s']:.1f} cont/s)")
                ttft = ""
                if burst["ttft_s"]["median"] is not None:
                    ttft = (f" ttft median="
                            f"{fmt(burst['ttft_s'], '.1f', 's')}")
                itl = ""
                if burst["itl_ms"]["median"] is not None:
                    itl = (f" itl median="
                           f"{fmt(burst['itl_ms'], '.1f', 'ms')}")
                print(f"    concurrent: {burst['requests']} at once, "
                      f"wall median={fmt(burst['wall_s'], '.2f')} "
                      f"burst wall={burst['burst_wall_s']:.2f}s ({rate})"
                      f"{continuations}, "
                      f"queue median={fmt(burst['queue_ms'], '.1f', 'ms')} "
                      f"max={burst['max_queue_ms']:.1f}ms"
                      f"{ttft}{itl} (peak depth {burst['peak_queue_depth']}, "
                      f"peak active {burst['peak_active']}, active>1 in "
                      f"{burst['overlap_samples']}/{burst['stats_samples']} "
                      f"at {burst['sample_interval_s'] * 1000:.0f} ms)")
        return bench.EXIT_OK
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code


if __name__ == "__main__":
    sys.exit(main())
