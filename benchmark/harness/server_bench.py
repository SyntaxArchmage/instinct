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
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DEFAULT_SERVER = bench.DEFAULT_SERVER
DEFAULT_CACHE_TOKENS = 32768
MAX_CACHE_TOKENS = 1 << 20  # mirrors --prefill-cache-tokens in the server
DEFAULT_CACHE_ENTRIES = 8
MAX_CACHE_ENTRIES = 1024  # mirrors --prefill-cache-entries in the server
DEFAULT_HOT_PROMPTS = 4
# The burst uses its own token range so no burst prompt can hit the sequential
# leg's prefix cache and turn a cold prefill into a partial one.
BURST_PROMPT_START = 200000
# Mirrors kMaxQueuedGenerations: the server answers 503 past a 16-entry queue,
# so a wider burst would mix rejections into the readout.
BURST_MAX_CONCURRENCY = 16
# The burst reads /stats from one reused connection at this pace; the quantity
# is a plateau lasting seconds, so this only has to sample it, not trace it.
BURST_SAMPLE_INTERVAL_S = 0.05
MAX_SCORE_CONTINUATIONS = bench.MAX_SCORE_CONTINUATIONS
CACHE_TAGS = ("hit", "prefix", "miss", "uncached", "ineligible")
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


CONTINUATION_START = 100000


def make_continuation(index: int, count: int) -> str:
    return make_prompt(CONTINUATION_START + index * (count + 1), count)[0]


def score_body(tokens: str, continuations: int, continuation_tokens: int) -> str:
    return bench.score_body(tokens, [
        make_continuation(index, continuation_tokens)
        for index in range(continuations)
    ])


def generate_request(args, tokens: str) -> bytes:
    """The /generate body both legs send; a divergence would invalidate the
    comparison between them."""
    return bench.generate_body(
        tokens, args.max_new_tokens, args.n,
        temperature=1.0 if args.n > 1 else 0.0).encode()


def read_stats(port: int) -> dict:
    return bench.http_json(f"http://127.0.0.1:{port}/stats", 5.0)[1]


def burst_tokens(base: int, count: int) -> list[str]:
    """Prompt token lists for the concurrent leg, disjoint from the others."""
    return [make_prompt(BURST_PROMPT_START + index * (base + 1), base)[0]
            for index in range(count)]


def summarize_burst(samples: list[dict], peaks: dict,
                    burst_wall_s: float) -> dict:
    """What the burst measured: latency per request, aggregate throughput, and
    the queueing that a batched executor would flatten."""
    queue_ms = [sample["queue_ms"] for sample in samples]
    wall_s = [sample["wall_s"] for sample in samples]
    return {
        "queue_ms": bench.median_mad(queue_ms),
        "max_queue_ms": max(queue_ms),
        "queued": sum(1 for value in queue_ms if value > 0),
        "wall_s": bench.median_mad(wall_s),
        "burst_wall_s": burst_wall_s,
        "requests_per_s": len(samples) / burst_wall_s if burst_wall_s else None,
        "peak_queue_depth": peaks["max_depth"],
        "peak_active": peaks["max_active"],
        "overlap_samples": peaks["overlap"],
        "stats_samples": peaks["samples"],
        "sample_interval_s": BURST_SAMPLE_INTERVAL_S,
    }


def run_burst(port: int, args, tokens_list: list[str]) -> dict:
    """Drive `--concurrency` requests at once and watch the queue behind them.

    The executor is a single FIFO, so the interesting readout is not just
    throughput but the queueing the client sees: one request starts at once,
    the rest report `queue_ms` growing by roughly one generation each, and
    /stats sampled during the burst shows queue depth while active stays at 1.
    `queue_ms` is a decomposition, not a verdict -- batching can cut it while
    per-request wall and aggregate throughput move independently, and all three
    are recorded so they can be compared later.
    """
    start = threading.Barrier(len(tokens_list))
    stop = threading.Event()
    samples: list[dict] = []
    peaks = {"max_depth": 0, "max_active": 0, "overlap": 0, "samples": 0}
    errors: list[str] = []

    def sample(sock: socket.socket) -> None:
        while not stop.is_set():
            try:
                stats = bench.json_get_reused(sock, "/stats")
            except (OSError, bench.BenchError):
                return  # the server closed the connection out from under us
            peaks["max_depth"] = max(peaks["max_depth"], stats["queue_depth"])
            peaks["max_active"] = max(peaks["max_active"], stats["active"])
            peaks["overlap"] += stats["active"] > 1
            peaks["samples"] += 1
            time.sleep(BURST_SAMPLE_INTERVAL_S)

    def drive(tokens: str) -> None:
        start.wait()  # every request is in flight at once, not staggered
        started = time.monotonic()
        try:
            wall_s, payload = bench.http_json(
                f"http://127.0.0.1:{port}/generate", args.request_timeout_s,
                generate_request(args, tokens))
        except (OSError, bench.BenchError) as error:
            # A worker thread cannot fail the run; collect and report once.
            errors.append(f"burst request: {error}")
            return
        timings = payload.get("timings") or {}
        samples.append({"wall_s": wall_s,
                        "queue_ms": timings.get("queue_ms") or 0.0})
        spans.append((started, time.monotonic()))

    spans: list[tuple[float, float]] = []
    stats_sock = socket.create_connection(("127.0.0.1", port),
                                          timeout=args.request_timeout_s)
    watcher = threading.Thread(target=sample, name="burst-stats",
                               args=(stats_sock,), daemon=True)
    watcher.start()
    threads = [threading.Thread(target=drive, name=f"burst-{index}",
                                args=(tokens,), daemon=True)
               for index, tokens in enumerate(tokens_list)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    stop.set()
    watcher.join()
    stats_sock.close()
    if errors:
        bench.fail(errors[0], bench.EXIT_PARTIAL)
    if len(samples) != len(tokens_list):
        bench.fail(f"burst completed {len(samples)}/{len(tokens_list)} "
                   "requests", bench.EXIT_PARTIAL)
    # Barrier release to last completion: the aggregate the burst achieved.
    burst_wall_s = max(end for _, end in spans) - min(begin for begin, _ in spans)
    return {"requests": len(tokens_list),
            "samples": samples, **summarize_burst(samples, peaks, burst_wall_s)}


def run_variant(args, cache_tokens: int, cache_entries: int | None,
                prompts: list[tuple[str, int]], port: int, hardware: dict,
                burst: bool = False) -> dict:
    bench.check_gpu_idle(hardware)
    command = [
        str(args.server), "--model", str(args.model), "--backend", args.backend,
        "--port", str(port), "--prefill-cache-tokens", str(cache_tokens),
        "--prefill-chunk", str(args.prefill_chunk),
    ]
    if cache_entries is not None:
        command += ["--prefill-cache-entries", str(cache_entries)]
    process, log_path = bench.start_server(command, port, args.startup_timeout_s,
                                     "instinct-server-")
    try:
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
        score = args.mode == "score"
        rate_key, _ = RATE_METRICS[args.mode]
        timing_keys = TIMING_KEYS[args.mode]
        for index, (tokens, prompt_len) in enumerate(prompts):
            if score:
                path = "/score"
                body = score_body(tokens, args.continuations,
                                  args.continuation_tokens).encode()
            else:
                path = "/generate"
                body = generate_request(args, tokens)
            started = time.monotonic()
            status, response = bench.http_request(
                f"http://127.0.0.1:{port}{path}", args.request_timeout_s, body)
            elapsed = time.monotonic() - started
            if status != 200:
                bench.fail(f"request {index} returned {status}: {response[:200]!r}",
                           bench.EXIT_PARTIAL)
            payload = bench.parse_json_body(response, f"request {index} response")
            try:
                timings = payload["timings"]
                prompt_n = timings["prompt_n"]
                cache_n = timings["cache_n"]
                prompt_ms = timings["prompt_ms"]
                extra = {key: timings[key] for key in timing_keys}
            except (KeyError, TypeError) as error:
                bench.fail(f"request {index} response missing timings: {error}",
                           bench.EXIT_PARTIAL)
            if prompt_n + cache_n not in (0, prompt_len):
                bench.fail(
                    f"request {index} prompt_n={prompt_n} + cache_n={cache_n} "
                    f"does not cover prompt {prompt_len}", bench.EXIT_PARTIAL)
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
            if prompt_n + cache_n > 0 and cache_n != reused:
                bench.fail(
                    f"request {index} cache_n={cache_n} but /stats reused={reused}",
                    bench.EXIT_PARTIAL)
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
            samples.append({"time_s": elapsed, "cache": tag,
                            "prompt_n": prompt_n, "cache_n": cache_n,
                            "prompt_ms": prompt_ms, **extra})
            previous = current
        after = previous
        times_by_tag = {tag: [] for tag in CACHE_TAGS}
        prefill_rates = {tag: [] for tag in PREFILL_RATE_TAGS}
        rate_rates = {tag: [] for tag in CACHE_TAGS}
        for sample in samples:
            tag = sample["cache"]
            times_by_tag[tag].append(sample["time_s"])
            # Cache-skipped samples are pure prefill; a miss still includes
            # cache fill/clone/store, so its rate is a lower bound.
            if tag in PREFILL_RATE_TAGS and sample["prompt_ms"] > 0:
                prefill_rates[tag].append(
                    bench.tokens_per_s(sample["prompt_n"], sample["prompt_ms"]))
            if score:
                forward, forward_ms = sample["forwarded_n"], sample["scored_ms"]
            else:
                forward, forward_ms = sample["decode_steps"], sample["predicted_ms"]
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
            burst_result = run_burst(
                port, args, burst_tokens(args.prompt_tokens, args.concurrency))
            total = read_stats(port)["requests"] - initial["requests"]
            expected = args.requests + burst_result["requests"]
            if total != expected:
                bench.fail(f"observed {total} requests through the burst, "
                           f"expected {expected}", bench.EXIT_PARTIAL)
        rate_stats = {f"{tag}_{rate_key}": bench.median_mad(rates)
                      for tag, rates in rate_rates.items()}
        return {
            "cache_tokens": cache_tokens,
            "cache_capacity_tokens": capacity_tokens,
            "cache_entries": cache_entries,
            "cache_capacity_entries": capacity_entries,
            "cache_enabled": cache_enabled,
            "samples": samples,
            **{f"{tag}_wall_s": bench.median_mad(times)
               for tag, times in times_by_tag.items()},
            **{f"{tag}_prefill_tokens_per_s": bench.median_mad(rates)
               for tag, rates in prefill_rates.items()},
            **rate_stats,
            "prefill_cache_hits": hits,
            "prefill_cache_misses": misses,
            "prefill_cache_evictions": evictions,
            "hit_rate": (hits / (hits + misses)) if (hits + misses) else None,
            "requests_observed": observed,
            "burst": burst_result,
            "log": log_path,
        }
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
                        help="generate mode: after the sequential leg, drive "
                             f"this many requests at once (max "
                             f"{BURST_MAX_CONCURRENCY}, 0 disables)")
    parser.add_argument("--mode", choices=("generate", "score"),
                        default="generate", help="request endpoint to drive")
    parser.add_argument("--continuations", type=int, default=None,
                        help="score mode: continuation count "
                             f"(default 2, max {MAX_SCORE_CONTINUATIONS})")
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
    parser.add_argument("--port", type=int, default=18180)
    parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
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
        if not 1 <= args.continuations <= MAX_SCORE_CONTINUATIONS:
            parser.error(
                f"continuations must be in [1, {MAX_SCORE_CONTINUATIONS}]")
        if args.continuation_tokens <= 0:
            parser.error("continuation-tokens must be positive")
    if (args.requests <= 0 or args.prompt_tokens <= 0 or
            args.prefill_chunk <= 0):
        parser.error("requests, prompt-tokens, and prefill-chunk must be positive")
    if args.mode == "score" and args.concurrency:
        parser.error("--concurrency is generate-only")
    if not 0 <= args.concurrency <= BURST_MAX_CONCURRENCY:
        parser.error(f"concurrency must be in [0, {BURST_MAX_CONCURRENCY}]")
    if args.suffix_tokens is not None and args.suffix_tokens <= 0:
        parser.error("suffix-tokens must be positive")
    if args.hot_prompts <= 0:
        parser.error("hot-prompts must be positive")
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
        hardware = bench.hardware_info()
        code = bench.git_info()
        model_sha = bench.model_sha256(args.model)
        build = bench.build_info(args.server, None)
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
        variants = [
            run_variant(args, budget, entries, prompts, args.port + offset,
                        hardware, burst=offset == 0 and args.concurrency > 0)
            for offset, (budget, entries) in enumerate(specs)
        ]
        if args.mode == "generate":
            request_params = {
                "max_new_tokens": args.max_new_tokens,
                "n": args.n,
                "temperature": 1 if args.n > 1 else 0,
                "seed": 0,
            }
        else:
            request_params = {
                "continuations": args.continuations,
                "continuation_tokens": args.continuation_tokens,
            }
        result = {
            "schema": "instinct-server-readout.v3",
            "created_at": bench.utc_now(),
            "code": code,
            "model": {"path": str(args.model), "sha256": model_sha},
            "backend": args.backend,
            "build": build,
            "hardware": hardware,
            "prompt_tokens": args.prompt_tokens,
            "mode": args.mode,
            **request_params,
            "prefill_chunk": args.prefill_chunk,
            "stream": False,
            "pattern": args.pattern,
            "suffix_tokens": step if args.pattern == "growth" else None,
            "hot_prompts": args.hot_prompts if args.pattern == "cycle" else None,
            "requests": args.requests,
            "concurrency": args.concurrency or None,
            "variants": variants,
        }
        out = args.out or (bench.DEFAULT_RESULTS /
                           f"server-{bench.utc_stamp()}.json")
        bench.write_json(out, result)
        print(f"readout: {out}")

        def fmt(stats, spec=".3f", suffix="s"):
            return ("n/a" if stats["median"] is None
                    else f"{stats['median']:{spec}}{suffix}")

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
            if variant["burst"]:
                burst = variant["burst"]
                rate = ("n/a" if burst["requests_per_s"] is None
                        else f"{burst['requests_per_s']:.2f} req/s")
                print(f"    concurrent: {burst['requests']} at once, "
                      f"wall median={fmt(burst['wall_s'], '.2f')} "
                      f"burst wall={burst['burst_wall_s']:.2f}s ({rate}), "
                      f"queue median={fmt(burst['queue_ms'], '.1f', 'ms')} "
                      f"max={burst['max_queue_ms']:.1f}ms"
                      f" (peak depth {burst['peak_queue_depth']}, peak active "
                      f"{burst['peak_active']}, active>1 in "
                      f"{burst['overlap_samples']}/{burst['stats_samples']} "
                      f"at {burst['sample_interval_s'] * 1000:.0f} ms)")
        return bench.EXIT_OK
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code


if __name__ == "__main__":
    sys.exit(main())
