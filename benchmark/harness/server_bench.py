#!/usr/bin/env python3
"""Exploratory HTTP readout for the token-ID server and its prompt cache.

Starts `instinct-server`, drives a repeat/alternate/cycle/growth prompt workload
over HTTP (`/generate` or `/score`), and records wall time plus the cache
counters and request timings from the server. This is not a gate; see
docs/design/19-perf-readout.md for the readout policy.

A catalog run names a scenario instead of restating its knobs:

  python3 benchmark/harness/server_bench.py --model <gguf> \\
      --suite benchmark/suite/server-suite.v1.json --tier smoke \\
      --scenario mixed-burst

An ad-hoc run drives the flags directly:

  python3 benchmark/harness/server_bench.py --model <gguf> \\
      --prompt-tokens 1024 --requests 6 --pattern alternate --compare-cache
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import sys
import time
from collections import Counter
from collections.abc import Callable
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
DEFAULT_MAX_NEW_TOKENS = 1
DEFAULT_CONTINUATIONS = 2
DEFAULT_CONTINUATION_TOKENS = 16
# The burst uses its own token range so no burst prompt can hit the sequential
# leg's prefix cache and turn a cold prefill into a partial one.
BURST_PROMPT_START = 200000
CACHE_TAGS = ("hit", "prefix", "miss", "uncached", "ineligible")
# The exploratory readout's schema id; the matrix report reads the same id.
READOUT_SCHEMA = "instinct-server-readout.v3"
# Cache-skipped samples are pure prompt prefill; a miss is dominated by the
# fill but still includes clone/store, so its rate is a lower bound.
PREFILL_RATE_TAGS = ("miss", "uncached", "ineligible")


@dataclasses.dataclass(frozen=True)
class ModeSpec:
    """One request mode's counters and the rate they price.

    The sequential legs, the mixed-class summary and the matrix report all read
    this table instead of restating which numerator belongs to which endpoint.
    `unit` names the rate for humans; the key stays `rate_key` so a reader never
    has to guess whether rows/s and tokens/s were mixed.
    """
    rate_key: str
    rate_label: str
    unit: str
    numerator: str
    denominator: str
    timing_keys: tuple[str, ...]
    counters: tuple[str, ...]


MODE_SPECS = {
    "generate": ModeSpec(
        rate_key="decode_tokens_per_s", rate_label="decode", unit="t/s",
        numerator="predicted_n", denominator="predicted_ms",
        timing_keys=("predicted_n", "predicted_ms", "decode_steps"),
        counters=("predicted_n",)),
    "score": ModeSpec(
        rate_key="scored_forward_tokens_per_s", rate_label="scored-fwd",
        unit="rows/s",
        numerator="forwarded_n", denominator="scored_ms",
        timing_keys=("scored_n", "forwarded_n", "scored_ms"),
        counters=("scored_n", "forwarded_n")),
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


@dataclasses.dataclass(frozen=True)
class PlannedRequest:
    """One request the preflight and the wire both see.

    `output_tokens` is what the request consumes past its prompt (a generate
    budget, or the scored continuation minus the token never consumed);
    `samples` is how many results the reply must carry. `prompt_start` is set
    only when the request draws from a high token range (the burst legs), where
    the vocabulary bound can actually be crossed.
    """
    path: str
    body: bytes
    prompt_len: int
    output_tokens: int
    samples: int
    mode: str
    label: str = ""
    prompt_start: int | None = None
    # Burst requests also carry their result reader and reply contract, so the
    # sender does not re-derive them from the run's mode.
    expected_length: int | None = None
    client: Callable = bench.burst_json_sample


def preflight(model: dict, requests: list[PlannedRequest]) -> None:
    """Refuse a workload the server's advertised request bounds cannot accept.

    The server rejects these at parse time (400 for a request field, 413 for
    the body); without the preflight the readout would fail request by request
    after the model load. The checks mirror the server's contract: prompt plus
    output fits the context, n fits max_samples, the body fits max_body_bytes,
    and a high-range prompt stays inside vocab_size. Every request in the plan
    is checked; a longest-prompt shortcut would let a shorter-but-wider body or
    a different class slip through.
    """
    if not requests:
        return

    def advertised(key: str) -> int:
        value = bench.positive_cap(model, key)
        if value is None:
            bench.fail(f"/model does not advertise {key}",
                       bench.EXIT_REGRESSION)
        return value

    context = advertised("context_length")
    max_body = advertised("max_body_bytes")
    max_samples = (advertised("max_samples")
                   if any(request.mode == "generate" for request in requests)
                   else None)
    vocab = (advertised("vocab_size")
             if any(request.prompt_start is not None for request in requests)
             else None)
    for request in requests:
        where = f"{request.mode} request" + (
            f" {request.label}" if request.label else "")
        needed = request.prompt_len + request.output_tokens
        if needed > context:
            bench.fail(f"{where}: prompt {request.prompt_len} + output "
                       f"{request.output_tokens} = {needed} exceeds "
                       f"context_length {context}", bench.EXIT_USAGE)
        if len(request.body) > max_body:
            bench.fail(f"{where}: body {len(request.body)} bytes exceeds "
                       f"max_body_bytes {max_body}", bench.EXIT_USAGE)
        if request.mode == "generate" and request.samples > max_samples:
            bench.fail(f"{where}: n {request.samples} exceeds the server's "
                       f"max_samples {max_samples}", bench.EXIT_USAGE)
        if (request.prompt_start is not None
                and request.prompt_start + request.prompt_len > vocab):
            bench.fail(f"{where}: prompt range ends at token "
                       f"{request.prompt_start + request.prompt_len - 1}, "
                       f"beyond vocab_size {vocab}", bench.EXIT_USAGE)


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


def burst_tokens(base: int, count: int,
                 start: int = BURST_PROMPT_START) -> list[tuple[str, int, int]]:
    """Prompt tokens and their start IDs for the concurrent leg."""
    return [(make_prompt(offset, base)[0], base, offset)
            for offset in (start + index * (base + 1)
                           for index in range(count))]


def leg_request(args, tokens: str, *, mode: str | None = None,
                stream: bool | None = None,
                continuations: int | None = None,
                continuation_tokens: int | None = None) -> tuple[str, bytes]:
    """The request one leg sends for a prompt, keyed by mode.

    One builder so a per-mode knob cannot change the burst's workload without
    the sequential leg's (and vice versa); the mixed classes pass their own
    shapes through the same function. `generate_request` already carries the
    same guarantee inside /generate.
    """
    mode = args.mode if mode is None else mode
    if mode == "score":
        continuations = (args.continuations if continuations is None
                         else continuations)
        continuation_tokens = (args.continuation_tokens
                               if continuation_tokens is None
                               else continuation_tokens)
        return "/score", score_body(tokens, continuations,
                                    continuation_tokens).encode()
    stream = args.stream if stream is None else stream
    return "/generate", generate_request(args, tokens, stream=stream)


def request_start(tokens: str) -> int:
    """The first token ID of a CSV prompt."""
    return int(tokens.split(",", 1)[0])


def planned_request(args, tokens: str, *, mode: str, prompt_len: int,
                    prompt_start: int | None, stream: bool,
                    continuations: int | None,
                    continuation_tokens: int | None, label: str,
                    output: int, samples: int) -> "PlannedRequest":
    """Resolve one request's endpoint, body, result reader and reply contract."""
    path, body = leg_request(args, tokens, mode=mode, stream=stream,
                             continuations=continuations,
                             continuation_tokens=continuation_tokens)
    if mode == "score":
        client = functools.partial(bench.burst_json_sample, field="logprobs")
        expected_length = continuation_tokens
    else:
        client = (bench.burst_stream_sample if stream
                  else bench.burst_json_sample)
        expected_length = args.max_new_tokens
    return PlannedRequest(
        path=path, body=body, prompt_len=prompt_len, output_tokens=output,
        samples=samples, mode=mode, label=label, prompt_start=prompt_start,
        expected_length=expected_length, client=client)


def require_reply_lengths(rows: list[dict], expected_length: int,
                          samples: int, where: str) -> None:
    """Every reply must carry `samples` per-result lists of the full budget."""
    lengths = [[len(stream) for stream in row.get("streams") or []]
               for row in rows]
    expected = [expected_length] * samples
    if any(length != expected for length in lengths):
        bench.fail(f"{where} has per-sample lengths {lengths}, "
                   f"expected {expected}", bench.EXIT_PARTIAL)


def summarize_burst(result: bench.BurstResult, expected_length: int,
                    samples: int) -> dict:
    """The server readout's additions to the shared burst measurement.

    The burst replays the sequential workload, so a reply that did not spend
    the whole budget would silently lower wall, TTFT and req/s; it is refused
    here. The check is per result, not on the total: a group (`n > 1`) or a
    score batch must answer with `samples` per-result lists of
    `expected_length` each, and a sum could hide a short or missing sample
    behind a long one.
    """
    require_reply_lengths(result.samples, expected_length, samples,
                          "a burst reply")
    return measured_burst_summary(result)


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
    command += bench.kv_cache_config_command_args(
        getattr(args, "kv_cache_config", None))
    return command


def leg_shape(args) -> tuple[int, int]:
    """(tokens consumed past the prompt, results per request) for the mode."""
    if args.mode == "generate":
        return args.max_new_tokens, args.n
    return args.continuation_tokens - 1, args.continuations


def sequential_plan(args, prompts: list[tuple[str, int]]) -> list[PlannedRequest]:
    """Resolve the sequential leg's bodies once, for preflight and the wire."""
    output, samples = leg_shape(args)
    return [planned_request(
                args, tokens, mode=args.mode, prompt_len=prompt_len,
                prompt_start=request_start(tokens), stream=args.stream,
                continuations=args.continuations,
                continuation_tokens=args.continuation_tokens,
                label="", output=output, samples=samples)
            for tokens, prompt_len in prompts]


def burst_plan(args) -> list[PlannedRequest]:
    """The concurrent leg's bodies, drawn from their own token range."""
    output, samples = leg_shape(args)
    return [planned_request(
                args, tokens, mode=args.mode, prompt_len=prompt_len,
                prompt_start=start, stream=args.stream,
                continuations=args.continuations,
                continuation_tokens=args.continuation_tokens,
                label="burst", output=output, samples=samples)
            for tokens, prompt_len, start in
            burst_tokens(args.prompt_tokens, args.concurrency,
                         args.burst_prompt_start)]


@dataclasses.dataclass(frozen=True)
class PlannedClass:
    """One mixed traffic class: its resolved request and pricing descriptor."""
    request: PlannedRequest
    spec: ModeSpec
    stream: bool

    @property
    def name(self) -> str:
        return self.request.label

    @property
    def kind(self) -> str:
        return self.request.mode

    @property
    def samples(self) -> int:
        return self.request.samples

    @property
    def expected_length(self) -> int:
        return self.request.expected_length


@dataclasses.dataclass(frozen=True)
class MixedPlan:
    sequence: str
    classes: tuple[PlannedClass, ...]
    order: tuple[str, ...]
    requests: tuple[bench.BurstRequest, ...]

    def contracts(self) -> list[PlannedRequest]:
        return [cls.request for cls in self.classes]


def mixed_plan(args) -> MixedPlan:
    """Resolve each class to one immutable body; every member reuses it."""
    planned = []
    for cls in args.mix_classes:
        tokens = make_prompt(cls.prompt_start, args.prompt_tokens)[0]
        if isinstance(cls, server_suite.GenerateClass):
            mode, stream = "generate", cls.stream
            continuations = continuation_tokens = None
            output, samples = args.max_new_tokens, 1
        else:
            mode, stream = "score", False
            continuations = cls.continuations
            continuation_tokens = cls.continuation_tokens
            output, samples = cls.continuation_tokens - 1, cls.continuations
        request = planned_request(
            args, tokens, mode=mode, prompt_len=args.prompt_tokens,
            prompt_start=cls.prompt_start, stream=stream,
            continuations=continuations,
            continuation_tokens=continuation_tokens, label=cls.name,
            output=output, samples=samples)
        planned.append(PlannedClass(request, MODE_SPECS[mode], stream))
    by_name = {cls.name: cls for cls in planned}
    order = server_suite.dispatch_order(args.mix_classes, args.concurrency)
    requests = tuple(
        bench.BurstRequest(by_name[name].request.path,
                           by_name[name].request.body,
                           by_name[name].request.client, label=name)
        for name in order)
    return MixedPlan(args.mix_sequence, tuple(planned), order, requests)


def class_summary(rows: list[dict], spec: ModeSpec) -> dict:
    """One traffic class's latency, prefill and priced-work rate."""
    timings = [row.get("timings") or {} for row in rows]
    prefill = [bench.tokens_per_s(int(t.get("prompt_n") or 0),
                                  float(t.get("prompt_ms") or 0))
               for t in timings]
    rates = [bench.tokens_per_s(int(t.get(spec.numerator) or 0),
                                float(t.get(spec.denominator) or 0))
             for t in timings]
    summary = {"n": len(rows), **bench.latency_stats(rows),
               "prefill_tokens_per_s": bench.median_mad(prefill),
               spec.rate_key: bench.median_mad(rates)}
    # Only the counters this mode owns: a generate row must not claim a
    # scored_n=0 measurement the endpoint never made.
    for counter in spec.counters:
        summary[counter] = sum(int(t.get(counter) or 0) for t in timings)
    return summary


def measured_burst_summary(result: bench.BurstResult) -> dict:
    """The shared burst summary plus the queueing an engine readout adds."""
    stats = bench.latency_stats(result.samples)
    return {**bench.burst_summary(result, stats),
            "itl_ms": stats["itl_ms"],
            "queue_ms": stats["queue_ms"],
            "max_queue_ms": stats["max_queue_ms"],
            "queued": stats["queued"],
            "peak_queue_depth": result.peaks["max_depth"]}


def check_class_reply(planned: PlannedClass, rows: list[dict]) -> None:
    """A class that did not spend its declared budget prices another workload."""
    where = f"mixed class {planned.name}"
    for row in rows:
        if planned.kind == "generate":
            timings = row.get("timings") or {}
            if timings.get("predicted_n") != planned.expected_length:
                bench.fail(f"{where} spent {timings.get('predicted_n')} "
                           f"tokens, expected {planned.expected_length}",
                           bench.EXIT_PARTIAL)
            if planned.stream and row.get("finish_reason") != "max_tokens":
                bench.fail(f"{where} stream did not spend its budget",
                           bench.EXIT_PARTIAL)
    require_reply_lengths(rows, planned.expected_length, planned.samples, where)


def summarize_mixed(plan: MixedPlan,
                    result: bench.BurstResult) -> dict:
    """Per-class pricing of one closed-loop burst."""
    by_class: dict[str, list[dict]] = {cls.name: [] for cls in plan.classes}
    for row in result.samples:
        rows = by_class.get(row["label"])
        if rows is None:
            bench.fail(f"mixed burst answered unknown class "
                       f"{row['label']!r}", bench.EXIT_PARTIAL)
        rows.append(row)
    expected = Counter(plan.order)
    entries = []
    for planned in plan.classes:
        rows = by_class[planned.name]
        if len(rows) != expected[planned.name]:
            bench.fail(f"mixed class {planned.name} answered {len(rows)} "
                       f"requests, expected {expected[planned.name]}",
                       bench.EXIT_PARTIAL)
        check_class_reply(planned, rows)
        entry = {"name": planned.name, "kind": planned.kind,
                 "rate_key": planned.spec.rate_key,
                 "rate_label": planned.spec.rate_label,
                 "unit": planned.spec.unit,
                 **class_summary(rows, planned.spec)}
        if planned.kind == "score":
            entry["continuations"] = len(rows) * planned.samples
            entry["continuations_per_s"] = (
                None if result.burst_wall_s <= 0
                else entry["continuations"] / result.burst_wall_s)
        entries.append(entry)
    return {"sequence": plan.sequence,
            "dispatch": list(plan.order),
            "classes": entries,
            "overall": measured_burst_summary(result)}


def start_measured_server(args, cache: tuple[int, int | None], port: int,
                          hardware: dict) -> tuple:
    """The one measured-server lifecycle: GPU idle, start, read `/model`."""
    bench.check_gpu_idle(hardware)
    process, log_path = bench.start_server(
        server_command(args, port, cache), port, args.startup_timeout_s,
        "instinct-server-")
    try:
        model = bench.server_model_info(port, args.request_timeout_s)
    except BaseException:
        bench.stop_server(process)
        raise
    return process, log_path, model


def check_model_contract(args, model: dict) -> None:
    """The `/model` facts every measured run depends on."""
    errors = echo_errors(model, launched_shape(args))
    if errors:
        bench.fail("/model does not echo the launched shape: " +
                   "; ".join(errors), bench.EXIT_REGRESSION)
    if args.speculative:
        mtp = bench.mtp_reported(model)
        if mtp is None:
            bench.fail("/model mtp is not a boolean", bench.EXIT_REGRESSION)
        if not mtp:
            bench.fail("--speculative requires a model whose /model reports "
                       "mtp", bench.EXIT_USAGE)
    checks: list[tuple[str, int]] = []
    if args.mode == "score":
        checks.append(("", args.continuations))
    elif args.mode == "mixed":
        checks += [(f"mixed class {cls.name}: ", cls.continuations)
                   for cls in args.mix_classes
                   if isinstance(cls, server_suite.ScoreClass)]
    if not checks:
        return
    limit = bench.positive_cap(model, MAX_SCORE_LIMIT_KEY)
    if limit is None:
        bench.fail(f"/model does not advertise {MAX_SCORE_LIMIT_KEY}",
                   bench.EXIT_REGRESSION)
    for label, value in checks:
        if value > limit:
            bench.fail(f"{label}continuations {value} exceeds the server's "
                       f"{MAX_SCORE_LIMIT_KEY} {limit}", bench.EXIT_USAGE)


def readout_envelope(args, mode: str, model: dict, model_sha: str,
                     code: dict, build: dict, hardware: dict) -> dict:
    """The facts every readout artifact shares, whatever it measured."""
    payload = {
        "schema": READOUT_SCHEMA,
        "mode": mode,
        "created_at": bench.utc_now(),
        "code": code,
        "model": {"path": str(args.model), "sha256": model_sha},
        "server_model": model,
        "backend": args.backend,
        "build": build,
        "hardware": hardware,
    }
    if args.spec_digest is not None:
        payload["spec_digest"] = args.spec_digest
    config_text = bench.kv_cache_config_text(
        getattr(args, "kv_cache_config", None))
    if config_text is not None:
        payload["kv_cache_config"] = config_text
    return payload


def write_readout(args, payload: dict) -> None:
    out = args.out or (bench.DEFAULT_RESULTS /
                       f"server-{bench.utc_stamp()}.json")
    bench.write_json(out, payload)
    print(f"readout: {out}")


def run_mixed(args, plan: MixedPlan, hardware: dict, code: dict,
              model_sha: str, build: dict) -> int:
    process, log_path, model = start_measured_server(
        args, (args.cache_tokens, None), args.port, hardware)
    memory_sampler = bench.memory_sampler(process.pid, hardware)
    try:
        check_model_contract(args, model)
        preflight(model, plan.contracts())
        initial = read_stats(args.port)
        result = bench.run_burst(args.port, list(plan.requests),
                                 args.request_timeout_s)
        observed = read_stats(args.port)["requests"] - initial["requests"]
        if observed != len(plan.requests):
            bench.fail(f"observed {observed} requests through the mixed "
                       f"burst, expected {len(plan.requests)}",
                       bench.EXIT_PARTIAL)
        memory = memory_sampler.stop()
        payload = readout_envelope(args, "mixed", model, model_sha, code,
                                   build, hardware)
        payload.update({
            "prompt_tokens": args.prompt_tokens,
            "prefill_chunk": args.prefill_chunk,
            "cache_tokens": args.cache_tokens,
            "concurrency": args.concurrency,
            "server_max_concurrency": args.max_concurrency,
            "server_max_queued": args.max_queued,
            "peak_device_bytes": memory["peak_device_bytes"],
            "max_rss_kb": memory["max_rss_kb"],
            "burst": summarize_mixed(plan, result),
            "log": log_path,
        })
        write_readout(args, payload)
        return bench.EXIT_OK
    finally:
        memory_sampler.stop()
        bench.stop_server(process)


def run_variant(args, cache_tokens: int, cache_entries: int | None,
                plan: list[PlannedRequest], burst: list[PlannedRequest],
                port: int, hardware: dict) -> tuple[dict, dict]:
    process, log_path, model = start_measured_server(
        args, (cache_tokens, cache_entries), port, hardware)
    memory_sampler = bench.memory_sampler(process.pid, hardware)
    try:
        # The caps are independent of the cache spec, so this server's answer
        # is authoritative for every variant that follows: read it here rather
        # than paying a second model load for a probe.
        check_model_contract(args, model)
        preflight(model, plan + burst)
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
        spec = MODE_SPECS[args.mode]
        rate_key = spec.rate_key
        timing_keys = spec.timing_keys
        for index, request in enumerate(plan):
            path, body, prompt_len = request.path, request.body, request.prompt_len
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
                expected = plan[index - 1].prompt_len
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
            # Tokens over model time, so the rate is comparable across
            # transports; the MTP attempt count is recorded separately.
            forward, forward_ms = sample[spec.numerator], sample[spec.denominator]
            if forward > 0 and forward_ms > 0:
                rate_rates[tag].append(bench.tokens_per_s(forward, forward_ms))
        hits = after["prefill_cache_hits"] - initial["prefill_cache_hits"]
        misses = after["prefill_cache_misses"] - initial["prefill_cache_misses"]
        evictions = (after["prefill_cache_evictions"] -
                     initial["prefill_cache_evictions"])
        observed = after["requests"] - initial["requests"]
        if observed != len(plan):
            bench.fail(f"observed {observed} requests, expected {len(plan)}",
                       bench.EXIT_PARTIAL)
        # Run after the sequential leg so the cache deltas above stay its own.
        # The burst's prompts are cold for every variant, so it is cache
        # independent and runs on the first variant only.
        burst_result = None
        if burst:
            expected_length = burst[0].expected_length
            per_request = burst[0].samples
            requests = [bench.BurstRequest(request.path, request.body,
                                           request.client, label=request.label)
                        for request in burst]
            result = bench.run_burst(port, requests, args.request_timeout_s)
            burst_result = {
                **summarize_burst(result, expected_length, per_request),
                "samples": [{"wall_s": sample["wall_s"],
                             "ttft_s": sample.get("ttft_s"),
                             "itl_ms": sample.get("itl_ms"),
                             "queue_ms": (sample.get("timings") or
                                          {}).get("queue_ms")}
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
            expected = len(plan) + len(burst)
            if total != expected:
                bench.fail(f"observed {total} requests through the burst, "
                           f"expected {expected}", bench.EXIT_PARTIAL)
        rate_stats = {f"{tag}_{rate_key}": bench.median_mad(rates)
                      for tag, rates in rate_rates.items()}
        memory = memory_sampler.stop()
        variant = {
            "cache_tokens": cache_tokens,
            "cache_capacity_tokens": capacity_tokens,
            "cache_entries": cache_entries,
            "cache_capacity_entries": capacity_entries,
            "cache_enabled": cache_enabled,
            "peak_device_bytes": memory["peak_device_bytes"],
            "max_rss_kb": memory["max_rss_kb"],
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
        memory_sampler.stop()
        bench.stop_server(process)


# Every flag that changes what is measured. A catalog run owns these; naming a
# scenario while overriding one would make the artifact attest a recipe it did
# not execute, so the combination is refused instead of silently ignored.
MEASUREMENT_FLAGS = frozenset({
    "--mode", "--prompt-tokens", "--max-new-tokens", "--n", "--stream",
    "--speculative", "--requests", "--concurrency", "--pattern",
    "--burst-prompt-start",
    "--hot-prompts", "--suffix-tokens", "--cache-tokens", "--compare-cache",
    "--cache-budgets", "--cache-entries", "--continuations",
    "--continuation-tokens", "--prefill-chunk", "--max-concurrency",
    "--max-queued", "--kv-cache-config", "--mix-sequence",
    "--mix-generate-stream", "--mix-generate-prompt-start",
    "--mix-score-prompt-start",
})
# Ad-hoc mixed owns its class list; these knobs describe the sequential leg or
# a cache sweep it does not run. Derived from the full set so a newly added
# measurement flag cannot silently pass through this guard.
MIXED_OWNED_FLAGS = frozenset({
    "--mode", "--concurrency", "--max-new-tokens", "--continuations",
    "--continuation-tokens", "--cache-tokens", "--kv-cache-config",
    "--mix-sequence", "--mix-generate-stream", "--mix-generate-prompt-start",
    "--mix-score-prompt-start",
})
MIXED_UNSUPPORTED_FLAGS = MEASUREMENT_FLAGS - MIXED_OWNED_FLAGS


def given_flags(argv: list[str]) -> set[str]:
    """Flag names the caller wrote explicitly, including `--flag=value`."""
    return {token.split("=", 1)[0] for token in argv}


def resolve_scenario(suite, tier_name: str, scenario_name: str) -> dict:
    """The measurement namespace one catalog (tier, scenario) resolves to.

    Only fields the scenario actually consumes are written; the sequential
    leg's knobs stay at their parser defaults for a mixed burst, so they cannot
    masquerade as measured state. The consumed set is the same one the digest
    uses, so the resolver and the recipe cannot drift.
    """
    workload = suite.tiers[tier_name].workload
    scenario = suite.scenarios[scenario_name]
    consumed = server_suite.consumed_workload(scenario, workload)
    resolution = {
        "prompt_tokens": consumed["prompt_tokens"],
        "prefill_chunk": consumed["prefill_chunk"],
        "max_concurrency": consumed["max_concurrency"],
        "max_queued": consumed["max_queued"],
        "cache_tokens": None,
        "cache_budgets": None,
        "cache_entries": None,
        "compare_cache": False,
    }
    # Only a tier that names its own burst range overrides the parser default,
    # so a tier that never sets it resolves to the same measurement as before
    # the knob existed.
    if consumed.get("burst_prompt_start") is not None:
        resolution["burst_prompt_start"] = consumed["burst_prompt_start"]
    if isinstance(scenario, server_suite.MixedScenario):
        resolution.update({
            "mode": "mixed",
            "max_new_tokens": consumed["max_new_tokens"],
            # generate_request reads n for its temperature choice; a mixed
            # class is always a single sample.
            "n": 1,
            "concurrency": scenario.burst_concurrency,
            "cache_tokens": scenario.cache_tokens,
            "mix_sequence": scenario.sequence,
            "mix_classes": scenario.classes,
        })
    elif isinstance(scenario, server_suite.GenerateScenario):
        resolution.update({
            "mode": "generate",
            "stream": scenario.stream,
            "n": scenario.n,
            "speculative": scenario.speculative,
            "continuations": None,
            "continuation_tokens": None,
            "concurrency": scenario.burst_concurrency,
            "max_new_tokens": consumed["max_new_tokens"],
            "requests": consumed["requests"],
            "pattern": consumed["pattern"],
            "cache_budgets": list(consumed["cache_budgets"]),
            "cache_entries": list(consumed["cache_entries"]),
            "suffix_tokens": consumed["suffix_tokens"],
            "hot_prompts": consumed["hot_prompts"] or DEFAULT_HOT_PROMPTS,
        })
    else:
        resolution.update({
            "mode": "score",
            "stream": False,
            # None, not 1: the score CLI branch reads a non-None n as an
            # explicitly passed generate-only flag.
            "n": None,
            "speculative": False,
            "continuations": scenario.continuations,
            "continuation_tokens": scenario.continuation_tokens,
            "concurrency": scenario.burst_concurrency,
            "max_new_tokens": None,
            "requests": consumed["requests"],
            "pattern": consumed["pattern"],
            "cache_budgets": list(consumed["cache_budgets"]),
            "cache_entries": list(consumed["cache_entries"]),
            "suffix_tokens": consumed["suffix_tokens"],
            "hot_prompts": consumed["hot_prompts"] or DEFAULT_HOT_PROMPTS,
        })
    return resolution


def apply_suite(args, raw_argv: list[str], parser) -> None:
    """Resolve a named (tier, scenario) from the catalog into this argv.

    The catalog is the measurement authority: a suite run accepts only
    infrastructure flags, and the resolved values are written into the same
    namespace the ad-hoc CLI produces, so exactly one executor reads them.
    """
    if args.scenario is None:
        if args.suite is not None:
            parser.error("--suite requires --scenario")
        if args.tier is not None:
            parser.error("--tier requires --scenario")
        return
    if args.suite is None:
        parser.error("--scenario requires --suite")
    given = given_flags(raw_argv)
    owned = sorted(given & MEASUREMENT_FLAGS)
    if owned:
        parser.error("--scenario owns the measurement knobs; drop " +
                     ", ".join(owned))
    suite = server_suite.load_suite(args.suite)
    tier_name = args.tier or suite.default_tier
    if tier_name not in suite.tiers:
        bench.fail(f"server suite: unknown tier {tier_name!r} "
                   f"(have {sorted(suite.tiers)})")
    if args.scenario not in suite.scenarios:
        bench.fail(f"server suite: unknown scenario {args.scenario!r}")
    expected = server_suite.scenario_digest(suite, tier_name, args.scenario)
    if args.spec_digest is not None and args.spec_digest != expected:
        bench.fail(f"spec digest {args.spec_digest} does not match the "
                   f"catalog's {expected}", bench.EXIT_REGRESSION)
    args.spec_digest = expected
    for key, value in resolve_scenario(suite, tier_name,
                                       args.scenario).items():
        setattr(args, key, value)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # An abbreviation accepted here would evade the explicit-flag guards
        # below, so the parser must see exactly the flags the guards know.
        allow_abbrev=False)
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
    parser.add_argument("--burst-prompt-start", type=int,
                        default=BURST_PROMPT_START,
                        help="first token ID of the concurrent leg's prompt "
                             "range; its last prompt must stay inside the "
                             f"model vocabulary (default {BURST_PROMPT_START})")
    parser.add_argument("--concurrency", type=int, default=0,
                        help="after the sequential leg, drive this many "
                             f"requests at once (max {bench.CONCURRENCY_MAX}, "
                             "0 disables); generate follows --stream, score "
                             "stays on JSON")
    parser.add_argument("--mode", choices=("generate", "score", "mixed"),
                        default="generate", help="request endpoint to drive")
    parser.add_argument("--stream", action="store_true",
                        help="generate mode: drive the sequential and "
                             "concurrent legs over SSE and record "
                             "time-to-first-token (n=1 only)")
    parser.add_argument("--speculative", action="store_true",
                        help="generate mode: drive MTP drafting (greedy n=1 "
                             "only; requires a model whose /model reports mtp)")
    parser.add_argument("--mix-sequence", choices=("weighted",),
                        default="weighted",
                        help="mixed mode: class order policy in the burst")
    parser.add_argument("--mix-generate-stream", action="store_true",
                        help="mixed mode: stream the generate class so TTFT "
                             "and ITL are recorded")
    parser.add_argument("--mix-generate-prompt-start", type=int,
                        default=220000,
                        help="mixed mode: first token ID of the generate "
                             "class's prompt range")
    parser.add_argument("--mix-score-prompt-start", type=int,
                        default=230000,
                        help="mixed mode: first token ID of the score class's "
                             "prompt range")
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
    bench.add_kv_cache_config_argument(parser)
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
    parser.add_argument("--suite", type=Path,
                        help="serving scenario catalog to resolve --scenario "
                             "and --tier from")
    parser.add_argument("--tier",
                        help="catalog tier (default: the suite's default)")
    parser.add_argument("--scenario",
                        help="catalog scenario to execute; owns every "
                             "measurement knob")
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = parser.parse_args(raw_argv)
    apply_suite(args, raw_argv, parser)
    # Resolve mode defaults, then let the shared request contract decide the
    # cross-field rules; the catalog loader calls the same function.
    if args.mode == "mixed":
        if args.scenario is None:
            # Ad-hoc mixed: the two convenience class flags compile into the
            # same class list the catalog yields.
            given = given_flags(raw_argv)
            unsupported = sorted(given & MIXED_UNSUPPORTED_FLAGS)
            if unsupported:
                parser.error("mixed has no " + ", ".join(unsupported))
            args.cache_tokens = (0 if args.cache_tokens is None
                                 else args.cache_tokens)
            args.n = 1
            args.speculative = False
            args.max_new_tokens = (DEFAULT_MAX_NEW_TOKENS
                                   if args.max_new_tokens is None
                                   else args.max_new_tokens)
            args.continuations = (DEFAULT_CONTINUATIONS
                                  if args.continuations is None
                                  else args.continuations)
            args.continuation_tokens = (DEFAULT_CONTINUATION_TOKENS
                                        if args.continuation_tokens is None
                                        else args.continuation_tokens)
            if (args.max_new_tokens <= 0 or args.continuations <= 0
                    or args.continuation_tokens <= 0):
                parser.error("mixed budgets must be positive")
            args.mix_classes = (
                server_suite.GenerateClass(
                    name="generate", share=1, stream=args.mix_generate_stream,
                    prompt_start=args.mix_generate_prompt_start),
                server_suite.ScoreClass(
                    name="score", share=1, continuations=args.continuations,
                    continuation_tokens=args.continuation_tokens,
                    prompt_start=args.mix_score_prompt_start))
        problems = server_suite.mixed_errors(
            sequence=args.mix_sequence, burst_concurrency=args.concurrency,
            cache_tokens=args.cache_tokens, classes=args.mix_classes,
            prompt_tokens=args.prompt_tokens,
            max_new_tokens=args.max_new_tokens)
        if problems:
            parser.error(problems[0])
    elif args.mode == "generate":
        if args.continuations is not None or args.continuation_tokens is not None:
            parser.error("--continuations/--continuation-tokens are score-only")
        args.max_new_tokens = (DEFAULT_MAX_NEW_TOKENS
                               if args.max_new_tokens is None
                               else args.max_new_tokens)
        args.n = 1 if args.n is None else args.n
        if args.max_new_tokens <= 0 or args.n <= 0:
            parser.error("max-new-tokens and n must be positive")
    else:
        if args.max_new_tokens is not None or args.n is not None:
            parser.error("--max-new-tokens/--n are generate-only")
        args.continuations = (DEFAULT_CONTINUATIONS
                              if args.continuations is None
                              else args.continuations)
        args.continuation_tokens = (DEFAULT_CONTINUATION_TOKENS
                                    if args.continuation_tokens is None
                                    else args.continuation_tokens)
        if args.continuations <= 0:
            parser.error("continuations must be positive")
        if args.continuation_tokens <= 0:
            parser.error("continuation-tokens must be positive")
    if args.mode != "mixed":
        shape_errors = server_suite.request_shape_errors(
            mode=args.mode, stream=args.stream,
            n=args.n if args.n is not None else 1,
            speculative=args.speculative, continuations=args.continuations,
            continuation_tokens=args.continuation_tokens,
            max_new_tokens=args.max_new_tokens,
            burst_concurrency=args.concurrency)
        if shape_errors:
            parser.error(shape_errors[0])
    if args.prompt_tokens <= 0 or args.prefill_chunk <= 0:
        parser.error("prompt-tokens and prefill-chunk must be positive")
    if not 0 <= args.concurrency <= bench.CONCURRENCY_MAX:
        parser.error(f"concurrency must be in [0, {bench.CONCURRENCY_MAX}]")
    # The burst must fit the queue, otherwise the extra requests are refused
    # and the burst measures shedding instead of queueing.
    queue = (bench.CONCURRENCY_MAX if args.max_queued is None
             else args.max_queued)
    if args.concurrency > queue:
        parser.error(f"concurrency {args.concurrency} exceeds the server's "
                     f"queue depth {queue}")
    if args.mode != "mixed":
        # The sequential leg's own knobs; a mixed burst never reads them.
        if args.requests <= 0:
            parser.error("requests must be positive")
        if args.suffix_tokens is not None and args.suffix_tokens <= 0:
            parser.error("suffix-tokens must be positive")
        if args.hot_prompts <= 0:
            parser.error("hot-prompts must be positive")
        if args.pattern != "cycle" and args.hot_prompts != DEFAULT_HOT_PROMPTS:
            parser.error("--hot-prompts requires --pattern cycle")
        if args.cache_budgets is not None and args.cache_tokens is not None:
            parser.error("--cache-tokens and --cache-budgets are mutually "
                         "exclusive")
    if args.max_concurrency is not None and args.max_concurrency <= 0:
        parser.error("max-concurrency must be positive")
    if not args.server.is_file():
        parser.error(f"server not found: {args.server}")
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")
    bench.validate_kv_cache_config(parser, args.kv_cache_config)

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

        if args.mode == "mixed":
            return run_mixed(args, mixed_plan(args), hardware, code,
                             model_sha, build)

        specs = plan_variants(args.cache_tokens, args.cache_budgets,
                              args.cache_entries, args.compare_cache)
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
        plan = sequential_plan(args, prompts)
        burst = burst_plan(args) if args.concurrency > 0 else []
        runs = [
            run_variant(args, cache, entries, plan,
                        burst if offset == 0 else [], args.port + offset,
                        hardware)
            for offset, (cache, entries) in enumerate(specs)
        ]
        variants = [variant for variant, _ in runs]
        server_model = consistent_model(runs)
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
        spec = MODE_SPECS[args.mode]
        result = readout_envelope(args, args.mode, server_model, model_sha,
                                  code, build, hardware)
        result.update({
            "prompt_tokens": args.prompt_tokens,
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
            "metric": {"rate_key": spec.rate_key,
                       "rate_label": spec.rate_label,
                       "unit": spec.unit},
            "variants": variants,
        })
        write_readout(args, result)

        def fmt(stats, spec=".3f", suffix="s"):
            return ("n/a" if stats["median"] is None
                    else f"{stats['median']:{spec}}{suffix}")

        def tag_line(variant, label, key):
            values = [f"{tag}={fmt(variant[f'{tag}_{key}'], '.1f', 'ms')}"
                      for tag in CACHE_TAGS
                      if variant[f"{tag}_{key}"]["median"] is not None]
            if values:
                print(f"    {label} {' '.join(values)}")

        rate_key, rate_label = spec.rate_key, spec.rate_label
        rate_header = spec.unit
        for variant in variants:
            parts = [f"{tag}={fmt(variant[f'{tag}_wall_s'])}"
                     for tag in CACHE_TAGS]
            print(f"  cache={variant['cache_tokens']:>5} "
                  f"entries={variant['cache_capacity_entries']:>4} "
                  f"{' '.join(parts)} hit_rate={variant['hit_rate']} "
                  f"evictions={variant['prefill_cache_evictions']}")
            peak = variant["peak_device_bytes"]
            rss = variant["max_rss_kb"]
            print("    memory: "
                  + (f"peak_device={(peak / bench.MIB):.0f} MiB "
                     if peak is not None else "peak_device=n/a ")
                  + (f"max_rss={(rss / 1024.0):.0f} MiB"
                     if rss is not None else "max_rss=n/a"))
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
