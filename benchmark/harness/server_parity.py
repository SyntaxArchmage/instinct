#!/usr/bin/env python3
"""Server conformance gate for the token-ID HTTP server.

Drives instinct-server and instinct-cli with the same raw token-ID prompt,
greedy budget, and disabled EOS, and compares JSON/SSE token streams with the
CLI's raw token dump. When a score continuation is supplied, it also compares
/score logprobs with the CLI's raw f32 dump. The same server lifetime covers
prompt-cache accounting, stop/EOS termination, group-sampling knobs,
logit-processor controls, and the HTTP error contract. Both sides use the
engine's generate()/scoring path, so
equality is a stable invariant for any backend; cross-implementation parity
with llama.cpp lives in server_compare.py and remains exploratory because it
depends on the reference margin.

Exit 1 on mismatch after writing the readout. With no --model and no
$INSTINCT_TEST_MODEL it prints that it needs a model and exits 77, the ctest
skip code, so a suite without the model stays green.

Example:
  python3 benchmark/harness/server_parity.py --model <gguf> \\
      --engine-build build --backend cpu
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import io
import json
import os
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DEFAULT_BUILD = bench.ROOT / "build-cuda-release"
# Negative, deadline, and disconnect probes must fail quickly by design; a
# short client timeout keeps a buggy server from hanging the whole gate.
PROBE_TIMEOUT_S = 10.0
# A real at-rest mismatch is a bug, not a scheduling artifact, so a long poll
# would only delay it.
AT_REST_POLL_S = 0.5
# (readout key, stream, speculative); speculative output must replay the same
# greedy tokens and must report MTP draft counters.
TRANSPORTS = (
    ("nonstream", False, False),
    ("stream", True, False),
    ("speculative", False, True),
    ("speculative-stream", True, True),
)


class ServerSample(NamedTuple):
    tokens: list[int]
    drafts: int | None = None
    accepted: int | None = None
    # The prompt accounting from the response's `timings`. The prompt they must
    # cover is the same for every transport, so the evaluator is told it once.
    prompt_n: int | None = None
    cache_n: int | None = None
    # What the response says the engine forwarded: decode steps on a plain
    # transport, draft attempts on a speculative one. Each transport's probe
    # runs the full token budget, so the plain value is decided by the tokens.
    decode_steps: int | None = None


def parse_vec(data: bytes, code: str, what: str) -> list:
    if len(data) % 4 != 0:
        bench.fail(f"{what} size {len(data)} is not 4-byte-aligned",
                   bench.EXIT_PARTIAL)
    return list(struct.unpack(f"<{len(data) // 4}{code}", data))


def parse_i32(data: bytes) -> list[int]:
    return parse_vec(data, "i", "token stream")


def parse_f32(data: bytes) -> list[float]:
    return parse_vec(data, "f", "score stream")


def cli_command(cli: Path, model: Path, tokens_csv: str, backend: str,
                prefill_chunk: int) -> list[str]:
    return [str(cli), "--model", str(model), "--tokens", tokens_csv,
            "--backend", backend, "--prefill-chunk", str(prefill_chunk)]


def run_cli(command: list[str], timeout_s: float) -> None:
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=timeout_s)
    if result.returncode != 0:
        bench.fail(f"instinct-cli failed ({result.returncode}): "
                   f"{(result.stderr or result.stdout)[-400:]}",
                   bench.EXIT_PARTIAL)


def samples_cli_flags(samples: dict) -> list[str]:
    flags = ["--samples", str(samples["n"]),
             "--temperature", f"{samples['temperature']:g}",
             "--seed", str(samples["seed"])]
    for key in bench.SAMPLING_KEYS:
        if key in samples:
            flags += [f"--{key.replace('_', '-')}", f"{samples[key]:g}"]
    return flags


def greedy_cli_command(cli: Path, model: Path, tokens_csv: str,
                       max_new_tokens: int, backend: str, prefill_chunk: int,
                       tokens_path: Path) -> list[str]:
    """CLI invocation that dumps the greedy token stream for one prompt."""
    return (cli_command(cli, model, tokens_csv, backend, prefill_chunk)
            + ["--max-new-tokens", str(max_new_tokens), "--eos", "-1",
               "--tokens-out", str(tokens_path)])


def cli_tokens(cli: Path, model: Path, tokens_csv: str, max_new_tokens: int,
               backend: str, prefill_chunk: int, timeout_s: float) -> list[int]:
    """Greedy CLI reference for one prompt, as raw token IDs.

    Runs its own CLI process (and model load), so only the extra prefix-hit
    reference pays this outside `cli_dumps`.
    """
    with tempfile.TemporaryDirectory() as directory:
        tokens_path = Path(directory) / "tokens.i32"
        run_cli(greedy_cli_command(cli, model, tokens_csv, max_new_tokens,
                                   backend, prefill_chunk, tokens_path),
                timeout_s)
        return parse_i32(tokens_path.read_bytes())


def cli_dumps(cli: Path, model: Path, tokens_csv: str, max_new_tokens: int,
              continuation_csvs: list[str], backend: str, prefill_chunk: int,
              timeout_s: float, samples: dict | None = None
              ) -> tuple[list[int], list[list[float]], list[list[int]]]:
    """One CLI process: greedy reference, score frames, and sample streams."""
    want_scores = bool(continuation_csvs)
    with tempfile.TemporaryDirectory() as directory:
        tokens_path = Path(directory) / "tokens.i32"
        scores_path = Path(directory) / "scores.f32"
        samples_path = Path(directory) / "samples.i32"
        command = greedy_cli_command(cli, model, tokens_csv, max_new_tokens,
                                     backend, prefill_chunk, tokens_path)
        for continuation in continuation_csvs:
            command += ["--score", continuation]
        if want_scores:
            command += ["--score-out", str(scores_path)]
        if samples is not None:
            command += samples_cli_flags(samples)
            command += ["--samples-out", str(samples_path)]
        # One process/model load serves the greedy reference, the per-candidate
        # score frames, and the group-sampling streams.
        run_cli(command, timeout_s)
        tokens = parse_i32(tokens_path.read_bytes())
        values = parse_f32(scores_path.read_bytes()) if want_scores else []
        sample_values = (parse_i32(samples_path.read_bytes())
                         if samples is not None else [])
    frames: list[list[float]] = []
    if want_scores:
        lengths = [len(bench.parse_csv_tokens(continuation))
                   for continuation in continuation_csvs]
        if len(values) != sum(lengths):
            bench.fail(f"instinct-cli returned {len(values)} scores for "
                       f"{sum(lengths)} continuation tokens",
                       bench.EXIT_PARTIAL)
        offset = 0
        for length in lengths:
            frames.append(values[offset:offset + length])
            offset += length
    sample_streams: list[list[int]] = []
    if samples is not None:
        group = samples["n"]
        if len(sample_values) != group * max_new_tokens:
            bench.fail(f"instinct-cli wrote {len(sample_values)} sample tokens "
                       f"for {group} x {max_new_tokens}", bench.EXIT_PARTIAL)
        sample_streams = [
            sample_values[index * max_new_tokens:(index + 1) * max_new_tokens]
            for index in range(group)]
    return tokens, frames, sample_streams


def server_tokens(port: int, tokens_csv: str, max_new_tokens: int,
                  timeout_s: float, stream: bool,
                  speculative: bool = False) -> ServerSample:
    url = f"http://127.0.0.1:{port}/generate"
    body = bench.parity_generate_body(tokens_csv, max_new_tokens,
                                      stream=stream,
                                      speculative=speculative)
    if stream:
        result = bench.instinct_stream(url, timeout_s, body)
        return ServerSample(result.tokens, result.speculative_drafts,
                            result.speculative_accepted,
                            result.timings.get("prompt_n"),
                            result.timings.get("cache_n"),
                            result.timings.get("decode_steps"))
    _, payload = bench.http_json(url, timeout_s, body)
    timings = payload.get("timings") or {}
    return ServerSample(payload["tokens"], payload.get("speculative_drafts"),
                        payload.get("speculative_accepted"),
                        timings.get("prompt_n"), timings.get("cache_n"),
                        timings.get("decode_steps"))


def score_request(port: int, tokens_csv: str,
                  continuation_csvs: list[str], timeout_s: float,
                  timeout_ms: int | None = None) -> dict:
    body = bench.score_body(tokens_csv, continuation_csvs, timeout_ms)
    _, payload = bench.http_json(
        f"http://127.0.0.1:{port}/score", timeout_s, body.encode())
    return payload


class ScoreRun(NamedTuple):
    """One /score request: a logprob list per continuation, plus its `timings`.

    The counters are request-level -- one prompt, every continuation -- so they
    live on the request rather than being copied onto each result.
    """

    logprobs: list[list[float]]
    prompt_n: int | None = None
    cache_n: int | None = None
    scored_n: int | None = None
    forwarded_n: int | None = None


def server_scores(port: int, tokens_csv: str,
                  continuation_csvs: list[str],
                  timeout_s: float) -> ScoreRun:
    payload = score_request(port, tokens_csv, continuation_csvs, timeout_s)
    results = bench.request_results(payload)
    if len(results) != len(continuation_csvs):
        bench.fail(f"/score returned {len(results)} results for "
                   f"{len(continuation_csvs)} continuations",
                   bench.EXIT_PARTIAL)
    if any(result.get("cancelled") for result in results):
        bench.fail("/score was cancelled", bench.EXIT_PARTIAL)
    # Both shapes carry one request-level `timings` at the top level: beside
    # `results` for a batch, inside the only result for a single continuation.
    timings = payload.get("timings") or {}
    return ScoreRun([result["logprobs"] for result in results],
                    timings.get("prompt_n"), timings.get("cache_n"),
                    timings.get("scored_n"), timings.get("forwarded_n"))


class GroupSample(NamedTuple):
    """A group request's sample streams plus the request-level `timings`."""

    streams: list[list[int]]
    # The request's shared prompt work is reported once, not per sample, and
    # predicted_n/decode_steps are sums over the samples that actually ran.
    prompt_n: int | None = None
    cache_n: int | None = None
    predicted_n: int | None = None
    decode_steps: int | None = None


def server_samples(port: int, tokens_csv: str, max_new_tokens: int,
                   samples: dict, timeout_s: float) -> GroupSample:
    body = bench.parity_samples_body(tokens_csv, max_new_tokens, samples)
    _, payload = bench.http_json(
        f"http://127.0.0.1:{port}/generate", timeout_s, body)
    results = payload.get("results") or []
    if len(results) != samples["n"]:
        bench.fail(f"/generate returned {len(results)} samples for "
                   f"{samples['n']}", bench.EXIT_PARTIAL)
    streams = [result["tokens"] for result in results]
    if any(len(stream) != max_new_tokens for stream in streams):
        bench.fail("/generate sample length differs from max_new_tokens",
                   bench.EXIT_PARTIAL)
    timings = payload.get("timings") or {}
    return GroupSample(streams, timings.get("prompt_n"), timings.get("cache_n"),
                       timings.get("predicted_n"),
                       timings.get("decode_steps"))


# Counters and gauges recorded from /stats; the capacity pair is the server's
# startup echo and must match the requested configuration.
CACHE_KEYS = ("prefill_cache_hits", "prefill_cache_prefix_hits",
              "prefill_cache_misses", "prefill_cache_evictions",
              "prefill_cache_reused_tokens", "prefill_cache_entries",
              "prefill_cache_tokens", "prefill_cache_capacity_tokens",
              "prefill_cache_capacity_entries")


def evaluate_cache(stats: dict, prompt_len: int, cache_tokens: int,
                   cache_entries: int,
                   expected_requests: int) -> tuple[dict, bool]:
    cache = {key: stats.get(key) for key in CACHE_KEYS}
    # Prefix reuse needs a second prompt and its own CLI reference; this gate
    # covers exact hits only.
    cache["scope"] = "exact-hit"
    expected_hits = expected_requests - 1
    # The first request fills the cache and every later request re-sends the
    # same prompt, so a per-request miss means some path bypassed the cache.
    passed = (
        cache["prefill_cache_capacity_tokens"] == cache_tokens
        and cache["prefill_cache_capacity_entries"] == cache_entries
        and cache["prefill_cache_hits"] == expected_hits
        and cache["prefill_cache_misses"] == 1
        and cache["prefill_cache_reused_tokens"] == expected_hits * prompt_len
        and cache["prefill_cache_entries"] == 1
        and cache["prefill_cache_tokens"] == prompt_len)
    cache["status"] = "pass" if passed else "fail"
    return cache, passed


# The /metrics sample each /stats field must appear as: (sample name,
# exposition type, divisor). Names are spelled out because four generation
# outcomes do not follow `instinct_<key>_total`, and the nanosecond fields are
# exported in seconds (divisor 1e9).
METRIC_SPECS = {
    "requests": ("instinct_requests_total", "counter", 1),
    "queue_rejected": ("instinct_queue_rejected_total", "counter", 1),
    "queue_abandoned": ("instinct_queue_abandoned_total", "counter", 1),
    "generations": ("instinct_generations_total", "counter", 1),
    "speculative_generations": ("instinct_speculative_generations_total",
                                "counter", 1),
    "speculative_drafts": ("instinct_speculative_drafts_total", "counter", 1),
    "speculative_accepted": ("instinct_speculative_accepted_total",
                             "counter", 1),
    "prefill_cache_hits": ("instinct_prefill_cache_hits_total", "counter", 1),
    "prefill_cache_prefix_hits": ("instinct_prefill_cache_prefix_hits_total",
                                  "counter", 1),
    "prefill_cache_reused_tokens": ("instinct_prefill_cache_reused_tokens_total",
                                    "counter", 1),
    "prefill_cache_misses": ("instinct_prefill_cache_misses_total",
                             "counter", 1),
    "prefill_cache_evictions": ("instinct_prefill_cache_evictions_total",
                                "counter", 1),
    "scores": ("instinct_scores_total", "counter", 1),
    "completed": ("instinct_generation_completed_total", "counter", 1),
    "cancelled": ("instinct_generation_cancelled_total", "counter", 1),
    "failed": ("instinct_generation_failed_total", "counter", 1),
    "score_completed": ("instinct_score_completed_total", "counter", 1),
    "score_failed": ("instinct_score_failed_total", "counter", 1),
    "score_cancelled": ("instinct_score_cancelled_total", "counter", 1),
    "prompt_tokens": ("instinct_prompt_tokens_total", "counter", 1),
    "generated_tokens": ("instinct_generated_tokens_total", "counter", 1),
    "scored_tokens": ("instinct_scored_tokens_total", "counter", 1),
    "generation_ns": ("instinct_generation_seconds_total", "counter", 1e9),
    "score_ns": ("instinct_score_seconds_total", "counter", 1e9),
    "queue_ns": ("instinct_queue_seconds_total", "counter", 1e9),
    "queue_depth": ("instinct_queue_depth", "gauge", 1),
    "active": ("instinct_active_requests", "gauge", 1),
    "connections_rejected": ("instinct_connections_rejected_total", "counter", 1),
    "requests_reused": ("instinct_requests_reused_total", "counter", 1),
    "prefill_cache_entries": ("instinct_prefill_cache_entries", "gauge", 1),
    "prefill_cache_tokens": ("instinct_prefill_cache_tokens", "gauge", 1),
    "prefill_cache_capacity_tokens": ("instinct_prefill_cache_capacity_tokens",
                                      "gauge", 1),
    "prefill_cache_capacity_entries": ("instinct_prefill_cache_capacity_entries",
                                       "gauge", 1),
}
# The exposition media type and version token a scraper keys off. The charset
# parameter is allowed to follow, so only the prefix is pinned.
METRICS_CONTENT_TYPE = "text/plain; version=0.0.4"
# An admitted task is in exactly one of these buckets, so at rest
# `requests` equals their sum (docs/design/16-serving-session.md). Every one is
# also a /stats field the /metrics mirror covers; the parity tests pin that.
RECONCILED_TASKS = ("queue_rejected", "queue_abandoned", "completed",
                    "cancelled", "failed", "score_completed", "score_failed",
                    "score_cancelled", "queue_depth", "active")


def metric_sample(key: str) -> tuple[str, str]:
    """The `(sample name, exposition type)` /metrics must have for `key`."""
    name, kind, _ = METRIC_SPECS[key]
    return name, kind


def metric_value(stats: dict, key: str) -> float:
    return stats[key] / METRIC_SPECS[key][2]


def parse_metrics(text: str) -> tuple[dict, list[str]]:
    """Name -> {"type", "value"} from a Prometheus text exposition.

    Only the 0.0.4 subset the server emits is accepted: HELP/TYPE comments and
    exactly one `name value` sample per metric. Anything else is reported so a
    malformed exposition cannot pass as a shorter, valid-looking one.
    """
    samples: dict = {}
    errors: list[str] = []
    help_names: set[str] = set()
    types: dict[str, str] = {}
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("# HELP "):
            name = line[len("# HELP "):].split(" ", 1)[0]
            if name in help_names:
                errors.append(f"duplicate HELP for {name}")
            help_names.add(name)
        elif line.startswith("# TYPE "):
            parts = line[len("# TYPE "):].split(" ", 1)
            if len(parts) != 2 or parts[1] not in ("counter", "gauge"):
                errors.append(f"bad TYPE line: {line}")
            else:
                types[parts[0]] = parts[1]
        elif line.startswith("#"):
            errors.append(f"bad comment line: {line}")
        else:
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                errors.append(f"bad sample line: {line}")
            elif parts[0] in samples:
                errors.append(f"duplicate sample for {parts[0]}")
            else:
                try:
                    samples[parts[0]] = {"value": float(parts[1])}
                except ValueError:
                    errors.append(f"bad sample value: {line}")
    for name, sample in samples.items():
        sample["type"] = types.get(name)
        if sample["type"] is None:
            errors.append(f"missing TYPE for {name}")
        if name not in help_names:
            errors.append(f"missing HELP for {name}")
    for name in sorted(set(types) - set(samples)):
        errors.append(f"TYPE without a sample: {name}")
    return samples, errors


def reuse_window_covered(responses, reused: int) -> bool:
    """A probe window's responses reported the reuse the window moved.

    A leg that sends several requests takes one snapshot pair around all of
    them, so the ledger only says how much was reused, not by which request.
    This is the ledger's half: the reuse the responses report between them must
    be that total. It is deliberately not a substitute for a per-response rule
    -- on its own it accepts twelve responses that agree with each other and
    not with the cache, which is why every caller pairs it with one.
    """
    return sum(response.cache_n or 0 for response in responses) == reused


def evaluate_telemetry(stats: dict, metrics: dict) -> tuple[dict, bool]:
    """At-rest /stats balance plus its /metrics mirror.

    Every probe leaves its task in exactly one accounting bucket, so with
    nothing queued or running `requests` must equal the sum of the outcome
    buckets. The exposition is a monitoring contract of its own: each /stats
    field must appear with the documented name, type and value.
    """
    samples, errors = parse_metrics(metrics["body"])
    if metrics["http_status"] != 200:
        errors.append(f"/metrics returned {metrics['http_status']}")
    if not metrics["content_type"].startswith("text/plain; version=0.0.4"):
        errors.append(f"/metrics content type {metrics['content_type']!r}")
    for key, (name, kind, divisor) in METRIC_SPECS.items():
        sample = samples.get(name)
        if sample is None:
            errors.append(f"/metrics is missing {name} ({key})")
        elif sample["type"] != kind:
            errors.append(f"{name} is {sample['type']}, not {kind}")
        else:
            expected = stats[key] / divisor
            # Durations are printed with 6 decimals; the rest are integral.
            if abs(sample["value"] - expected) > (1e-6 if divisor != 1 else 0):
                errors.append(f"{name} {sample['value']} != /stats {key} "
                              f"{expected}")
    names = {spec[0] for spec in METRIC_SPECS.values()}
    for name in sorted(set(samples) - names):
        errors.append(f"/metrics has an unaccounted sample {name}")
    metrics_ok = not errors
    # Reuse counts requests served after the first on a connection, so it is a
    # subset of the requests that reached admission -- outside the identity,
    # but bounded by it.
    if stats["requests_reused"] > stats["requests"]:
        errors.append(f"requests_reused {stats['requests_reused']} > "
                      f"requests {stats['requests']}")
        metrics_ok = False
    accounted = accounted_tasks(stats)
    rested = at_rest(stats)
    passed = reconciliation_deficit(stats) == 0 and rested and metrics_ok
    return {
        "status": "pass" if passed else "fail",
        "requests": stats["requests"],
        "accounted": accounted,
        "queue_depth": stats["queue_depth"],
        "active": stats["active"],
        "metrics": {
            "status": "pass" if metrics_ok else "fail",
            "content_type": metrics["content_type"],
            "samples": len(samples),
            "errors": errors[:10],
        },
    }, passed


# The interleaved order matters: each route must be *followed* by another
# request, otherwise its fd handback is never exercised.
KEEPALIVE_ROUTES = ("/generate", "/score", "/generate")
# A small budget keeps the streamed frame cheap; the token count is not this
# probe's claim, so it only needs to be non-zero.
STREAM_FRAME_TOKENS = 3
# Pipelining: the three requests leave in ONE write, so the handler's buffer
# already holds the next request when it answers the first. Both generations
# replay the parity prompt the rest of the lifetime has already cached, so the
# window's reuse delta is theirs and each reply's share is predictable. The
# order is one fact: the probe sends exactly this sequence and the evaluator
# reads the replies against it.
PIPELINE_ORDER = ("generate", "health", "generate")
# The facts one reply is localised by; the body is never written to the readout.
FRAME_KEYS = ("status", "content_length", "connection")
# What the window must see: two requests on one connection (one reuse), two
# completed generations, both answered from the cache the parity prompt filled.
PIPELINE_STATS = {"requests": 2, "requests_reused": 1, "generations": 2,
                  "completed": 2, "cancelled": 0, "failed": 0,
                  "prefill_cache_hits": 2, "prefill_cache_misses": 0}


def keepalive_probe(port: int, tokens_csv: str,
                    timeout_s: float) -> tuple[dict, bool]:
    """Generate, score, generate -- all on one reused connection.

    Every other probe opens a fresh socket with `Connection: close`, so the
    path where a queued task finishes, the writer drains, and the handler reads
    the next request on the same fd is otherwise untested. Both queued routes
    are interleaved so each one has a follow-up, which is the only way this leg
    can observe that route handing the connection back. Keep-alive also makes
    `Content-Length` mandatory: without it a client cannot find the next
    response.
    """
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    statuses: list[int] = []
    framed = True
    nonempty = True
    try:
        with contextlib.closing(socket.create_connection(
                ("127.0.0.1", port), timeout=probe_timeout)) as sock:
            for path in KEEPALIVE_ROUTES:
                if path == "/generate":
                    body = bench.parity_generate_body("1,2", 1)
                    field = "tokens"
                else:
                    body = bench.score_body(tokens_csv, ["1,2"]).encode()
                    field = "logprobs"
                sock.sendall(request_head(path, len(body), keep_alive=True) +
                             body)
                response = http.client.HTTPResponse(sock)
                response.begin()
                statuses.append(response.status)
                if response.getheader("Content-Length") is None:
                    framed = False
                payload = bench.parse_json_body(response.read(),
                                                f"keep-alive {path}")
                # Presence is the framing claim; exact values belong to the
                # parity legs, which pin them on their own connections.
                if not payload.get(field):
                    nonempty = False
    except (OSError, http.client.HTTPException) as error:
        return {"statuses": statuses, "content_length": framed,
                "status": "fail", "error": transport_error(error)}, False
    passed = (len(statuses) == len(KEEPALIVE_ROUTES)
              and all(status == 200 for status in statuses)
              and framed and nonempty)
    return {"statuses": statuses, "content_length": framed,
            "status": "pass" if passed else "fail"}, passed


# One HTTP version's connection policy: whether an ordinary request keeps the
# connection alive. HTTP/1.1 keeps it by default and HTTP/1.0 closes it; each
# can be overridden by `Connection: close` / `Connection: keep-alive`.
#
# The first four are static: `/health` is answered inline on the handler
# thread, so the reply's header and the socket's lifetime are the whole claim.
# The last one is a queued route, and its job is the carrier: the parser's
# verdict has to travel `admit()` -> `QueuedTask::keep_alive` -> the writer,
# or a client that spoke HTTP/1.0 is told the connection stays open while the
# handler closes it.
HTTP_VERSION_CASES = (
    ("http10-default", b"/health", b"HTTP/1.0", None, False),
    ("http10-keep-alive", b"/health", b"HTTP/1.0", b"keep-alive", True),
    ("http11-default", b"/health", b"HTTP/1.1", None, True),
    ("http11-close", b"/health", b"HTTP/1.1", b"close", False),
    ("generate-http10-default", b"/generate", b"HTTP/1.0", None, False),
)


def version_health_head(version: bytes, connection: bytes | None) -> bytes:
    """`GET /health` on `version`, with an optional Connection header.

    Derived from `HEALTH_REQUEST`, so the request line and Host stay the ones
    every other health probe sends.
    """
    head = HEALTH_REQUEST.replace(b"HTTP/1.1", version, 1)
    if connection is None:
        return head
    return head.replace(b"\r\n\r\n",
                        b"\r\nConnection: " + connection + b"\r\n\r\n", 1)


def version_case_head(path: bytes, version: bytes,
                      connection: bytes | None) -> bytes:
    """The request a version case sends: a health probe or a generation."""
    if path == b"/health":
        return version_health_head(version, connection)
    body = b"tokens=1,2&max_new_tokens=1&temperature=0&n=1&eos=-1"
    return request_head("/generate", len(body), version=version.decode(),
                        connection=(connection.decode() if connection else None),
                        omit_connection=connection is None) + body


def http_version_probe(port: int, timeout_s: float) -> tuple[dict, bool]:
    """Each version's default connection policy, and the explicit override.

    A client that guesses the wrong policy either loses a reusable connection
    or waits on one the server already closed -- and neither shows up in the
    status code. The probe therefore reads the reply's own `Connection` header
    and then tests the consequence on the wire: a keeping connection must
    answer a second request, a closing one must end at EOF after the first.

    The static cases use `GET /health` because it touches no task; the queued
    case exists precisely because `/generate` does go through a task, and the
    request's keep-alive verdict must survive that hand-off.
    """
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    cases = {}
    passed = True
    for name, path, version, connection, stays_open in HTTP_VERSION_CASES:
        request = version_case_head(path, version, connection)
        case = {}
        answered = False
        try:
            with contextlib.closing(socket.create_connection(
                    ("127.0.0.1", port), timeout=probe_timeout)) as sock:
                buffer = bytearray()
                sock.sendall(request)
                facts, body = read_frame(sock, buffer)
                case["http_status"] = facts["status"]
                case["connection"] = facts["connection"]
                answered = (body == HEALTH_BODY if path == b"/health"
                            else facts["status"] == 200 and bool(body))
                if stays_open:
                    # The second request proves the connection survived the
                    # first reply; its own answer says the reuse worked.
                    sock.sendall(request)
                    second, _ = read_frame(sock, buffer)
                    case["reused_status"] = second["status"]
                else:
                    # A healthy server closes right after the framed reply;
                    # the grace only bounds a server that wrongly keeps it.
                    sock.settimeout(min(probe_timeout, INTERIM_TIMEOUT_S))
                    try:
                        case["closed"] = sock.recv(1) == b""
                    except socket.timeout:
                        case["closed"] = False
        except OSError as error:
            case["error"] = transport_error(error)
        expected_connection = "keep-alive" if stays_open else "close"
        declared = (case.get("connection") or "").lower() == expected_connection
        followed = (case.get("reused_status") == 200 if stays_open
                     else case.get("closed") is True)
        case_passed = answered and declared and followed
        case["expected"] = expected_connection
        case["status"] = "pass" if case_passed else "fail"
        passed = passed and case_passed
        cases[name] = case
    return {"status": "pass" if passed else "fail", "cases": cases}, passed


def pipeline_probe(port: int, tokens_csv: str, max_new_tokens: int,
                   timeout_s: float) -> dict:
    """Three requests in one write: the buffer already holds the next ones.

    The handler parses a request, answers it, then parses whatever the buffer
    still holds. Sending all three at once is the only way to observe that,
    and it costs nothing extra: the replies are separated by
    `Content-Length`, which is exactly the framing claim the leg makes. If the
    server waited for a second request before answering the first -- or
    dropped the bytes it had already read -- the second and third responses
    would never arrive.

    The budget is the gate's own `--max-new-tokens`, so the CLI dump the
    transports leg already paid for is a reference for these replies too.
    """
    body = bench.parity_generate_body(tokens_csv, max_new_tokens)
    generate = request_head("/generate", len(body), keep_alive=True) + body
    writes = {"generate": generate, "health": HEALTH_REQUEST}
    result = {"responses": []}
    try:
        with contextlib.closing(socket.create_connection(
                ("127.0.0.1", port),
                timeout=min(timeout_s, PROBE_TIMEOUT_S))) as sock:
            sock.sendall(b"".join(writes[kind] for kind in PIPELINE_ORDER))
            buffer = bytearray()
            for _ in PIPELINE_ORDER:
                facts, payload = read_frame(sock, buffer)
                result["responses"].append({**facts, "payload": payload})
                # An unframed reply has no boundary, so the next one cannot be
                # located: reading on would only block until the socket
                # timeout. The replies that did arrive are the readout.
                if payload is None:
                    break
    except OSError as error:
        result["error"] = transport_error(error)
        return result
    return result


def evaluate_pipeline(probe: dict, reference: list[int], prompt_tokens: int,
                      reused: int, stats_before: dict, stats_after: dict
                      ) -> tuple[dict, bool]:
    """Three pipelined replies, framed and answered in request order.

    The discriminating fact is that all three frames arrive at all, cut off the
    same buffer by `Content-Length`: an implementation that discards the bytes
    it already read, or waits for another write before answering, never
    delivers the second and third. The middle reply being the health body is a
    cheap consistency check on top, not an ordering proof -- this server
    answers on its own handler thread, so it could not reorder if it tried.

    Both generations replay the already-cached parity prompt, so each must
    report `0 + prompt` (`reuse_covered`) and replay the CLI reference. That
    reference is the point: comparing the two replies with each other would
    accept a broken adoption that returned the same wrong stream twice.
    """
    replies = probe["responses"]
    if len(replies) != len(PIPELINE_ORDER):
        return _pipeline_failure(probe, "missing replies", reused,
                                 stats_before, stats_after)
    if any(reply["content_length"] is None
           or reply["connection"] != "keep-alive" for reply in replies):
        return _pipeline_failure(probe, "a reply is not framed for reuse",
                                 reused, stats_before, stats_after)
    if any(reply["status"] != 200 for reply in replies):
        return _pipeline_failure(probe, "a reply is not 200", reused,
                                 stats_before, stats_after)
    if replies[PIPELINE_ORDER.index("health")]["payload"] != HEALTH_BODY:
        return _pipeline_failure(probe, "the health reply is out of order",
                                 reused, stats_before, stats_after)
    generations = [index for index, kind in enumerate(PIPELINE_ORDER)
                   if kind == "generate"]
    summaries = []
    for index in generations:
        try:
            payload = bench.parse_json_body(replies[index]["payload"],
                                            "pipelined generate")
        except bench.BenchError:
            return _pipeline_failure(probe, "a generation is not JSON",
                                     reused, stats_before, stats_after)
        timings = payload.get("timings") or {}
        summaries.append(GenerateSummary(
            payload.get("tokens") or [], payload.get("finish_reason"),
            decode_steps=timings.get("decode_steps"),
            prompt_n=timings.get("prompt_n"), cache_n=timings.get("cache_n")))
    cases = {}
    passed = True
    for index, summary in zip(generations, summaries):
        # Both replay the parity prompt, which the cache ledger above already
        # filled: each response must report that whole reuse, not merely cover
        # the prompt, or a prefill the cache skipped would be priced as work.
        reuse_ok = bench.reuse_covered(summary.prompt_n, summary.cache_n,
                                       prompt_tokens, prompt_tokens)
        # Every reply's status is 200 above, so this is `completed`'s rule for
        # this leg; the same idiom as the termination and processor legs.
        case_passed = (summary.finish_reason == "max_tokens"
                       and summary.tokens == reference
                       and bench.steps_covered(summary.decode_steps, summary.tokens)
                       and reuse_ok)
        passed = passed and case_passed
        cases[f"generate{index}"] = {
            "status": "pass" if case_passed else "fail",
            "tokens": summary.tokens,
            "expected_tokens": reference,
            "prompt_n": summary.prompt_n,
            "cache_n": summary.cache_n,
            "reuse_covered": reuse_ok,
        }
    # Each response already pins its own share to the whole prompt, so this
    # window check is an idiom shared with the termination and processor legs
    # rather than the claim that decides here.
    window_ok = reuse_window_covered(summaries, reused)
    stats, stats_passed = stats_record(stats_before, stats_after,
                                       PIPELINE_STATS)
    passed = passed and window_ok and stats_passed
    return {"status": "pass" if passed else "fail",
            "expected_order": list(PIPELINE_ORDER),
            "window_reused_tokens": reused,
            "window_reuse_covered": window_ok,
            "cases": cases,
            "stats": stats}, passed


def _pipeline_failure(probe: dict, reason: str, reused: int,
                      stats_before: dict, stats_after: dict
                      ) -> tuple[dict, bool]:
    """A failed leg still writes every field the contract requires.

    The bodies are dropped: what arrived is the status and framing of each
    reply, which is what localises a framing or ordering failure. The window
    and counter blocks are still written, with what the ledger says, so a leg
    that failed before it could check them is not also missing from them.
    """
    stats, _ = stats_record(stats_before, stats_after, PIPELINE_STATS)
    failure = {"status": "fail", "expected_order": list(PIPELINE_ORDER),
               "reason": reason, "window_reused_tokens": reused,
               "window_reuse_covered": False, "cases": {}, "stats": stats,
               "responses": [{key: reply[key] for key in FRAME_KEYS}
                             for reply in probe["responses"]]}
    if "error" in probe:
        failure["error"] = probe["error"]
    return failure, False


class GenerateSummary(NamedTuple):
    """One /generate response: tokens, finish reason, and its `timings`."""

    tokens: list[int]
    finish_reason: str
    # What the response claims the engine forwarded. On plain transports this
    # is decode steps; on speculative ones it is draft attempts, so the two are
    # reported together and each compared with its own unit.
    decode_steps: int | None = None
    # Draft attempts and the subset the main model accepted. Only the MTP
    # driver reports them; accepted never exceeds the attempts that produced it.
    speculative_drafts: int | None = None
    speculative_accepted: int | None = None
    # The prompt work this response reported: tokens forwarded and tokens
    # reused from the cache. A request that completes must account for every
    # prompt token between the two.
    prompt_n: int | None = None
    cache_n: int | None = None


# An idle slot must be reclaimed within the advertised timeout plus scheduling
# slack; the read timeout the server falls back to was 10 s.
IDLE_RECLAIM_SLACK_MS = 1500


# The window is an upper bound: sampling ends when the generation's response is
# readable. The interval keeps the probe's own polling from dominating the load
# it observes.
LIVE_SNAPSHOT_TOKENS = 32
LIVE_SNAPSHOT_WINDOW_S = 2.0
LIVE_SNAPSHOT_INTERVAL_S = 0.005


def idle_reclaim_probe(port: int, idle_timeout_ms: int,
                       timeout_s: float) -> tuple[dict, bool]:
    """A connection that sends nothing is reclaimed at the advertised timeout.

    Two cases, because both park a thread and one of the `max_connections`
    slots: a client that connects and never sends, and one that completes a
    request and then goes quiet. Both must close within the timeout plus
    scheduling slack; the read timeout the request path uses is 10 s.
    """
    del timeout_s  # the deadline is the advertised timeout, not the probe cap
    probe_timeout = (idle_timeout_ms + IDLE_RECLAIM_SLACK_MS) / 1000.0
    result = {"idle_ms": idle_timeout_ms, "silent_ms": None,
              "after_request_ms": None, "http_status": None}

    def wait_for_close(sock: socket.socket) -> float:
        started = time.monotonic()
        # Any bytes after the advertised timeout would mean the server is
        # still holding the connection open for another request.
        trailing = read_socket(sock)
        if trailing:
            return float("inf")
        return (time.monotonic() - started) * 1000.0

    try:
        with contextlib.closing(socket.create_connection(
                ("127.0.0.1", port), timeout=probe_timeout)) as sock:
            result["silent_ms"] = round(wait_for_close(sock), 1)
        with contextlib.closing(socket.create_connection(
                ("127.0.0.1", port), timeout=probe_timeout)) as sock:
            result["http_status"] = response_status(health_head(sock))
            result["after_request_ms"] = round(wait_for_close(sock), 1)
    except OSError as error:
        result.update(status="fail", error=transport_error(error))
        return result, False
    limit = idle_timeout_ms + IDLE_RECLAIM_SLACK_MS
    passed = (result["http_status"] == 200
              and result["silent_ms"] <= limit
              and result["after_request_ms"] <= limit)
    result["status"] = "pass" if passed else "fail"
    return result, passed


HEALTH_REQUEST = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
HEALTH_BODY = b"ok\n"


def health_head(sock: socket.socket) -> bytes:
    """Send GET /health and read its header block.

    The answer is keep-alive, so the header block is the frame boundary;
    reading to EOF would wait for a close that never comes.
    """
    sock.sendall(HEALTH_REQUEST)
    return read_socket(sock, until=b"\r\n\r\n")


# A client that connects and then waits before sending: the opposite shape
# from idle_reclaim, which requires a silent connection to be dropped. The wait
# outlasts the timeout the same server advertises by default, so an
# implementation that reads "0" as "reclaim now" -- which polling with a zero
# timeout does -- cannot pass by luck. Deriving the wait from `/model` rather
# than a literal keeps that property if the default ever changes.
PENDING_DELAY_SLACK_MS = 500


def pending_request_probe(port: int, reference_idle_ms: int,
                          timeout_s: float) -> tuple[dict, bool]:
    """A silent client is waited for, not hung up on, while reclamation is off.

    `reference_idle_ms` is the timeout the same server advertises with
    reclamation on: the probe waits past it, so an implementation that ignores
    the flag and falls back to the default cannot pass.
    """
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    delay_ms = reference_idle_ms + PENDING_DELAY_SLACK_MS
    result = {"reference_idle_ms": reference_idle_ms, "delay_ms": delay_ms,
              "http_status": None}
    try:
        with contextlib.closing(socket.create_connection(
                ("127.0.0.1", port), timeout=probe_timeout)) as sock:
            time.sleep(delay_ms / 1000.0)
            response = health_head(sock)
    except OSError as error:
        result.update(status="fail", error=transport_error(error))
        return result, False
    result["http_status"] = response_status(response)
    passed = result["http_status"] == 200
    result["status"] = "pass" if passed else "fail"
    return result, passed


def stream_frame_probe(port: int, tokens_csv: str, timeout_s: float) -> dict:
    """A streamed generation's frame: no length, closed to delimit it.

    An SSE response has no Content-Length, so the closing connection is the
    only frame boundary. Every other leg reads streams through urllib, which
    hides both facts; this one reads the frame directly and claims only frame
    facts -- the token stream itself is pinned by the transports leg. The
    terminal event's prompt account travels with the frame, so the leg can
    hold it to the cache.
    """
    body = bench.parity_generate_body(tokens_csv, STREAM_FRAME_TOKENS,
                                      stream=True)
    # Every fact the readout carries starts null: a transport failure must
    # still produce the shape the contract requires.
    result = {"http_status": None, "content_type": None, "connection": None,
              "content_length": None, "closed": False, "finish_reason": None,
              "timings": {}}
    try:
        with contextlib.closing(connect_generate(port, body, timeout_s)) as sock:
            response = http.client.HTTPResponse(sock)
            response.begin()
            result.update(http_status=response.status,
                          content_type=response.getheader("Content-Type"),
                          connection=response.getheader("Connection"),
                          content_length=response.getheader("Content-Length"))
            stream = response.read()  # until the server closes
    except (OSError, http.client.HTTPException) as error:
        result["error"] = transport_error(error)
        return result
    finish = sse_finish_event(stream)
    # A stream that ends without a finish event has no termination to frame.
    result["closed"] = stream.endswith(b"\n\n")
    result["finish_reason"] = finish.get("finish_reason")
    result["timings"] = finish.get("timings") or {}
    return result


def evaluate_stream_frame(probe: dict, prompt_tokens: int,
                          reused: int) -> tuple[dict, bool]:
    """The frame contract, plus the account the framed stream reported.

    `frame_passed` is the leg's framing claim -- `text/event-stream`, no
    length, closed to delimit itself -- plus `completed`, the same rule the
    other legs use for "the executor ran this one to its budget" (a stream
    with a deadline could end cancelled and still be correctly framed). The
    prompt account is likewise the completed-leg rule: the stream ran to its
    budget, so its prompt must be covered whole and its cache share must be
    the reuse this request's own window moved.
    """
    reply = {"status": probe["http_status"],
             "finish_reason": probe["finish_reason"]}
    frame_passed = ((probe["content_type"] or "").startswith("text/event-stream")
                    and probe["content_length"] is None
                    and probe["connection"] == "close"
                    and probe["closed"]
                    and completed(reply))
    timings = probe["timings"]
    reuse_ok = bench.reuse_covered(timings.get("prompt_n"),
                                   timings.get("cache_n"),
                                   prompt_tokens, reused)
    passed = frame_passed and reuse_ok
    result = {key: value for key, value in probe.items() if key != "timings"}
    result.update({
        "frame_passed": frame_passed,
        "prompt_n": timings.get("prompt_n"),
        "cache_n": timings.get("cache_n"),
        "reused_tokens": reused,
        "reuse_covered": reuse_ok,
        "status": "pass" if passed else "fail",
    })
    return result, passed


def sse_events(received: bytes) -> list[dict]:
    """Every SSE event payload in a buffered response, in emission order.

    One parsing rule for the legs that read a stream as bytes rather than
    through `bench.http_sse` (a half-closed connection cannot use urllib).
    """
    events = []
    for line in received.splitlines():
        if not line.startswith(b"data:"):
            continue
        events.append(bench.parse_json_body(line[5:].strip(), "SSE event"))
    return events


def sse_tokens(received: bytes) -> list[int]:
    """The token IDs a streamed /generate reported, in emission order."""
    return [event["token"] for event in sse_events(received)
            if "token" in event]


def interleaving_probe(port: int, long_csv: str, short_csv: str,
                       timeout_s: float) -> dict:
    """A short request answers while a long one is still decoding.

    `--max-concurrency` exists so a long prompt stops holding the model while a
    short request waits. The probe admits the long request, waits for it to be
    admitted, then streams the short one beside it: the executor's own `active`
    gauge must reach the cap during the overlap, the short stream's first token
    must arrive before the long response is readable, and both streams must
    produce their CLI reference tokens. A serial executor fails the first two
    -- it answers in arrival order and never has two sequences.

    Round-robin equalizes turns, not work, so the short request's *total*
    latency still trails long prefill chunks; that is the current policy, and
    this leg claims only what the policy promises.
    """
    long_body = bench.parity_generate_body(long_csv, INTERLEAVE_MAX_NEW_TOKENS)
    short_body = bench.parity_generate_body(short_csv,
                                            INTERLEAVE_MAX_NEW_TOKENS,
                                            stream=True)
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    before = read_stats(port, probe_timeout)
    with contextlib.closing(connect_generate(port, long_body, timeout_s,
                                             cap=None)) as long_sock:
        wait_counter(port, before, "generations", 1, probe_timeout)
        peak_active = 0
        with contextlib.closing(socket.create_connection(
                ("127.0.0.1", port), timeout=probe_timeout)) as stats_sock:
            long_started = time.monotonic()
            with contextlib.closing(connect_generate(
                    port, short_body, timeout_s, cap=None)) as short_sock:
                ttft_s = None
                # Both sockets are sampled until the long one answers: the
                # overlap ends there, and every fact this leg claims is
                # observable inside it.
                while not select.select([long_sock], [], [], 0)[0]:
                    stats = bench.json_get_reused(stats_sock, "/stats")
                    peak_active = max(peak_active, stats["active"])
                    if ttft_s is None and select.select([short_sock], [], [],
                                                        0)[0]:
                        ttft_s = time.monotonic() - long_started
                    time.sleep(LIVE_SNAPSHOT_INTERVAL_S)
                short_bytes = read_socket(short_sock)
                long_bytes = read_socket(long_sock)
            long_s = time.monotonic() - long_started
    # A first token that never arrived before the long answer is a failure,
    # not a reason to raise: the verdict comes from the comparison below.
    return {"streams": {"long": long_bytes, "short": short_bytes},
            "ttft_s": ttft_s, "peak_active": peak_active, "long_s": long_s}


def evaluate_interleaving(probe: dict, max_concurrency: int,
                          references: dict[str, list[int]]
                          ) -> tuple[dict, bool]:
    """Two sequences run at once, the short one answers first, tokens hold."""
    long_reply = generation_reply(probe["streams"]["long"])
    short_tokens = sse_tokens(probe["streams"]["short"])
    matched = {"long": (completed(long_reply)
                        and long_reply["tokens"] == references["long"]),
               "short": short_tokens == references["short"]}
    # `active` reaching the configured cap is the server stating that two
    # sequences were live: the queue depth alone cannot distinguish a queued
    # request from a running one.
    concurrent = probe["peak_active"] >= min(2, max_concurrency)
    ttft = probe["ttft_s"]
    passed = ttft is not None and concurrent and all(matched.values())
    return {
        "status": "pass" if passed else "fail",
        "max_concurrency": max_concurrency,
        "peak_active": probe["peak_active"],
        "ttft_ms": None if ttft is None else round(ttft * 1000, 1),
        "long_ms": round(probe["long_s"] * 1000, 1),
        # The serial property this leg exists to refute: a first token inside
        # the long request's lifetime is what arrival-order execution cannot
        # produce.
        "long_still_running": ttft is not None,
        "long": {"status": "pass" if matched["long"] else "fail",
                 "tokens": long_reply["tokens"],
                 "expected_tokens": references["long"]},
        "short": {"status": "pass" if matched["short"] else "fail",
                  "tokens": short_tokens,
                  "expected_tokens": references["short"]},
    }, passed


# A mixed-traffic leg: one long streaming generation holds the model while a
# queue of requests of every kind (plain, group sampling, /score) waits behind
# it. The long budget is what buys a window long enough to sample.
MIXED_LONG_TOKENS = 256
MIXED_PLAIN_TOKENS = 32
MIXED_LONG_MAX_NEW_TOKENS = 96
MIXED_PLAIN_MAX_NEW_TOKENS = 8
MIXED_GROUP = 2
MIXED_SCORE_CONTINUATION = (1, 2)
MIXED_QUEUE_DEPTH = 8
# Its own token range, inside the vocab: a prompt that hit another leg's cache
# would turn this leg's prefill (and its window) into a clone.
MIXED_PROMPT_START = 210000
# The plain prompt is a *different* range: sharing a prefix with the long
# prompt would make it a cache hit whose prefill is a clone, and the window
# this leg samples would shrink to the clone.
MIXED_PLAIN_PROMPT_START = 212000


def mixed_traffic_probe(port: int, long_csv: str, plain_csv: str,
                        timeout_s: float) -> dict:
    """Interleave every request shape, then read the accounting while it runs.

    The executor owns two kinds of request: the ones the interleaving driver
    runs (any n, no drafting) and the ones that keep their serial driver and
    wait for the model to be free (/score). Both kinds are live at the same
    time only under this mix, and the reconciliation identity has to hold
    across the handoffs -- a task that changes owner must never leave
    `requests` or land in no bucket.

    The long generation is streamed so it stays live for the whole window; the
    queued requests are non-stream so each answers with one JSON body that pins
    its own outcome.
    """
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    long_body = bench.parity_generate_body(
        long_csv, MIXED_LONG_MAX_NEW_TOKENS, stream=True)
    plain_body = bench.parity_generate_body(plain_csv,
                                            MIXED_PLAIN_MAX_NEW_TOKENS)
    group_body = bench.generate_body(
        plain_csv, MIXED_PLAIN_MAX_NEW_TOKENS, MIXED_GROUP, eos=-1,
        temperature=1.0, seed=0).encode()
    score_body = bench.score_body(
        plain_csv, [bench.token_csv(MIXED_SCORE_CONTINUATION)]).encode()
    queued_paths = ([("/generate", plain_body)] * (MIXED_QUEUE_DEPTH // 2)
                    + [("/generate", group_body)] * (MIXED_QUEUE_DEPTH // 4)
                    + [("/score", score_body)] * (MIXED_QUEUE_DEPTH // 4))
    before = read_stats(port, probe_timeout)
    with contextlib.closing(connect_generate(port, long_body, timeout_s,
                                             cap=None)) as long_sock:
        with contextlib.ExitStack() as stack:
            # One socket per queued request, each on the path its body
            # belongs to: /score is a different route, and connect_generate
            # only frames /generate.
            queued = [stack.enter_context(contextlib.closing(
                connect_generate(port, body, timeout_s, cap=None,
                                 path=path)))
                for path, body in queued_paths]
            wait_counter(port, before, "requests", MIXED_QUEUE_DEPTH + 1,
                         probe_timeout)
            deficit_samples = 0
            max_deficit = 0
            peak_active = 0
            peak_queue = 0
            samples = 0
            with contextlib.closing(socket.create_connection(
                    ("127.0.0.1", port), timeout=probe_timeout)) as stats_sock:
                while True:
                    stats = bench.json_get_reused(stats_sock, "/stats")
                    samples += 1
                    deficit = reconciliation_deficit(stats)
                    if deficit > 0:
                        deficit_samples += 1
                        max_deficit = max(max_deficit, deficit)
                    peak_active = max(peak_active, stats["active"])
                    peak_queue = max(peak_queue, stats["queue_depth"])
                    # The window closes once nothing is queued: what is left is
                    # the long stream draining on its own.
                    if stats["queue_depth"] == 0:
                        break
                    time.sleep(LIVE_SNAPSHOT_INTERVAL_S)
            replies = [read_socket(sock) for sock in queued]
            long_bytes = read_socket(long_sock)
    after = read_stats(port, probe_timeout)
    return {"long": long_bytes, "replies": replies,
            "bodies": [body for _, body in queued_paths],
            "deficit_samples": deficit_samples, "max_deficit": max_deficit,
            "peak_active": peak_active, "peak_queue": peak_queue,
            "samples": samples, "before": before, "after": after}


def evaluate_mixed_traffic(probe: dict) -> tuple[dict, bool]:
    """Every kind of task mixes without escaping the accounting.

    Token parity is the transports leg's claim; this leg asks only that the
    long stream ran to its budget and that each queued request answered in the
    bucket its kind belongs to.
    """
    long_tokens = sse_tokens(probe["long"])
    statuses = [response_status(reply) for reply in probe["replies"]]
    outcomes = {"plain": 0, "group": 0, "score": 0}
    answered = True
    for body, reply in zip(probe["bodies"], probe["replies"]):
        payload = json_finish_body(reply)
        if b"continuation=" in body:
            outcomes["score"] += 1
            answered = answered and not any(
                result.get("cancelled")
                for result in (payload.get("results") or [payload]))
        elif b"temperature=1" in body:
            outcomes["group"] += 1
            results = payload.get("results") or []
            answered = (answered and len(results) == MIXED_GROUP
                        and all(result.get("finish_reason") == "max_tokens"
                                for result in results))
        else:
            outcomes["plain"] += 1
            answered = answered and payload.get("finish_reason") == "max_tokens"
    # One bucket per request kind: the long stream and every plain generation
    # are `generations`, the group request is one more (a batch is one task),
    # each /score is one `scores`, and `completed` counts generations only.
    generations = 1 + outcomes["plain"] + outcomes["group"]
    expected = {"requests": len(probe["replies"]) + 1,
                "generations": generations,
                "scores": outcomes["score"],
                "completed": generations,
                "cancelled": 0, "failed": 0,
                "score_completed": outcomes["score"]}
    deltas, deltas_passed = stats_deltas(probe["before"], probe["after"],
                                         expected)
    long_ok = (len(long_tokens) == MIXED_LONG_MAX_NEW_TOKENS
               and sse_finish(probe["long"]) == "max_tokens")
    passed = (probe["deficit_samples"] == 0
              and all(status == 200 for status in statuses)
              and answered and long_ok and deltas_passed)
    return {
        "status": "pass" if passed else "fail",
        "queued_kinds": outcomes,
        "samples": probe["samples"],
        # Zero tolerance here, as in live_snapshot: the identity must hold
        # across a handoff between the two executors, not only inside one.
        "deficit_samples": probe["deficit_samples"],
        "max_deficit": probe["max_deficit"],
        "peak_active": probe["peak_active"],
        "peak_queue": probe["peak_queue"],
        "long_tokens": len(long_tokens),
        "long_finish": sse_finish(probe["long"]),
        "statuses": statuses,
        "stats": {"status": "pass" if deltas_passed else "fail", **deltas},
    }, passed


def evaluate_chat_tokens(chat, vocab: int) -> tuple[dict, bool]:
    """The chat turn delimiters /model reports must address the vocab.

    A token-ID client sends ids, so a marker outside `[0, vocab)` would make
    every rendered chat request fail validation. -1 is the stated "this model
    has no chat surface", which is only meaningful as a pair.
    """
    result = {"im_start_token": None, "im_end_token": None}
    if not isinstance(chat, dict):
        result.update(status="fail", error="missing /model chat block")
        return result, False
    start = chat.get("im_start_token")
    end = chat.get("im_end_token")
    result["im_start_token"] = start
    result["im_end_token"] = end
    absent = start == -1 and end == -1
    # Sentinels are both-or-neither, and real ids address the vocab and differ
    # (a renderer cannot emit and stop on the same token).
    present = (all(isinstance(token, int) and 0 <= token < vocab
                   for token in (start, end)) and start != end)
    passed = bool(absent or present)
    result["status"] = "pass" if passed else "fail"
    return result, passed


def evaluate_server_identity(model_info: dict,
                             server_build: dict) -> tuple[dict, bool]:
    """The running server reports the build the gate measured.

    The gate already attests the binary file itself; this pins that the process
    answering HTTP is that binary rather than something else on the port.
    """
    build = model_info.get("build")
    result = {"commit": None, "dirty": None}
    if not isinstance(build, dict):
        result.update(status="fail", error="missing /model build block")
        return result, False
    result["commit"] = build.get("commit")
    result["dirty"] = build.get("dirty")
    passed = (result["commit"] == server_build.get("build_commit")
              and result["dirty"] == server_build.get("build_dirty"))
    result["status"] = "pass" if passed else "fail"
    return result, passed


# A prompt extension that reuses a stored prefix; the suffix keeps the greedy
# stream decidable by a second CLI reference (`--tokens-out` on the full prompt).
PREFIX_EXTRA_TOKENS = 32


def prefix_prompt(tokens: list[int], suffix_start: int | None = None
                  ) -> list[int]:
    """The parity prompt plus a suffix, so the stored prompt is its prefix.

    The suffix starts past the parity range so it shares no block with it under
    a chunked prefill, which is where a broken prefix adoption would show.
    `suffix_start` lets a second leg extend the same prompt with a different
    tail: two adoptions of one stored prefix must not share the entry their
    first store writes back.
    """
    start = max(tokens) + 1 if suffix_start is None else suffix_start
    return tokens + bench.range_prompt_tokens(start, PREFIX_EXTRA_TOKENS)


def prefix_hit_stats(prompt: list[int], stats_before: dict, stats_after: dict
                     ) -> tuple[int, dict, bool]:
    """The cache window one prefix adoption must produce, whatever its route.

    The stored prompt is reused whole and the request's suffix is forwarded, so
    every prefix leg expects the same four counters.
    """
    reused_tokens = len(prompt) - PREFIX_EXTRA_TOKENS
    stats, passed = stats_record(
        stats_before, stats_after,
        {"prefill_cache_prefix_hits": 1, "prefill_cache_hits": 1,
         "prefill_cache_misses": 0,
         "prefill_cache_reused_tokens": reused_tokens})
    return reused_tokens, stats, passed


def evaluate_prefix_hit(result: GenerateSummary, reference: list[int],
                        prompt: list[int],
                        stats_before: dict, stats_after: dict) -> tuple[dict, bool]:
    """Assert one prefix reuse: cache counters, prompt accounting, and stream.

    The stream must equal the CLI reference over the same extended prompt, so
    the adopted prefix has to hold the model state an independent prefill would
    have produced. A mismatch here is broken prefix adoption, not a tolerance
    question. The response's own prompt accounting is checked too, against the
    reuse the cache reported -- see `reuse_covered`.
    """
    reused_tokens, stats, stats_passed = prefix_hit_stats(
        prompt, stats_before, stats_after)
    # The response's accounting must describe the same reuse the cache did, so
    # it is compared with the counter the run actually reported: a disagreement
    # between the two stays a cache-counter failure, and the response is not
    # blamed for it.
    reuse_ok = bench.reuse_covered(result.prompt_n, result.cache_n,
                                   len(prompt),
                                   stats.get("prefill_cache_reused_tokens_delta"))
    passed = stats_passed and reuse_ok and result.tokens == reference
    return {
        "status": "pass" if passed else "fail",
        "prompt_tokens": len(prompt),
        "reused_tokens": reused_tokens,
        "tokens": result.tokens,
        "expected_tokens": reference,
        "matched_prefix": bench.matched_prefix(result.tokens, reference),
        "prompt_n": result.prompt_n,
        "cache_n": result.cache_n,
        "reuse_covered": reuse_ok,
        "stats": stats,
    }, passed


# One continuation keeps the probe cheap: four tokens already exercise the
# scorer's teacher forcing over the adopted state.
SCORE_PREFIX_CONTINUATION = (1, 2, 3, 4)


def evaluate_score_prefix_hit(run: ScoreRun, reference: list[float],
                              prompt: list[int], stats_before: dict,
                              stats_after: dict) -> tuple[dict, bool]:
    """A `/score` on an extended prompt adopts the stored prefix.

    The same two halves the `/generate` prefix leg checks, on the scoring
    route: the cache counters must show one prefix hit reusing exactly the
    stored prompt, and the logprobs must equal the CLI's independent prefill of
    the extended prompt -- scoring from an adopted prefix has to produce the
    logits an independent prefill would, or every continuation scored through
    the cache is priced against the wrong distribution.
    """
    reused_tokens, stats, stats_passed = prefix_hit_stats(
        prompt, stats_before, stats_after)
    scores, scores_passed = evaluate_scores(run.logprobs[0], reference)
    counters = score_counters(run, len(prompt),
                              stats.get("prefill_cache_reused_tokens_delta"))
    passed = stats_passed and scores_passed and counters["status"] == "pass"
    return {
        "status": "pass" if passed else "fail",
        "prompt_tokens": len(prompt),
        "reused_tokens": reused_tokens,
        "scores": scores,
        "counters": counters,
        "stats": stats,
    }, passed


def server_generation(port: int, tokens_csv: str, max_new_tokens: int,
                      timeout_s: float, stop: str | None = None, eos: int = -1,
                      stream: bool = False, speculative: bool = False,
                      temperature: float = 0.0, sampling: dict | None = None,
                      extra: str = "") -> GenerateSummary:
    body = bench.generate_body(
        tokens_csv, max_new_tokens, 1, eos=eos, stop=stop, stream=stream,
        speculative=speculative, temperature=temperature,
        sampling=sampling).encode()
    if extra:
        body += f"&{extra}".encode()
    if stream:
        result = bench.instinct_stream(
            f"http://127.0.0.1:{port}/generate", timeout_s, body)
        return GenerateSummary(
            result.tokens, result.finish_reason,
            decode_steps=result.timings.get("decode_steps"),
            speculative_drafts=result.speculative_drafts,
            speculative_accepted=result.speculative_accepted,
            prompt_n=result.timings.get("prompt_n"),
            cache_n=result.timings.get("cache_n"))
    _, payload = bench.http_json(
        f"http://127.0.0.1:{port}/generate", timeout_s, body)
    timings = payload.get("timings") or {}
    return GenerateSummary(
        payload["tokens"], payload["finish_reason"],
        decode_steps=timings.get("decode_steps"),
        speculative_drafts=payload.get("speculative_drafts"),
        speculative_accepted=payload.get("speculative_accepted"),
        prompt_n=timings.get("prompt_n"), cache_n=timings.get("cache_n"))


# (readout key, use_stop, use_eos, expected finish reason). The last greedy
# prefix token is both the stop and EOS target, so every stream is exactly the
# prefix; when a token is both, EOS wins.
TERMINATION_CASES = (("stop", True, False, "stop"),
                     ("eos", False, True, "eos"),
                     ("stop-eos", True, True, "eos"))
# Every termination path must agree: JSON, SSE, and their MTP variants.
TERMINATION_TRANSPORTS = TRANSPORTS


def termination_requests(port: int, tokens_csv: str, timeout_s: float,
                         prefix: list[int], vocab: int
                         ) -> dict[str, GenerateSummary]:
    target = prefix[-1]
    # The stop list carries a second token that never appears in the prefix, so
    # a parser that drops list elements cannot stop at the target.
    sentinel = next(token for token in range(vocab) if token not in prefix)
    results = {}
    for transport, stream, speculative in TERMINATION_TRANSPORTS:
        for case, use_stop, use_eos, _ in TERMINATION_CASES:
            results[f"{transport}/{case}"] = server_generation(
                port, tokens_csv, len(prefix), timeout_s,
                stop=f"{sentinel},{target}" if use_stop else None,
                eos=target if use_eos else -1,
                stream=stream, speculative=speculative)
    return results


def evaluate_termination(results: dict[str, GenerateSummary],
                         expected_tokens: list[int], prompt_tokens: int,
                         reused: int) -> tuple[dict, bool]:
    cases = {}
    passed = True
    for transport, _, speculative in TERMINATION_TRANSPORTS:
        for case, _, _, expected_finish in TERMINATION_CASES:
            key = f"{transport}/{case}"
            result = results[key]
            steps_ok = bench.steps_covered(result.decode_steps, result.tokens,
                                     result.speculative_drafts, speculative)
            # These probes replay the parity prompt; a response that reported
            # no prompt work at all would describe an engine that ran none.
            drafts_ok = bench.draft_counters_covered(
                result.speculative_drafts, result.speculative_accepted,
                speculative)
            # Every termination probe replays the parity prompt, which the
            # cache ledger above has already filled: each response must report
            # that reuse exactly, not merely cover the prompt. Without this a
            # response could report a prefill the cache skipped, and the window
            # total below could not tell which of the twelve did.
            reuse_ok = bench.reuse_covered(result.prompt_n, result.cache_n,
                                     prompt_tokens, prompt_tokens)
            case_passed = (result.tokens == expected_tokens
                           and result.finish_reason == expected_finish
                           and steps_ok and drafts_ok and reuse_ok)
            passed = passed and case_passed
            cases[key] = {
                "status": "pass" if case_passed else "fail",
                "tokens": result.tokens,
                "finish_reason": result.finish_reason,
                "expected_finish_reason": expected_finish,
                "prompt_n": result.prompt_n,
                "cache_n": result.cache_n,
                "reuse_covered": reuse_ok,
                "decode_steps": result.decode_steps,
            }
    # The per-case rule says each response reported a hit; this says the
    # ledger agrees that hits are what the window moved. Together they leave no
    # room for twelve responses to agree with each other while disagreeing with
    # the cache.
    window_ok = reuse_window_covered(results.values(), reused)
    return {"status": "pass" if passed and window_ok else "fail",
            "expected_tokens": expected_tokens,
            "window_reused_tokens": reused,
            "window_reuse_covered": window_ok,
            "cases": cases}, passed and window_ok


# Bias dominates any model logit; the repeat penalty then divides the biased
# logit by a million, so the forced token loses the next step only if the
# penalty is applied after the bias (the documented sampler order).
LOGIT_BIAS_FORCE = 1000
PENALTY_REPEAT_BLOCK = 1000000


def logit_processor_probes(forced: int) -> dict[str, str]:
    """The two processor controls as request suffixes, in readout order.

    Named separately from the calls that issue them so a caller measuring a
    cache window can run exactly one probe between its snapshots.
    """
    bias = f"logit_bias={forced}:{LOGIT_BIAS_FORCE}"
    return {"forced_by_bias": bias,
            "blocked_by_penalty": (f"{bias}&penalty_last_n=1"
                                   f"&penalty_repeat={PENALTY_REPEAT_BLOCK}")}


def logit_processor_probe(port: int, tokens_csv: str, timeout_s: float,
                          extra: str) -> GenerateSummary:
    # top_k=1 keeps the sampled path (truncation, softmax, draw) deterministic.
    return server_generation(port, tokens_csv, 2, timeout_s, temperature=1.0,
                             sampling={"top_k": 1}, extra=extra)





def evaluate_logit_processors(results: dict[str, GenerateSummary],
                              forced: int, natural_prefix: list[int],
                              prompt_tokens: int,
                              reused: dict[str, int]) -> tuple[dict, bool]:
    # The natural second token (from the CLI-anchored greedy stream) is the
    # oracle: the bias must override it, the penalty must restore it.
    expected = {
        "forced_by_bias": [forced, forced],
        "blocked_by_penalty": natural_prefix,
    }
    cases = {}
    passed = True
    for name, tokens in expected.items():
        result = results[name]
        reuse_ok = bench.reuse_covered(result.prompt_n, result.cache_n,
                                 prompt_tokens, reused[name])
        case_passed = (result.tokens == tokens
                       and result.finish_reason == "max_tokens" and reuse_ok)
        passed = passed and case_passed
        cases[name] = {
            "status": "pass" if case_passed else "fail",
            "tokens": result.tokens,
            "expected": tokens,
            "finish_reason": result.finish_reason,
            "prompt_n": result.prompt_n,
            "cache_n": result.cache_n,
            "reused_tokens": reused[name],
            "reuse_covered": reuse_ok,
        }
    return {"status": "pass" if passed else "fail",
            "forced_token": forced, "cases": cases}, passed


# A 4K prompt cannot reach decode inside a 1 ms deadline, so both transports
# must report cancellation; the not-expired control must complete normally.
TIMEOUT_PROMPT_TOKENS = 4096
TIMEOUT_MAX_NEW_TOKENS = 8
TIMEOUT_MS = 1
# A deadline that cannot expire inside the probe, clamped to the server's
# advertised `max_timeout_ms`: a server that legitimately caps deadlines lower
# would answer 400 here, and this control would fail for a reason unrelated to
# cancellation.
TIMEOUT_OK_MS = 60000
TIMEOUT_TRANSPORTS = (("nonstream", False), ("stream", True))


def unexpiring_deadline_ms(max_timeout_ms: int) -> int:
    """A deadline that cannot expire inside the probe, under the server's cap.

    A server that legitimately caps deadlines lower would answer 400 above its
    cap, and the control would fail for a reason unrelated to cancellation.
    """
    return min(TIMEOUT_OK_MS, max_timeout_ms)


def deadline_prompt_tokens(context_length: int) -> int:
    """The 4K deadline probes' prompt length, clamped to the model's context."""
    return min(TIMEOUT_PROMPT_TOKENS, context_length - TIMEOUT_MAX_NEW_TOKENS)


def deadline_prompt(context_length: int) -> str:
    """The prompt every expiring-deadline probe is sent, group or single.

    One builder so the group leg really does replay the deadline prompt
    rather than an identical-looking one of its own.
    """
    return bench.token_csv(bench.range_prompt_tokens(
        1, deadline_prompt_tokens(context_length)))


def deadline_probe(port: int, timeout_s: float, prompt: str,
                   stream: bool, speculative: bool = False) -> GenerateSummary:
    """One expiring-deadline probe, on a prompt of its own.

    The prompt is longer than the parity prompt and only partly covered by it,
    so a probe cancelled mid-prefill reports 0 + 0: its response is checked
    with `reuse_accounted`, not full coverage. Issued one at a time so each
    probe can be measured in a `/stats` window of its own. A speculative probe
    reaches the serial driver, the one cancellation path the interleaving
    driver's probes never take.
    """
    # Keep the deadline probes bounded even if the server ignores deadlines.
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    return server_generation(
        port, prompt, TIMEOUT_MAX_NEW_TOKENS, probe_timeout, stream=stream,
        speculative=speculative, extra=f"timeout_ms={TIMEOUT_MS}")


def timeout_control_request(port: int, tokens_csv: str, timeout_s: float,
                            max_timeout_ms: int) -> GenerateSummary:
    """A deadline that cannot expire must not cancel it.

    It replays the cached parity prompt and completes, so its own cache window
    decides what it should report -- see `evaluate_timeout`.
    """
    return server_generation(
        port, tokens_csv, TIMEOUT_MAX_NEW_TOKENS,
        min(timeout_s, PROBE_TIMEOUT_S),
        extra=f"timeout_ms={unexpiring_deadline_ms(max_timeout_ms)}")


def cancelled_within_budget(result: GenerateSummary) -> bool:
    """A deadline probe ended cancelled and short of its token budget."""
    return (result.finish_reason == "cancelled"
            and len(result.tokens) < TIMEOUT_MAX_NEW_TOKENS)


def stats_deltas(stats_before: dict, stats_after: dict,
                 expected: dict[str, int]) -> tuple[dict, bool]:
    deltas = {f"{key}_delta": stats_after[key] - stats_before[key]
              for key in expected}
    passed = all(deltas[f"{key}_delta"] == value
                 for key, value in expected.items())
    return deltas, passed


def stats_record(before: dict, after: dict,
                 expected: dict[str, int]) -> tuple[dict, bool]:
    """The `stats` block every probe readout embeds: deltas plus their verdict."""
    deltas, passed = stats_deltas(before, after, expected)
    return {"status": "pass" if passed else "fail", **deltas}, passed


def evaluate_timeout(deadline: dict[str, GenerateSummary],
                     probe_prompt_tokens: int,
                     deadline_reused: dict[str, int],
                     control: GenerateSummary, control_prompt_tokens: int,
                     control_reused: int,
                     stats_before: dict, stats_after: dict
                     ) -> tuple[dict, bool]:
    """The deadline probes, and the control that must not cancel.

    The expiring probes carry a prompt the cache only partly covers and are
    cancelled mid-prefill, so `0 + 0` is their honest shape -- unless one
    emitted a token before it died, which proves the prompt completed and
    leaves the whole prompt as the only legal account. Anything else is a
    partial count, and each probe's window decides whether a reported hit is
    a hit (`reuse_accounted`). The control replays the cached parity prompt and
    completes, so its own cache window decides what it should report -- the
    same per-response rule the other legs use. Both kinds get their own
    snapshot pair: the probes hit the same cached prefix before they die, so a
    window shared with the control would credit their reuse to it.
    """
    cases = {}
    passed = True
    for name, _ in TIMEOUT_TRANSPORTS:
        result = deadline[name]
        # On this gate the deadline usually fires before decode, so the token
        # list is empty; require cancellation and fewer than the full budget.
        accounted = bench.reuse_accounted(
            result.prompt_n, result.cache_n, probe_prompt_tokens,
            deadline_reused[name], emitted=bool(result.tokens))
        case_passed = (cancelled_within_budget(result) and accounted)
        passed = passed and case_passed
        cases[name] = {
            "status": "pass" if case_passed else "fail",
            "tokens": result.tokens,
            "finish_reason": result.finish_reason,
            "prompt_n": result.prompt_n,
            "cache_n": result.cache_n,
            "reused_tokens": deadline_reused[name],
            "reuse_accounted": accounted,
        }
    control_reuse_ok = bench.reuse_covered(
        control.prompt_n, control.cache_n, control_prompt_tokens,
        control_reused)
    control_passed = (control.finish_reason == "max_tokens"
                      and len(control.tokens) == TIMEOUT_MAX_NEW_TOKENS
                      and control_reuse_ok)
    passed = passed and control_passed
    cases["not_expired"] = {
        "status": "pass" if control_passed else "fail",
        "tokens": control.tokens,
        "finish_reason": control.finish_reason,
        "prompt_n": control.prompt_n,
        "cache_n": control.cache_n,
        "reused_tokens": control_reused,
        "reuse_covered": control_reuse_ok,
    }
    # The probes run after the cache snapshot; their telemetry must land in
    # /stats rather than being silently dropped.
    expected_stats = {"cancelled": len(TIMEOUT_TRANSPORTS),
                      "generations": len(TIMEOUT_TRANSPORTS) + 1,
                      "completed": 1}
    stats, stats_passed = stats_record(stats_before, stats_after, expected_stats)
    passed = passed and stats_passed
    stats["expected_generations"] = expected_stats["generations"]
    return {
        "status": "pass" if passed else "fail",
        "cases": cases,
        "stats": stats,
    }, passed


SCORE_TIMEOUT_CONTINUATION = (1, 2)
# Both /score deadline probes are single requests, so the telemetry window
# holds exactly this many tasks.
SCORE_TIMEOUT_REQUESTS = 2


def score_timeout_request(port: int, tokens_csv: str, timeout_s: float,
                          timeout_ms: int) -> dict:
    """One /score on the cached parity prompt with the given deadline.

    The deadline is the only difference between the pair: the expiring one
    may cancel mid-prefill (0 + 0) or during scoring (the whole prompt,
    adopted from the cache), and both shapes are checked with
    `reuse_accounted`; the unexpiring one completes and is checked with
    `reuse_covered`.
    """
    return score_request(
        port, tokens_csv, [bench.token_csv(SCORE_TIMEOUT_CONTINUATION)],
        min(timeout_s, PROBE_TIMEOUT_S), timeout_ms=timeout_ms)


def evaluate_score_timeout(cancelled: dict, prompt_tokens: int,
                           cancelled_reused: int, control: dict,
                           control_reused: int,
                           stats_before: dict, stats_after: dict
                           ) -> tuple[dict, bool]:
    cancelled_logprobs = cancelled.get("logprobs") or []
    control_logprobs = control.get("logprobs") or []
    cancelled_timings = cancelled.get("timings") or {}
    control_timings = control.get("timings") or {}
    # A cancelled score may have adopted the whole prompt from the cache
    # before its deadline fired, so its own window decides whether a reported
    # hit is a hit. A prompt cancelled mid-prefill reports 0 + 0 and has no
    # cache share to compare -- unless a logprob already came back, which
    # proves the prompt completed.
    cancelled_accounted = timings_accounted(cancelled_timings, prompt_tokens,
                                            cancelled_reused,
                                            emitted=bool(cancelled_logprobs))
    cancelled_ok = (
        cancelled.get("cancelled") is True
        and "logprobs" in cancelled
        and len(cancelled_logprobs) < len(SCORE_TIMEOUT_CONTINUATION)
        and cancelled_timings.get("scored_n") == len(cancelled_logprobs)
        and cancelled_accounted)
    # The control completes, so its prompt work is the whole prompt, and the
    # cache's share must be the reuse its own lookup moved.
    control_reuse_ok = bench.reuse_covered(
        control_timings.get("prompt_n"), control_timings.get("cache_n"),
        prompt_tokens, control_reused)
    control_ok = (
        control.get("cancelled") is False
        and "logprobs" in control
        and len(control_logprobs) == len(SCORE_TIMEOUT_CONTINUATION)
        and control_timings.get("scored_n") == len(control_logprobs)
        and control_reuse_ok)
    expected_stats = {"score_cancelled": 1,
                      "scores": SCORE_TIMEOUT_REQUESTS,
                      "score_completed": SCORE_TIMEOUT_REQUESTS - 1}
    stats, stats_passed = stats_record(stats_before, stats_after, expected_stats)
    passed = cancelled_ok and control_ok and stats_passed
    return {
        "status": "pass" if passed else "fail",
        "cases": {
            "cancelled": {
                "status": "pass" if cancelled_ok else "fail",
                "cancelled": cancelled.get("cancelled"),
                "logprobs": cancelled_logprobs,
                "scored_n": cancelled_timings.get("scored_n"),
                "prompt_n": cancelled_timings.get("prompt_n"),
                "cache_n": cancelled_timings.get("cache_n"),
                "reused_tokens": cancelled_reused,
                "reuse_accounted": cancelled_accounted,
            },
            "not_expired": {
                "status": "pass" if control_ok else "fail",
                "cancelled": control.get("cancelled"),
                "logprobs": control_logprobs,
                "scored_n": control_timings.get("scored_n"),
                "prompt_n": control_timings.get("prompt_n"),
                "cache_n": control_timings.get("cache_n"),
                "reused_tokens": control_reused,
                "reuse_covered": control_reuse_ok,
            },
        },
        "stats": stats,
    }, passed


DISCONNECT_MAX_NEW_TOKENS = 200


# A group's samples are separate sequences, so a stop token ends only the
# samples that emit it: the others run to the budget. The n=1 termination leg
# cannot see that -- it has one stream to cut.
GROUP_TERMINATION_N = 2
GROUP_TERMINATION_TEMPERATURE = 1.0
GROUP_TERMINATION_RECIPE = {"n": GROUP_TERMINATION_N,
                            "temperature": GROUP_TERMINATION_TEMPERATURE,
                            "seed": 0}


def group_termination_reference(port: int, tokens_csv: str,
                                max_new_tokens: int, timeout_s: float
                                ) -> GroupSample:
    """The group without `stop`, when the suite configured no samples leg.

    `server_samples` checks the sample count and the budget, so the streams
    this returns are the same shape the stop run must produce.
    """
    return server_samples(port, tokens_csv, max_new_tokens,
                          GROUP_TERMINATION_RECIPE, timeout_s)


def group_termination_request(port: int, tokens_csv: str, max_new_tokens: int,
                              target: int, timeout_s: float,
                              recipe: dict | None = None) -> dict:
    """The group stopped on a token only one sample emits.

    `recipe` is the sampling recipe the reference streams were drawn with; the
    stop is post-sampling, so the stopped run must use the same one or its
    streams would not be comparable. A generation, so it gets the request
    budget like every other generation probe: `PROBE_TIMEOUT_S` bounds the
    probes that must fail fast, not work that is supposed to run.
    """
    recipe = GROUP_TERMINATION_RECIPE if recipe is None else recipe
    body = bench.generate_body(
        tokens_csv, max_new_tokens, recipe["n"], eos=-1, stop=str(target),
        temperature=recipe["temperature"], seed=recipe["seed"],
        sampling=recipe).encode()
    _, payload = bench.http_json(
        f"http://127.0.0.1:{port}/generate", timeout_s, body)
    return payload


def group_termination_target(reference: list[list[int]]) -> int:
    """The first token of sample 0 that no other sample emits.

    A token every sample emits would cut the group at the same place whether
    the stop is per sample or per request; only a divergent one makes the
    stopped run discriminate.
    """
    target = next((token for token in reference[0][1:]
                   if all(token not in stream for stream in reference[1:])),
                  None)
    if target is None:
        # Without a divergent token the leg cannot tell a per-sample stop from
        # a group-wide one; refusing is honest, and a sampling recipe that
        # always produces identical samples is not one this gate can use.
        bench.fail("group termination needs a token emitted by exactly one "
                   "sample; the draws are identical across samples",
                   bench.EXIT_PARTIAL)
    return target


def evaluate_group_termination(reference: list[list[int]], stopped: dict,
                               target: int, prompt_tokens: int, reused: int,
                               stats_before: dict, stats_after: dict
                               ) -> tuple[dict, bool]:
    """Only the samples that emitted the stop token end there.

    The reference streams decide what each sample was going to emit, so the
    stop run is checked sample by sample: the stream must end on the target
    (inclusive) with `finish_reason: stop`, or run to the budget with
    `max_tokens`. The request-level sums follow the streams, not the budget --
    a response that reported `n * max_new_tokens` here would price work the
    group never did.
    """
    stopped_results = stopped.get("results") or []
    timings = stopped.get("timings") or {}
    cases = []
    passed = True
    for index, result in enumerate(stopped_results):
        reference_stream = reference[index]
        has_target = target in reference_stream
        cut = reference_stream.index(target) + 1 if has_target \
            else len(reference_stream)
        expected = reference_stream[:cut]
        expected_finish = "stop" if has_target else "max_tokens"
        actual = result.get("tokens") or []
        case_passed = (actual == expected
                       and result.get("finish_reason") == expected_finish)
        passed = passed and case_passed
        cases.append({"index": index,
                      "status": "pass" if case_passed else "fail",
                      "tokens": actual, "expected_tokens": expected,
                      "finish_reason": result.get("finish_reason"),
                      "expected_finish": expected_finish})
    counters, expected_steps = group_counters(
        [case["tokens"] for case in cases])
    sums_matched = (timings.get("predicted_n") == counters
                    and timings.get("decode_steps") == expected_steps)
    # A completed group: the prompt is accounted once, and the reuse is what
    # this request's own lookup moved -- the same rule the samples leg uses.
    reuse_ok = bench.reuse_covered(timings.get("prompt_n"),
                                   timings.get("cache_n"), prompt_tokens,
                                   reused)
    timings_passed = sums_matched and reuse_ok
    passed = passed and timings_passed
    # The stop cut exactly the sample that emitted it: the per-case checks
    # above already force that shape, so this count is the readout's summary
    # of it, not a second verdict.
    stopped_samples = sum(1 for case in cases
                          if case["finish_reason"] == "stop")
    stats, stats_passed = stats_record(
        stats_before, stats_after,
        {"requests": 1, "generations": 1, "completed": 1})
    passed = passed and stats_passed
    return {
        "status": "pass" if passed else "fail",
        "target": target,
        "stopped_samples": stopped_samples,
        "cases": cases,
        "timings": {
            "status": "pass" if timings_passed else "fail",
            "prompt_n": timings.get("prompt_n"),
            "cache_n": timings.get("cache_n"),
            "reused_tokens": reused,
            "reuse_covered": reuse_ok,
            "predicted_n": timings.get("predicted_n"),
            "decode_steps": timings.get("decode_steps"),
        },
        "stats": stats,
    }, passed


# A group that dies at a deadline: the request contract says the samples that
# never ran are still reported (as empty cancelled results), so `results` keeps
# its length and the request-level sums stay those of the samples that ran.
GROUP_TIMEOUT_N = 2


def group_timeout_request(port: int, prompt: str, timeout_s: float) -> dict:
    """A `n>1` generation on the 4K deadline prompt, cancelled by its deadline.

    The group shares one sample slot, so the deadline fires before the second
    sample can even be cloned: the response must still describe two samples.
    `timings` is request-level, so its sums are over the samples that ran. The
    budget is the deadline legs' own, so the same deadline kills it the same
    way.
    """
    body = bench.generate_body(
        prompt, TIMEOUT_MAX_NEW_TOKENS, GROUP_TIMEOUT_N, eos=-1,
        temperature=1.0, seed=0, timeout_ms=TIMEOUT_MS).encode()
    _, payload = bench.http_json(
        f"http://127.0.0.1:{port}/generate", min(timeout_s, PROBE_TIMEOUT_S),
        body)
    return payload


def group_counters(streams: list[list[int]]) -> tuple[int, int]:
    """A group's generated tokens and decode steps, summed over its samples.

    The last token of a sample ends its stream from the previous step's
    logits, so a sample that returned L tokens ran L - 1 steps. A sample that
    never ran contributes neither. Completed and cancelled groups obey the same
    arithmetic; only their finish reasons differ.
    """
    return (sum(len(stream) for stream in streams),
            sum(max(len(stream) - 1, 0) for stream in streams))


def timings_accounted(timings: dict, prompt_tokens: int, reused: int,
                      emitted: bool) -> bool:
    """`bench.reuse_accounted` for a response's request-level `timings`.

    A cancelled response may report `0 + 0`; one that reports its whole prompt
    must also report the reuse its own window moved. `emitted` rules out the
    `0 + 0` shape for a response that produced output before it died.
    """
    return bench.reuse_accounted(timings.get("prompt_n"), timings.get("cache_n"),
                                 prompt_tokens, reused, emitted)


def evaluate_group_timeout(probe: dict, probe_prompt_tokens: int, reused: int,
                           stats_before: dict, stats_after: dict
                           ) -> tuple[dict, bool]:
    """A cancelled group keeps its shape, and its sums cover what ran.

    The rule lives in docs/design/16-serving-session.md (`n>1` timings); this
    is its gate.
    """
    raw = probe.get("results")
    results = raw if isinstance(raw, list) else []
    timings = probe.get("timings") or {}
    streams = [result.get("tokens") or [] for result in results]
    # One result per sample is the request's shape, and every one of them was
    # cancelled: the sample that died and the ones after it that never ran.
    shape_ok = (len(results) == GROUP_TIMEOUT_N and all(
        result.get("finish_reason") == "cancelled" for result in results))
    # A sample stops inside the budget, and at least one never started -- the
    # empty result the padding exists for. A group that ran its samples to the
    # budget was not cancelled at all.
    short = (all(len(stream) <= TIMEOUT_MAX_NEW_TOKENS for stream in streams)
             and any(not stream for stream in streams))
    shape_passed = shape_ok and short
    # The prompt is the deadline leg's own 4K prompt, only partly covered by
    # the cached parity prompt: a cancel mid-prefill reports 0 + 0, and a
    # report that claims a whole prompt must match this window's reuse. A
    # sample that emitted a token proves the prompt completed.
    accounted = timings_accounted(timings, probe_prompt_tokens, reused,
                                  emitted=any(streams))
    counters, expected_steps = group_counters(streams)
    sums_matched = (timings.get("predicted_n") == counters
                    and timings.get("decode_steps") == expected_steps)
    timings_passed = accounted and sums_matched
    stats, stats_passed = stats_record(
        stats_before, stats_after,
        {"cancelled": 1, "generations": 1, "completed": 0})
    # A group is one task: it lands in `cancelled` once, not once per sample.
    passed = shape_passed and timings_passed and stats_passed
    return {
        "status": "pass" if passed else "fail",
        "cases": {
            "shape": {
                "status": "pass" if shape_passed else "fail",
                "results": len(results),
                "expected_results": GROUP_TIMEOUT_N,
                "finish_reasons": [result.get("finish_reason")
                                   for result in results],
                "sample_tokens": [len(stream) for stream in streams],
                "short_of_budget": short,
            },
            "timings": {
                "status": "pass" if timings_passed else "fail",
                "prompt_n": timings.get("prompt_n"),
                "cache_n": timings.get("cache_n"),
                "reused_tokens": reused,
                "reuse_accounted": accounted,
                "predicted_n": timings.get("predicted_n"),
                "decode_steps": timings.get("decode_steps"),
                "sums_covered": sums_matched,
            },
        },
        "stats": stats,
    }, passed


def evaluate_speculative_timeout(
        deadline: dict[str, GenerateSummary], prompt_tokens: int,
        reused: dict[str, int], stats_before: dict,
        stats_after: dict) -> tuple[dict, bool]:
    """Cancelled speculative generations still owe their counters.

    Every response asked for speculative=1 carries the two flat draft
    counters, cancellation included; a client that cannot tell a cancelled MTP
    request from a plain one has nothing to attribute it to. The deadline
    fires during the 4K prompt's prefill, so no attempt ran: both counters and
    `decode_steps` are zero, the cancelled prompt reports 0 + 0
    (`reuse_accounted`, which an emitted token would rule out), and the task
    is still attributed to `speculative_generations`. Both transports are
    probed because JSON and SSE serialize the result through different code.
    """
    cases = {}
    passed = True
    for name, _ in TIMEOUT_TRANSPORTS:
        result = deadline[name]
        accounted = bench.reuse_accounted(
            result.prompt_n, result.cache_n, prompt_tokens, reused[name],
            emitted=bool(result.tokens))
        counters_ok = bench.draft_counters_covered(
            result.speculative_drafts, result.speculative_accepted, True,
            attempts_expected=False)
        steps_ok = bench.steps_covered(result.decode_steps, result.tokens,
                                 result.speculative_drafts, speculative=True)
        case_passed = (cancelled_within_budget(result) and accounted
                       and counters_ok and steps_ok)
        passed = passed and case_passed
        cases[name] = {
            "status": "pass" if case_passed else "fail",
            "tokens": result.tokens,
            "finish_reason": result.finish_reason,
            "speculative_drafts": result.speculative_drafts,
            "speculative_accepted": result.speculative_accepted,
            "decode_steps": result.decode_steps,
            "decode_steps_covered": steps_ok,
            "prompt_n": result.prompt_n,
            "cache_n": result.cache_n,
            "reused_tokens": reused[name],
            "reuse_accounted": accounted,
        }
    stats, stats_passed = stats_record(
        stats_before, stats_after,
        {"cancelled": len(TIMEOUT_TRANSPORTS),
         "generations": len(TIMEOUT_TRANSPORTS), "completed": 0,
         "speculative_generations": len(TIMEOUT_TRANSPORTS),
         "speculative_drafts": 0, "speculative_accepted": 0})
    passed = passed and stats_passed
    return {
        "status": "pass" if passed else "fail",
        "cases": cases,
        "stats": stats,
    }, passed


def request_head(path: str, length: int, expect: str | None = None,
                 keep_alive: bool = False, version: str = "HTTP/1.1",
                 connection: str | None = None,
                 omit_connection: bool = False) -> bytes:
    """The POST header block for a `length`-byte body on `path`.

    `version`, `connection` and `omit_connection` exist for the version-policy
    probe, which sends the same queued request under HTTP/1.0 and with no
    Connection header at all. The defaults are what every other probe sends.
    """
    head = (f"POST {path} {version}\r\n".encode() +
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/x-www-form-urlencoded\r\n"
            b"Content-Length: " + str(length).encode() + b"\r\n")
    if expect is not None:
        head += b"Expect: " + expect.encode() + b"\r\n"
    if omit_connection:
        return head + b"\r\n"
    if connection is not None:
        return head + b"Connection: " + connection.encode() + b"\r\n\r\n"
    return head + (b"Connection: keep-alive\r\n\r\n" if keep_alive
                   else b"Connection: close\r\n\r\n")


def connect_generate(port: int, body: bytes, timeout_s: float,
                     cap: float | None = PROBE_TIMEOUT_S,
                     declared_length: int | None = None,
                     expect: str | None = None,
                     path: str = "/generate") -> socket.socket:
    """Send a raw /generate request and return the connection for reading.

    A raw socket is needed for the abort paths: http_sse can neither half-close
    nor leave a queued request behind. `cap` bounds a probe that must fail
    fast; a long, expected generation passes None to use `timeout_s` as-is.
    `declared_length` overrides Content-Length, so a body-limit probe can
    declare an oversized body and send none of it. `expect` sets the Expect
    header, so an interim-response probe can wait before sending the body.
    """
    length = len(body) if declared_length is None else declared_length
    timeout = timeout_s if cap is None else min(timeout_s, cap)
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    # Two sends: a body near the cap would otherwise be copied whole once more.
    sock.sendall(request_head(path, length, expect))
    if body:
        sock.sendall(body)
    return sock


def response_status(received: bytes) -> int | None:
    """The numeric status from a raw response's status line."""
    parts = received.split(b"\r\n", 1)[0].split(b" ")
    return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None


def conclusion(received: bytes) -> dict:
    """How a non-stream generation ended: status plus finish reason."""
    return {"status": response_status(received),
            "finish_reason": json_finish(received)}


def completed(reply: dict) -> bool:
    """A generation that ran to its token budget: the server answered 200 and
    the executor finished it rather than cancelling it."""
    return reply["status"] == 200 and reply["finish_reason"] == "max_tokens"


def read_frame(sock: socket.socket,
               buffer: bytearray) -> tuple[dict, bytes | None]:
    """One response from `buffer`, refilled from `sock`, plus what follows it.

    The buffer is the point: a pipelined connection hands back several
    responses' bytes in one read, and `Content-Length` is what says where the
    next one starts. A head without it returns no body rather than reading to
    EOF, because the close that would delimit it never comes on a keep-alive
    connection. The status and framing facts come back with the body, parsed
    from the same head once.
    """
    while b"\r\n\r\n" not in buffer:
        chunk = sock.recv(65536)
        if not chunk:
            raise ConnectionError("connection closed before a response head")
        buffer += chunk
    head, _, rest = buffer.partition(b"\r\n\r\n")
    headers = http.client.parse_headers(io.BytesIO(head.partition(b"\r\n")[2]))
    try:
        length = int(headers["Content-Length"])
    except (KeyError, ValueError):
        length = None
    facts = {"status": response_status(head), "content_length": length,
             "connection": headers.get("Connection")}
    if length is None:
        return facts, None
    while len(rest) < length:
        chunk = sock.recv(65536)
        if not chunk:
            raise ConnectionError("connection closed inside a response body")
        rest += chunk
    buffer[:] = rest[length:]
    return facts, bytes(rest[:length])


def read_socket(sock: socket.socket, until: bytes | None = None) -> bytes:
    """Read until EOF, or until `until` appears in the accumulated bytes."""
    received = b""
    while until is None or until not in received:
        chunk = sock.recv(4096)
        if not chunk:
            break
        received += chunk
    return received


def read_http_reply(sock: socket.socket) -> tuple[int | None, str]:
    """One raw reply: its status and leading body.

    Unlike `read_socket`, a stalled read is not a transport error by itself:
    the reply may already be complete, and the caller is often probing whether
    the connection closed. A timeout is reported as "not closed" with whatever
    arrived, so the diagnosis keeps the status line and body it did get.
    """
    received = b""
    try:
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
    except socket.timeout:
        return None, ("connection not closed after: "
                      + response_text(response_body(received)))
    return response_status(received), response_text(response_body(received))


def sse_finish_event(received: bytes) -> dict:
    """The last SSE event that reports a finish reason, with its `timings`.

    A stream's terminal event carries the request's finish reason and prompt
    account together, so a leg that reads a cancelled stream can check both
    without parsing the frame twice.
    """
    finishing = [event for event in sse_events(received)
                 if "finish_reason" in event]
    return finishing[-1] if finishing else {}


def sse_finish(received: bytes) -> str | None:
    """Finish reason from the last SSE event that reports one."""
    return sse_finish_event(received).get("finish_reason")


def json_finish_body(received: bytes) -> dict:
    start = received.find(b"{")
    if start < 0:
        return {}
    return bench.parse_json_body(received[start:], "generate response")


def json_finish(received: bytes) -> str | None:
    return json_finish_body(received).get("finish_reason")


def generation_reply(received: bytes) -> dict:
    """A non-stream generation's conclusion plus its token stream."""
    return {**conclusion(received),
            "tokens": json_finish_body(received).get("tokens") or []}


def disconnect_probe(port: int, tokens_csv: str, timeout_s: float) -> dict:
    """Half-close a streaming generation and read the cancelled response.

    After the first event the write half is shut down while the read half
    stays open, so the server can only notice through peer_gone (not through
    a failed write). `saw_token` proves the prompt completed -- a token event
    is written only from the decode branch -- and the terminal event still
    carries the request's prompt account, which is what `evaluate_disconnect`
    holds to the cache.
    """
    body = bench.parity_generate_body(tokens_csv, DISCONNECT_MAX_NEW_TOKENS,
                                      stream=True)
    with contextlib.closing(connect_generate(port, body, timeout_s)) as sock:
        received = read_socket(sock, until=b"data:")
        sock.shutdown(socket.SHUT_WR)
        received += read_socket(sock)
    finish = sse_finish_event(received)
    saw_token = bool(sse_tokens(received))
    return {"saw_token": saw_token, "finish_reason": finish.get("finish_reason"),
            "timings": finish.get("timings") or {}}


# A long enough non-stream generation that the FIFO head is still running while
# a probe queues work behind it (an abandoned task, the rejection fill).
ABANDON_BLOCKER_TOKENS = 64
# The rejection leg's heads must outlive the whole fill. At concurrency 1 the
# single head only has to survive one queue; with N heads one that finishes
# mid-fill would drop the executor's active count below the cap.
REJECTION_HEAD_MAX_NEW_TOKENS = 192
# A queued body only has to be admitted, not decoded: it proves a drain or a
# full queue by occupying a slot, so every queued request stays this short.
QUEUED_TOKENS = 4
# The interleaving leg: a long prompt admitted first, a short one beside it.
INTERLEAVE_LONG_TOKENS = 256
INTERLEAVE_SHORT_TOKENS = 8
INTERLEAVE_MAX_NEW_TOKENS = 8
# Its own token range: a prompt that hit the main lifetime's cache would warm
# this one's, and the leg would then measure prefix adoption instead.
INTERLEAVE_PROMPT_START = 200000
# Two live sequences are the minimum that proves interleaving; more only costs
# model time on the same stream.
INTERLEAVE_CONCURRENCY = 2
# Shutdown drain: only the FIFO head needs a long generation to keep the
# window open; the queued ones prove the drain by finishing at all.
SHUTDOWN_REQUESTS = 3
SHUTDOWN_HEAD_TOKENS = 128
SHUTDOWN_ACCEPT_STOP_S = 2.0
SHUTDOWN_EXIT_S = 120.0


def wait_refused(port: int, timeout_s: float) -> bool:
    """True once the listener stops accepting new connections.

    Until `close(listener)` lands a connect still succeeds, which is a real
    failure for this leg; other socket errors are transient and just retried.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        except ConnectionRefusedError:
            return True
        except OSError:
            pass
        time.sleep(0.05)
    return False


def shutdown_probe(port: int, process, tokens_csv: str, timeout_s: float,
                   stats_before: dict) -> dict:
    """SIGTERM with one generation running and the rest queued.

    The contract (docs/design/16-serving-session.md) is that shutdown stops
    accepting, drains what is already queued, and exits 0 -- not that it
    cancels. Every connection must still receive a complete response. The
    drain is expected work, so the connections are not capped by the probe
    timeout.
    """
    body = bench.parity_generate_body(tokens_csv, QUEUED_TOKENS)
    head_body = bench.parity_generate_body(tokens_csv, SHUTDOWN_HEAD_TOKENS)
    replies = []
    with contextlib.ExitStack() as stack:
        # The first connection is the FIFO head; the rest queue behind it.
        sockets = [stack.enter_context(contextlib.closing(
            connect_generate(port, head_body, timeout_s, cap=None)))]
        sockets += [stack.enter_context(contextlib.closing(
            connect_generate(port, body, timeout_s, cap=None)))
            for _ in range(SHUTDOWN_REQUESTS - 1)]
        # Signal only once the FIFO holds work, otherwise the drain has
        # nothing to prove; queue_depth is the gauge for exactly that.
        busy = poll_stats(
            port,
            lambda stats: stats["queue_depth"] > stats_before["queue_depth"]
            and (stats["requests"] - stats_before["requests"]
                 >= SHUTDOWN_REQUESTS),
            PROBE_TIMEOUT_S)
        process.terminate()
        refused = wait_refused(port, SHUTDOWN_ACCEPT_STOP_S)
        for sock in sockets:
            replies.append(conclusion(read_socket(sock)))
    # A SIGTERM hang is the regression this leg exists to catch, so it must
    # produce a failing leg rather than abort the whole readout.
    exit_code = bench.wait_exit(process, SHUTDOWN_EXIT_S)
    return {"refused": refused, "queued": busy["queue_depth"],
            "replies": replies, "exit_code": exit_code}


def evaluate_shutdown(probe: dict) -> tuple[dict, bool]:
    replies = probe["replies"]
    drained = len(replies) == SHUTDOWN_REQUESTS and all(
        completed(reply) for reply in replies)
    # A shutdown that cancels queued work still returns a response, so exit 0
    # alone is not enough; the status line and finish reason pin the drain.
    passed = (probe["refused"] and drained and probe["exit_code"] == 0
              and probe["queued"] > 0)
    return {"status": "pass" if passed else "fail",
            "requests": SHUTDOWN_REQUESTS, **probe}, passed


def connection_limit_probe(port: int, max_connections: int,
                           timeout_s: float) -> tuple[dict, bool]:
    """Fill the connection cap, then require the next connection to be refused.

    The server refuses rather than grows, and releasing every socket here
    means the next leg starts from a clean connection count. Whether the
    refusal was *counted* is the caller's measurement: `/stats` can only be
    read around the fill, never during it, because with every slot taken the
    read itself would be the refusal.
    """
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    result = {"max_connections": max_connections}
    try:
        with contextlib.ExitStack() as stack:
            for _ in range(max_connections):
                held = stack.enter_context(contextlib.closing(
                    socket.create_connection(("127.0.0.1", port),
                                             timeout=probe_timeout)))
                # A partial request keeps the slot busy: a socket that sends
                # nothing is reclaimed by the idle timeout, which would free
                # the slot this probe is trying to occupy.
                held.sendall(b"GET /health HTTP/1.1\r\n")
            extra = stack.enter_context(contextlib.closing(
                socket.create_connection(("127.0.0.1", port),
                                         timeout=probe_timeout)))
            received = read_socket(extra)
    except OSError as error:
        return {**result, "status": "fail", "http_status": None,
                "error": transport_error(error)}, False
    status = response_status(received)
    passed = status == 503 and b"too many connections" in received
    result.update(http_status=status,
                  body=response_text(response_body(received)),
                  status="pass" if passed else "fail")
    return result, passed


def evaluate_connection_count(before: dict, after: dict) -> tuple[dict, bool]:
    """The refusal must be counted: at least one rejection in the window.

    Exactly one is not claimed, and could not be: a handler thread from an
    earlier connection may still hold its slot when the fill starts, so the
    socket the server refuses can be a fill socket rather than the one past
    the cap. Either way the accept loop counted the refusal this leg is about,
    which is the fact a 503 alone cannot establish.
    """
    delta = after["connections_rejected"] - before["connections_rejected"]
    passed = delta >= 1
    return {"status": "pass" if passed else "fail",
            "connections_rejected_delta": delta}, passed


# Mirrors the server's own --max-connections bound: the gate opens cap+1
# sockets and the server spawns a thread per connection, so a value past this
# would fail on the host's thread limit rather than on the contract.
MAX_CONNECTIONS_LIMIT = 4096


def max_queued_value(text: str) -> int:
    """The server's --max-queued bound, mirrored so a typo is a usage error."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("max-queued must be an integer")
    if not 1 <= value <= bench.SERVER_MAX_QUEUED_LIMIT:
        raise argparse.ArgumentTypeError(
            f"max-queued must be in [1, {bench.SERVER_MAX_QUEUED_LIMIT}]")
    return value


def max_connections_value(text: str) -> int:
    value = int(text)
    if not 1 <= value <= MAX_CONNECTIONS_LIMIT:
        raise argparse.ArgumentTypeError(
            f"max-connections must be in [1, {MAX_CONNECTIONS_LIMIT}]")
    return value


def malformed_caps(named: dict) -> list[str]:
    """One message per cap /model did not advertise as a positive integer."""
    return [f"/model {key} is not a positive integer"
            for key, value in named.items() if value is None]


def advertised_caps(model: dict) -> tuple[dict, list[str]]:
    """The caps `/model` advertises, split into transport and executor shape.

    They are different things: `max_connections` bounds sockets, while
    `max_concurrency` and `max_queued` describe how work is scheduled. A
    malformed value is a contract violation the caller reports on the leg that
    needs it, not a reason to drop the whole readout.
    """
    transport = bench.positive_cap(model, "max_connections")
    executor = {"max_concurrency": bench.positive_cap(model, "max_concurrency"),
                "max_queued": bench.positive_cap(model, "max_queued")}
    # The head cap is transport too, but a fixed one rather than a configured
    # one: it still belongs to this group because exceeding it refuses the
    # socket's request rather than a request field.
    frame = {"max_header_bytes": bench.positive_cap(model, "max_header_bytes")}
    return ({"transport": transport, "executor": executor, "frame": frame},
            malformed_caps({"max_connections": transport, **executor, **frame}))


def advertised_limits(model: dict) -> tuple[dict, list[str]]:
    """The per-request validation limits `/model` advertises.

    Separate from the capacity caps: exceeding one is a 400 on the request, not
    a 503 or a refused socket. The gate sizes its boundary probes from these
    numbers, so a server that enforces a limit it does not advertise -- or
    advertises one it does not enforce -- fails here instead of the harness
    quietly testing its own copy of the constants.
    """
    limits = {key: bench.positive_cap(model, key)
              for key in ("max_samples", "max_score_continuations",
                          "max_timeout_ms")}
    return limits, malformed_caps(limits)


def evaluate_config_echo(model: dict, expected: dict) -> tuple[dict, bool]:
    """`/model` echoes the configuration the gate started the server with.

    Every flag in `expected` is advertised back, and the gate's own probes are
    sized from what it reads. A server that ignored a flag would still answer
    every request; the readout would then describe a shape the process never
    ran, and no probe would notice. Reading the values back is the only place a
    dropped flag is visible on the HTTP side; it does not replace the behaviour
    probes, it makes their sizes accountable.

    Integer keys are compared with their type, so a JSON `true` cannot pass as
    a launched `1` (the cap validators reject booleans for the same reason).
    """
    echo = {key: model.get(key) for key in expected}
    errors = [f"/model {key} is {echo[key]!r}, not the launched {value!r}"
              for key, value in expected.items()
              if type(echo[key]) is not type(value) or echo[key] != value]
    passed = not errors
    return {"status": "pass" if passed else "fail",
            "expected": expected, "echo": echo, "errors": errors}, passed


def evaluate_rejection(caps: dict, fill_depth: int, sampled_active: int,
                       reply: dict, stats: dict) -> tuple[dict, bool]:
    """The queue cap must refuse, count the refusal, and leave admitted work.

    `/model` advertises `max_queued` and `max_concurrency`. Filling the FIFO to
    exactly `max_queued` and sending one more task must produce
    `503 server busy`, advance `queue_rejected` by one, and leave every task
    already admitted to finish -- a refusal must not cancel queued work.
    `queue_rejected` is an operand of the reconciliation identity, so it also
    has to be the counter a client can account for.
    """
    capacity = caps["max_queued"]
    concurrency = caps["max_concurrency"]
    result = {"max_queued": capacity,
              "max_concurrency": concurrency,
              "http_status": reply["status"],
              "body": reply["body"],
              "fill_depth": fill_depth,
              "sampled_active": sampled_active,
              "admitted": reply["admitted"],
              "head_completed": reply["head"],
              # The verdict is this leg's own; the stats block carries the
              # deltas (and their verdict) as a sub-object, like every probe
              # that embeds a `stats_record`.
              "stats": {key: stats[key] for key in
                        ("status", "requests_delta", "queue_rejected_delta")}}
    # `caps` was validated (positive integers) when /model was read.
    passed = (# The queue fills to the advertised cap, and the executor runs
              # exactly the advertised number while it is full.
              fill_depth == capacity
              and sampled_active == concurrency
              and reply["status"] == 503
              and "server busy" in reply["body"]
              # The queued tasks and the running head all finished; the
              # refused one is counted.
              and reply["admitted"] == capacity
              and reply["head"]
              and stats["status"] == "pass")
    result["status"] = "pass" if passed else "fail"
    return result, passed


def rejection_probe(port: int, tokens_csv: str, caps: dict, before: dict,
                    timeout_s: float) -> tuple[dict, bool]:
    """Fill the FIFO to its advertised depth, then require the next task to be
    refused without disturbing the tasks already admitted.

    `caps` is the validated executor shape; the caller has already checked
    that the connection cap leaves room for the head and the refused request.
    """
    capacity = caps["max_queued"]
    concurrency = caps["max_concurrency"]
    head = bench.parity_generate_body(tokens_csv,
                                      REJECTION_HEAD_MAX_NEW_TOKENS)
    fill = bench.parity_generate_body(tokens_csv, QUEUED_TOKENS)
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    with contextlib.ExitStack() as stack:
        # Every executor slot has to be busy before the queue can fill: with
        # one head at concurrency 3 the executor would take two of the fill
        # requests instead of queueing them, and `queue_depth` would never
        # reach the cap. `generations` advances only when a sequence is
        # admitted, which is exactly the handoff.
        heads = [stack.enter_context(contextlib.closing(
            connect_generate(port, head, timeout_s, cap=None)))
            for _ in range(concurrency)]
        wait_counter(port, before, "generations", concurrency, timeout_s)
        queued = [stack.enter_context(contextlib.closing(
            connect_generate(port, fill, timeout_s, cap=None)))
            for _ in range(capacity)]
        # Sending only puts bytes in the kernel; admission is what fills the
        # queue, and until it lands the next request could be admitted instead.
        # The peak is taken over the whole fill: a running sequence can finish
        # mid-fill, so the count at the full point alone would understate what
        # the executor actually ran.
        full = poll_peak(port, lambda stats: stats["queue_depth"] == capacity,
                         probe_timeout)
        extra = stack.enter_context(contextlib.closing(
            connect_generate(port, fill, timeout_s, cap=None)))
        refused = read_socket(extra)
        after = read_stats(port, probe_timeout)
        admitted = sum(completed(conclusion(read_socket(sock)))
                       for sock in queued)
        # The refusal must not cancel the sequences that were already running
        # either; the at-rest identity cannot tell cancelled from completed.
        finished = all(completed(conclusion(read_socket(sock)))
                       for sock in heads)
    reply = {"status": response_status(refused),
             "body": response_text(response_body(refused)),
             "admitted": admitted, "head": finished}
    stats, _ = stats_record(before, after,
                            {"requests": capacity + concurrency + 1,
                             "queue_rejected": 1})
    return evaluate_rejection(caps, full["queue_depth"], full["active"],
                              reply, stats)


def abandon_probe(port: int, tokens_csv: str, timeout_s: float,
                  stats_before: dict) -> dict:
    """Queue a request behind a running generation, then drop it while queued.

    The client disappears after the request was admitted (requests advances)
    but before the executor pops it, so the executor must skip it and count
    queue_abandoned instead of running it.
    """
    body = bench.parity_generate_body(tokens_csv, ABANDON_BLOCKER_TOKENS)
    with contextlib.closing(connect_generate(port, body, timeout_s)) as blocker, \
            contextlib.ExitStack() as stack:
        wait_counter(port, stats_before, "generations", 1, timeout_s)
        queued = stack.enter_context(
            contextlib.closing(connect_generate(port, body, timeout_s)))
        # Wait until the queued request is admitted, then vanish.
        wait_counter(port, stats_before, "requests", 2, timeout_s)
        queued.close()
        finish = json_finish(read_socket(blocker))
    return {"blocker_finish": finish}


def stats_around(port: int, timeout_s: float, previous: dict, request):
    """Run one request between two /stats snapshots.

    Returns what the request produced, the reuse its own cache lookup moved, and
    the snapshot to hand the next call. Chaining the snapshots means a leg costs
    one read per request rather than two.
    """
    result = request()
    current = read_stats(port, timeout_s)
    reused = (current["prefill_cache_reused_tokens"]
              - previous["prefill_cache_reused_tokens"])
    return result, reused, current


def read_stats(port: int, timeout_s: float) -> dict:
    _, stats = bench.http_json(
        "http://127.0.0.1:%d/stats" % port, min(timeout_s, PROBE_TIMEOUT_S))
    return stats


def read_metrics(port: int, timeout_s: float) -> dict:
    status, headers, body = bench.http_response(
        "http://127.0.0.1:%d/metrics" % port, min(timeout_s, PROBE_TIMEOUT_S))
    return {"http_status": status,
            "content_type": (headers.get("Content-Type") or ""),
            "body": body.decode("utf-8", "replace")}


def accounted_tasks(stats: dict) -> int:
    """The tasks /stats says are in exactly one outcome or in-flight bucket."""
    return sum(stats[key] for key in RECONCILED_TASKS)


def reconciliation_deficit(stats: dict) -> int:
    """How many admitted tasks the buckets have not accounted for yet.

    Positive is a task missing from every bucket; negative is one counted
    twice (an outcome written before `active` is released).
    """
    return stats["requests"] - accounted_tasks(stats)


def live_snapshot_probe(port: int, tokens_csv: str,
                        timeout_s: float) -> tuple[dict, bool]:
    """The reconciliation identity must hold while work is still running.

    `TaskQueue` admits, hands off, and dequeues a task without ever leaving it
    out of `requests` or in no bucket: admission and rejection are counted under
    the same lock that moves a task from queue depth to active. So a sample may
    only ever show a **surplus**, never a deficit -- a task whose guard wrote
    its outcome but has not yet released `active` is briefly in two buckets.
    That surplus is recorded, not failed: it is the price of the invariant
    "`active == 0` implies every outcome is visible". Sampling must also catch
    the server with work in flight, otherwise this leg only repeats the at-rest
    check. All samples share one connection, and sampling stops as soon as the
    generation's response is readable, so the window is an upper bound rather
    than a fixed duration.
    """
    body = bench.parity_generate_body(tokens_csv, LIVE_SNAPSHOT_TOKENS)
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    result = {"samples": 0, "in_flight": 0, "deficit_samples": 0,
              "surplus_samples": 0, "max_deficit": 0, "max_surplus": 0}
    with contextlib.closing(connect_generate(port, body, timeout_s,
                                             cap=None)) as generation, \
            contextlib.closing(socket.create_connection(
                ("127.0.0.1", port), timeout=probe_timeout)) as stats_sock:
        try:
            deadline = time.monotonic() + min(probe_timeout,
                                              LIVE_SNAPSHOT_WINDOW_S)
            while True:
                stats = bench.json_get_reused(stats_sock, "/stats")
                deficit = reconciliation_deficit(stats)
                result["samples"] += 1
                if stats["active"] > 0:
                    result["in_flight"] += 1
                if deficit > 0:
                    result["deficit_samples"] += 1
                    result["max_deficit"] = max(result["max_deficit"], deficit)
                elif deficit < 0:
                    result["surplus_samples"] += 1
                    result["max_surplus"] = max(result["max_surplus"], -deficit)
                # A readable non-stream response means the task is over, so no
                # further sample can observe the in-flight buckets.
                if select.select([generation], [], [], 0)[0]:
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(LIVE_SNAPSHOT_INTERVAL_S)
            read_socket(generation)  # drain so the gate stays in sync
        except OSError as error:
            result.update(status="fail", error=transport_error(error))
            return result, False
    passed = result["in_flight"] > 0 and result["deficit_samples"] == 0
    result["status"] = "pass" if passed else "fail"
    return result, passed


def at_rest(stats: dict) -> bool:
    return (reconciliation_deficit(stats) == 0
            and stats["queue_depth"] == 0 and stats["active"] == 0)


def read_stats_at_rest(port: int, timeout_s: float) -> dict:
    """The /stats snapshot whose tasks are all accounted for.

    The stats guard records its outcome in the derived destructor, which runs
    before the base destructor releases `active`, so an outcome is always
    visible before `active` reaches 0. Admission is counted under the queue
    lock, so nothing can be missing from every bucket; a snapshot that never
    balances is returned as-is and fails the caller's checks.
    """
    return poll_stats(port, at_rest, min(timeout_s, AT_REST_POLL_S))


def poll_stats(port: int, predicate, timeout_s: float) -> dict:
    """Poll /stats until `predicate(snapshot)` or `timeout_s`, return the last."""
    deadline = time.monotonic() + timeout_s
    backoff = 0.02
    while True:
        stats = read_stats(port, timeout_s)
        if predicate(stats) or time.monotonic() >= deadline:
            return stats
        time.sleep(backoff)
        backoff = min(backoff * 2, 0.2)


def poll_peak(port: int, predicate, timeout_s: float) -> dict:
    """poll_stats, but the snapshot returned carries the peak `active` seen.

    A count sampled only at the moment a predicate turns true understates what
    a drain did: a sequence can finish while the queue is still filling.
    """
    deadline = time.monotonic() + timeout_s
    peak = 0
    while True:
        stats = read_stats(port, timeout_s)
        peak = max(peak, stats["active"])
        if predicate(stats) or time.monotonic() >= deadline:
            return {**stats, "active": peak}
        time.sleep(LIVE_SNAPSHOT_INTERVAL_S)


def wait_counter(port: int, before: dict, key: str, delta: int,
                 timeout_s: float) -> dict:
    """Poll /stats (with backoff) until `key` advances by `delta`."""
    def advanced(stats: dict) -> bool:
        return stats[key] - before[key] >= delta

    return poll_stats(port, advanced, min(timeout_s, PROBE_TIMEOUT_S))


def evaluate_abandon(probe: dict, stats_before: dict,
                     stats_after: dict) -> tuple[dict, bool]:
    # The blocker completes normally; the queued task is admitted, never
    # started, and counted as abandoned rather than cancelled.
    stats, stats_passed = stats_record(
        stats_before, stats_after,
        {"requests": 2, "queue_abandoned": 1, "generations": 1,
         "completed": 1, "cancelled": 0})
    passed = probe["blocker_finish"] == "max_tokens" and stats_passed
    return {
        "status": "pass" if passed else "fail",
        "blocker_finish": probe["blocker_finish"],
        "stats": stats,
    }, passed


def evaluate_disconnect(probe: dict, prompt_tokens: int, reused: int,
                        stats_before: dict,
                        stats_after: dict) -> tuple[dict, bool]:
    """A client that vanished mid-stream, and the prompt the server still owes.

    The peer vanished mid-generation: the task started and was cancelled, not
    completed, and it was never queued long enough to be abandoned. The first
    token reached the client before it half-closed, and tokens are written only
    from the decode branch -- so the prompt had completed, and `0 + 0` is not a
    legal account here. The prompt must be accounted whole and the reported hit
    must be the reuse this request's own window moved.
    """
    timings = probe["timings"]
    covered = bench.reuse_covered(timings.get("prompt_n"),
                                  timings.get("cache_n"),
                                  prompt_tokens, reused)
    stats, stats_passed = stats_record(
        stats_before, stats_after,
        {"cancelled": 1, "generations": 1, "completed": 0,
         "queue_abandoned": 0})
    passed = (probe["saw_token"]
              and probe["finish_reason"] == "cancelled"
              and covered and stats_passed)
    return {
        "status": "pass" if passed else "fail",
        "saw_token": probe["saw_token"],
        "finish_reason": probe["finish_reason"],
        "prompt_n": timings.get("prompt_n"),
        "cache_n": timings.get("cache_n"),
        "reused_tokens": reused,
        "reuse_covered": covered,
        "stats": stats,
    }, passed


def error_checks(vocab: int, context_length: int, limits: dict) -> tuple:
    prompt = bench.token_csv([1, 2])
    base = f"/generate?{bench.generate_body(prompt, 1, 1)}"
    no_temperature = f"/generate?{bench.generate_body(prompt, 1, 2)}"
    too_many_samples = bench.generate_body(
        prompt, 1, limits["max_samples"] + 1, temperature=1.0)
    # A budget past the old 1<<20 parser guard and past this model's context:
    # the parser accepts it and the context check must refuse it.
    over_context = bench.generate_body(
        prompt, max(1 << 20, context_length) + 1, 1)
    non_greedy_speculative = bench.generate_body(
        prompt, 1, 1, temperature=1.0, speculative=True)
    too_many_continuations = bench.score_body(
        "1", ["3,4"] * (limits["max_score_continuations"] + 1))
    # One millisecond past the advertised deadline cap: /generate and /score
    # share the grammar, so both must refuse rather than run with a deadline
    # the server cannot honour.
    past_timeout_cap = limits["max_timeout_ms"] + 1
    # (case, path, POST body (None = GET), expected status, error substring).
    # All rejections happen before admission, so they must not disturb the
    # cache counters.
    return (
        *((f"post-{endpoint}", f"/{endpoint}", b"", 405, "use GET")
          for endpoint in ("health", "model", "stats", "metrics")),
        ("unknown-path", "/nope", None, 404, "unknown path"),
        ("empty-tokens", "/generate?tokens=", None, 400, "invalid tokens"),
        ("zero-max-new-tokens",
         f"/generate?{bench.generate_body(prompt, 0, 1)}", None, 400,
         "invalid max_new_tokens"),
        ("too-many-samples", f"/generate?{too_many_samples}", None, 400,
         "invalid n"),
        ("samples-without-temperature", no_temperature, None, 400,
         "n > 1 requires temperature > 0"),
        ("stream-with-samples",
         f"/generate?{bench.generate_body(prompt, 1, 2, temperature=1.0, stream=True)}",
         None, 400, "stream does not support n > 1"),
        ("speculative-non-greedy", f"/generate?{non_greedy_speculative}",
         None, 400, "speculative requires greedy sampling"),
        ("unknown-query-key", f"{base}&bogus=1", None, 400,
         "unknown query key"),
        ("duplicate-tokens", "/generate?tokens=1&tokens=2", None, 400,
         "duplicate tokens"),
        ("logit-bias-out-of-vocab", f"{base}&logit_bias={vocab}:1", None, 400,
         "logit bias token is out of range"),
        ("stop-out-of-vocab",
         f"/generate?{bench.generate_body(prompt, 1, 1, stop=str(vocab))}",
         None, 400, "stop token is out of range"),
        ("eos-out-of-vocab",
         f"/generate?{bench.generate_body(prompt, 1, 1, eos=vocab)}", None,
         400, "eos_token is out of range"),
        ("prompt-over-context",
         f"/generate?{bench.generate_body('1', context_length, 1)}", None,
         400, "prompt + max_new_tokens exceeds context_length"),
        ("max-new-tokens-over-context", f"/generate?{over_context}", None, 400,
         "prompt + max_new_tokens exceeds context_length"),
        ("score-too-many-continuations",
         f"/score?{too_many_continuations}", None, 400,
         "too many continuations"),
        ("score-continuation-out-of-vocab",
         f"/score?{bench.score_body('1', [str(vocab)])}", None, 400,
         "continuation token is out of range"),
        ("timeout-over-cap",
         "/generate?" + bench.generate_body(prompt, 1, 1,
                                            timeout_ms=past_timeout_cap),
         None, 400, "invalid timeout_ms"),
        ("score-timeout-over-cap",
         f"/score?{bench.score_body('1', ['2'], timeout_ms=past_timeout_cap)}",
         None, 400, "invalid timeout_ms"),
    )


def response_text(body: bytes, limit: int = 160) -> str:
    """The leading text of a response body, for the error contract's record."""
    return body[:limit].decode("utf-8", "replace")


def response_body(response: bytes) -> bytes:
    """The body of a raw response, after the header block."""
    return response.split(b"\r\n\r\n", 1)[-1]


def transport_error(error: OSError) -> str:
    """The error-contract text for a probe that never got a response."""
    return f"transport error: {error}"


def error_requests(port: int, timeout_s: float, vocab: int,
                   context_length: int, limits: dict) -> list[dict]:
    # Rejection probes are parse-path only; a short timeout bounds a probe that
    # is wrongly admitted instead of hanging the gate for the full request
    # budget.
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    results = []
    for name, path, body, expected, expected_error in error_checks(
            vocab, context_length, limits):
        try:
            status, response = bench.http_request(
                f"http://127.0.0.1:{port}{path}", probe_timeout, body)
            text = response_text(response)
        except OSError as error:
            status, text = None, transport_error(error)
        results.append({"name": name, "http_status": status,
                        "expected": expected,
                        "expected_error": expected_error, "body": text})
    return results




# The old fixed transport cap. A prompt whose decimal CSV is larger than this
# could never be sent, whatever the model's context advertised.
LEGACY_BODY_CAP = 1 << 20
# A range prompt long enough that its decimal CSV exceeds LEGACY_BODY_CAP on
# the hot model (180k ids average ~6.4 bytes each, ~1.15 MB) while still
# fitting both the 262k context and the model-derived cap.
LARGE_PROMPT_TOKENS = 180000


def body_limit_requests(port: int, max_body_bytes: int,
                        timeout_s: float) -> list[dict]:
    """The body cap /model reports: 413 above it, framing below it.

    The cap follows the model, so the probes are driven by the reported value
    instead of a fixed size. Above the limit the server refuses on the
    Content-Length alone, so that probe sends headers only. At the limit the
    body must get past framing, so a same-size body of junk is answered by the
    token parser. The upload is the price of testing the real boundary path
    once per gate run.
    """
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    results = []
    # The header alone declares an oversized body; the server must refuse
    # before the (unbounded) upload, so nothing follows it on the wire.
    try:
        with contextlib.closing(connect_generate(
                port, b"", probe_timeout,
                declared_length=max_body_bytes + 1)) as sock:
            status, text = read_http_reply(sock)
    except OSError as error:
        status, text = None, transport_error(error)
    results.append({"name": "body-over-limit", "http_status": status,
                    "expected": 413,
                    "expected_error": "request body too large", "body": text})

    junk = b"tokens=" + b"x" * (max_body_bytes - len("tokens="))
    try:
        status, response = bench.http_request(
            f"http://127.0.0.1:{port}/generate", probe_timeout, junk)
        text = response_text(response)
    except OSError as error:
        status, text = None, transport_error(error)
    results.append({"name": "body-at-limit", "http_status": status,
                    "expected": 400, "expected_error": "invalid tokens",
                    "body": text})
    return results


INTERIM_TIMEOUT_S = 2.0


def expect_continue_probe(port: int, tokens_csv: str, max_new_tokens: int,
                          timeout_s: float) -> tuple[dict, bool]:
    """The interim-response contract for a client that asks to be told first.

    curl and other RFC 7231 clients send `Expect: 100-continue` for a body over
    a kilobyte and wait for the interim response; answering it is what keeps a
    long prompt from stalling. The unsupported-expectation case must be 417.
    """
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S)
    body = bench.parity_generate_body(tokens_csv, max_new_tokens)
    result = {"interim_status": None, "http_status": None, "unsupported": None}

    try:
        # The interim response is read before the body is sent, which is the
        # claim: the server answers first instead of waiting for the upload.
        # The interim must be immediate, so it gets a short deadline of its own
        # rather than the probe's full budget.
        # Headers only (the declared length is the real body's), so the body
        # can be withheld until the interim response arrives.
        with contextlib.closing(connect_generate(
                port, b"", timeout_s, declared_length=len(body),
                expect="100-continue")) as sock:
            sock.settimeout(min(probe_timeout, INTERIM_TIMEOUT_S))
            interim = read_socket(sock, until=b"\r\n\r\n")
            sock.settimeout(probe_timeout)
            sock.sendall(body)
            final = read_socket(sock)
        result["interim_status"] = response_status(interim)
        result["http_status"] = response_status(final)
        finish = json_finish(final)
        if finish is not None:
            result["finish_reason"] = finish
        # The body is withheld: a server that ignores the expectation still
        # answers 417, so the status is what is pinned.
        with contextlib.closing(connect_generate(port, b"", timeout_s,
                                                 expect="nonsense")) as sock:
            rejected = read_socket(sock)
        result["unsupported"] = response_status(rejected)
        result["unsupported_body"] = response_text(response_body(rejected))
    except OSError as error:
        result.update(status="fail", error=transport_error(error))
        return result, False
    passed = (result["interim_status"] == 100
              and result["http_status"] == 200
              and result["finish_reason"] == "max_tokens"
              and result["unsupported"] == 417)
    result["status"] = "pass" if passed else "fail"
    return result, passed


# The parser accepts CRLF-delimited headers with at most one Content-Length and
# no Transfer-Encoding, and rejects a folded header line. It cannot
# resynchronize a stream it mis-framed, so each violation is a 400 that closes
# the connection. An HTTP client library will not produce these frames; the
# bytes are the probe.
FRAMING_CASES = (
    ("duplicate-content-length",
     b"Content-Length: 3\r\nContent-Length: 3\r\n", b"1,2,3",
     "duplicate Content-Length"),
    ("chunked-body",
     b"Transfer-Encoding: chunked\r\n", b"0\r\n\r\n",
     "chunked request bodies are not supported"),
    ("folded-header",
     b"Content-Length: 3\r\n X-Folded: 1\r\n", b"1,2,3",
     "malformed header"),
)


def raw_requests(port: int, timeout_s: float, cases) -> list[dict]:
    """Send raw request bytes and record how the server answered each one.

    `cases` is `(name, payload, expected status, expected message)`. The reply
    is read to the close, which is part of the contract: `read_http_reply`
    reports a server that answered but kept the connection open as a timeout,
    status null, with the reply it received. A parse refusal is immediate like
    the interim response, so the probes get the short deadline instead of the
    request budget: a server that never closes fails in seconds, not minutes.
    """
    probe_timeout = min(timeout_s, PROBE_TIMEOUT_S, INTERIM_TIMEOUT_S)
    results = []
    for name, payload, expected, expected_error in cases:
        try:
            with contextlib.closing(socket.create_connection(
                    ("127.0.0.1", port), timeout=probe_timeout)) as sock:
                sock.sendall(payload)
                status, text = read_http_reply(sock)
        except OSError as error:
            status, text = None, transport_error(error)
        results.append({"name": name, "http_status": status,
                        "expected": expected, "expected_error": expected_error,
                        "body": text})
    return results


def framing_requests(port: int, timeout_s: float) -> list[dict]:
    """The framing violations the parser must refuse, and close after.

    Each request carries a complete body, so a parser that accepted the frame
    would answer with something else instead of stalling.
    """
    return raw_requests(port, timeout_s, (
        (name, b"POST /generate HTTP/1.1\r\nHost: 127.0.0.1\r\n" + headers
         + b"\r\n" + body, 400, message)
        for name, headers, body, message in FRAMING_CASES))


# The head this probe pads out to whatever `max_header_bytes` advertises. It is
# the health request with the keep-alive turned off (the reply is read to EOF)
# and a padding header appended, so the cap is measured on the same request
# line and host every other health probe uses.
TOO_LARGE_HEAD = "request header too large"
HEADER_PREFIX = HEALTH_REQUEST.replace(b"\r\n\r\n", b"\r\n") + (
    b"Connection: close\r\nX-Pad: ")


def padded_head(total: int) -> bytes:
    """A GET /health head of exactly `total` bytes, terminator included."""
    return HEADER_PREFIX + b"a" * (total - len(HEADER_PREFIX) - 4) + b"\r\n\r\n"


def unterminated_head(total: int) -> bytes:
    """`total` bytes of head with no terminator: it can never be completed."""
    return HEADER_PREFIX + b"a" * (total - len(HEADER_PREFIX))


def header_limit_requests(port: int, timeout_s: float,
                          max_header_bytes: int) -> list[dict]:
    """The header block's cap: a request at it is answered, over it is 413.

    A server that grew lenient would answer an over-cap header; one that shrank
    its cap would refuse a request it promises to read. Both are invisible to
    an HTTP client library, which never sends headers anywhere near the cap, so
    the probe sends raw bytes and is sized by what `/model` advertises.

    The unterminated case is the one that used to stall: at the cap with no
    `\\r\\n\\r\\n` the head cannot be completed, so the parser must refuse
    instead of waiting for a byte that cannot help. Whether it does is decided
    per TCP segment for the complete over-cap head, so only this case pins it.
    """
    return raw_requests(port, timeout_s, (
        ("header-at-cap", padded_head(max_header_bytes), 200,
         HEALTH_BODY.decode()),
        ("header-over-cap", padded_head(max_header_bytes + 1), 413,
         TOO_LARGE_HEAD),
        ("header-unterminated-at-cap", unterminated_head(max_header_bytes), 413,
         TOO_LARGE_HEAD)))


def large_prompt_probe(port: int, context_length: int,
                       timeout_s: float) -> dict | None:
    """Admit a prompt whose CSV is larger than the old fixed cap.

    The deadline is one millisecond, so the request is validated and admitted
    and then cancelled before any prefill work: the point is the transport,
    not the throughput. Returns None when the model's context is too small for
    the probe to say anything.
    """
    prompt_tokens = min(LARGE_PROMPT_TOKENS, context_length - 1)
    body = bench.generate_body(
        bench.token_csv(bench.range_prompt_tokens(1, prompt_tokens)), 1, 1,
        eos=-1).encode() + f"&timeout_ms={TIMEOUT_MS}".encode()
    if len(body) <= LEGACY_BODY_CAP:
        return None
    result = {"prompt_tokens": prompt_tokens, "body_bytes": len(body),
              "timeout_ms": TIMEOUT_MS, "http_status": None,
              "finish_reason": None}
    try:
        result["http_status"], response = bench.http_request(
            f"http://127.0.0.1:{port}/generate",
            min(timeout_s, PROBE_TIMEOUT_S), body)
        result["finish_reason"] = bench.parse_json_body(
            response, "/generate response").get("finish_reason")
    except OSError as error:
        result["error"] = transport_error(error)
    except bench.BenchError as error:
        result["error"] = str(error)
    # The claim is transport: the body crossed the old cap and the server
    # answered. The 1 ms deadline normally wins the race against prefill, but
    # admission speed must not be able to fail this leg, so that is recorded
    # rather than asserted.
    passed = result["http_status"] == 200
    result["status"] = "pass" if passed else "fail"
    return result


def evaluate_errors(results: list[dict]) -> tuple[dict, bool]:
    cases = {}
    passed = True
    for result in results:
        # The status alone could be a broader rejection; the message pins the
        # specific validation the case is named after.
        case_passed = (result["http_status"] == result["expected"]
                       and result["expected_error"] in result["body"])
        passed = passed and case_passed
        cases[result["name"]] = {
            "http_status": result["http_status"],
            "expected": result["expected"],
            "expected_error": result["expected_error"],
            "body": result["body"],
            "status": "pass" if case_passed else "fail",
        }
    return {"status": "pass" if passed else "fail", "cases": cases}, passed


def evaluate_samples(group: GroupSample, cli_streams: list[list[int]],
                     prompt_tokens: int,
                     reused: int) -> tuple[dict, bool]:
    """Sample streams against the CLI, and the group's request-level timings.

    A group is one request with one prompt. Tokens alone cannot catch a driver
    that re-prefilled that prompt for every sample: the streams would still
    match while the reported prompt work was n copies of the truth. The
    timings claim is therefore checked beside the streams, against the streams
    themselves -- `predicted_n` must be the tokens the server actually sent,
    not a number the harness recomputes from its own request.
    """
    candidates = []
    passed = True
    for index, (server, cli) in enumerate(zip(group.streams, cli_streams)):
        prefix = bench.matched_prefix(server, cli)
        candidate_passed = server == cli
        passed = passed and candidate_passed
        candidates.append({
            "index": index,
            "matched_prefix": prefix,
            "status": "pass" if candidate_passed else "fail",
            "actual": server,
            "expected": cli,
        })
    counters, expected_steps = group_counters(group.streams)
    # One prompt, n samples: the prompt is accounted once (a per-sample
    # prefill reports n times the prompt), and the counters are sums over the
    # samples that ran -- see `group_counters`. These probes run the full
    # budget, so the counter is decided by the streams just as it is on the
    # transports leg, and the reuse in the account must be what the request's
    # own cache lookup moved.
    reuse_ok = bench.reuse_covered(group.prompt_n, group.cache_n,
                                   prompt_tokens, reused)
    timings_passed = (reuse_ok
                      and group.predicted_n == counters
                      and group.decode_steps == expected_steps)
    passed = passed and timings_passed
    return {
        "status": "pass" if passed else "fail",
        "candidates": candidates,
        "timings": {
            "status": "pass" if timings_passed else "fail",
            "prompt_n": group.prompt_n,
            "cache_n": group.cache_n,
            "reused_tokens": reused,
            "reuse_covered": reuse_ok,
            "predicted_n": group.predicted_n,
            "decode_steps": group.decode_steps,
        },
    }, passed


def as_f32(value: float) -> float:
    # JSON prints %.9g, which is enough to round-trip a float32. Cast it back
    # so the comparison is exact against the CLI's raw f32 dump.
    return struct.unpack("<f", struct.pack("<f", value))[0]


def evaluate_scores(actual: list[float],
                    expected: list[float]) -> tuple[dict, bool]:
    actual_f32 = [as_f32(value) for value in actual]
    expected_f32 = [as_f32(value) for value in expected]
    matched = len(actual_f32) == len(expected_f32)
    max_diff = max((abs(left - right)
                    for left, right in zip(actual_f32, expected_f32)),
                   default=None)
    passed = matched and bool(actual_f32) and actual_f32 == expected_f32
    return {
        "status": "pass" if passed else "fail",
        "matched_length": matched,
        "max_abs_diff": max_diff,
        "actual": actual_f32,
        "expected": expected_f32,
    }, passed


def score_counters_covered(run: ScoreRun, prompt_tokens: int,
                           reused: int) -> bool:
    """A completed /score request accounted for the work it reported.

    The prompt is either forwarded or reused, never dropped -- the same rule
    `/generate` follows. `scored_n` covers every continuation token the
    response returned; `forwarded_n` covers all but each continuation's first,
    which is scored from the prompt's last-token logits rather than a
    continuation forward. Both are request-level totals, so a response that
    reported one result's worth would fail here.

    A response that omits a counter fails too: `None` never equals a total.
    """
    returned = sum(len(logprobs) for logprobs in run.logprobs)
    # The same terminal-token rule the other legs use: each continuation's
    # first token is scored from the prompt logits, so the rows fed through a
    # forward are the returned tokens minus one per continuation.
    forwarded = sum(max(len(logprobs) - 1, 0) for logprobs in run.logprobs)
    return (bench.reuse_covered(run.prompt_n, run.cache_n, prompt_tokens,
                                reused)
            and run.scored_n == returned
            and run.forwarded_n == forwarded)


def counters_text(counters: dict) -> str:
    """One line's worth of a counter verdict, for the run's console summary."""
    return (f" counters={counters['status']} "
            f"scored {counters['scored_n']} "
            f"forwarded {counters['forwarded_n']}")


def score_counters(run: ScoreRun, prompt_tokens: int, reused: int) -> dict:
    """The request's counters beside the totals they were checked against, so
    a failing readout says which number was wrong rather than only that one
    was."""
    covered = score_counters_covered(run, prompt_tokens, reused)
    return {
        "status": "pass" if covered else "fail",
        "prompt_n": run.prompt_n,
        "cache_n": run.cache_n,
        "reused_tokens": reused,
        # The reuse half of the verdict, so a failure says which rule broke.
        "reuse_covered": bench.reuse_covered(run.prompt_n, run.cache_n,
                                            prompt_tokens, reused),
        "scored_n": run.scored_n,
        "forwarded_n": run.forwarded_n,
        "continuation_count": len(run.logprobs),
        "returned_n": sum(len(logprobs) for logprobs in run.logprobs),
    }


def evaluate_score_run(singles: list[ScoreRun], batch: ScoreRun | None,
                       cli_candidates: list[list[float]], prompt_tokens: int,
                       reused: dict[int, int],
                       batch_reused: int | None) -> tuple[dict, bool]:
    candidates = []
    passed = True
    for index, (single, expected) in enumerate(zip(singles, cli_candidates)):
        single_result, single_passed = evaluate_scores(
            single.logprobs[0], expected)
        single_counters = score_counters(single, prompt_tokens, reused[index])
        passed = (passed and single_passed
                  and single_counters["status"] == "pass")
        batch_result = None
        if batch is not None:
            batch_result, batch_passed = evaluate_scores(
                batch.logprobs[index], expected)
            passed = passed and batch_passed
        candidates.append({
            "single": single_result,
            "batch": batch_result,
            "counters": single_counters,
        })
    result = {"status": "pass" if passed else "fail", "candidates": candidates}
    if batch is not None:
        # One block per request, so the batch's own accounting sits at the leg
        # level rather than repeated on every candidate.
        result["batch_counters"] = score_counters(batch, prompt_tokens,
                                                  batch_reused)
        passed = passed and result["batch_counters"]["status"] == "pass"
        result["status"] = "pass" if passed else "fail"
    return result, passed


def evaluate_speculative_stats(stats_before: dict, stats_after: dict,
                               reported: list[tuple[int, int]]
                               ) -> tuple[dict, bool]:
    """The process counters must agree with what the responses reported.

    A speculative response's draft counters are its own; `/stats` records the
    same work from the driver's side. Comparing the two catches the two ways
    either recorder can lie alone: a counter that drops an attempt, or one
    that counts a request the driver never ran. `reported` is one
    (drafts, accepted) pair per speculative request the gate made.
    """
    expected = {"speculative_generations": len(reported),
                "speculative_drafts": sum(drafts for drafts, _ in reported),
                "speculative_accepted": sum(a for _, a in reported)}
    stats, passed = stats_record(stats_before, stats_after, expected)
    return {"expected_generations": len(reported),
            "expected_drafts": expected["speculative_drafts"],
            "expected_accepted": expected["speculative_accepted"],
            **stats}, passed


def evaluate_transports(server_samples: dict[str, ServerSample],
                        cli_stream: list[int], expected: int,
                        mtp_modes: set[str], prompt_tokens: int,
                        reused: dict[str, int]) -> tuple[dict, bool]:
    """Every transport returns the reference stream and honest counters.

    These probes run the full token budget, so the stream itself decides the
    decode counter; see `steps_covered` for the rule. The first request fills
    the cache and the rest hit it, so each response's prompt accounting is
    compared with the reuse its own request moved -- see `reuse_covered`.
    """
    modes = {}
    passed = True
    for name, sample in server_samples.items():
        prefix = bench.matched_prefix(sample.tokens, cli_stream)
        mode_passed = (sample.tokens == cli_stream
                       and len(sample.tokens) == expected)
        drafts_ok = bench.draft_counters_covered(
            sample.drafts, sample.accepted, name in mtp_modes)
        mode_passed = mode_passed and drafts_ok
        # Every prompt token is either forwarded (prompt_n) or reused from the
        # cache (cache_n), and the reused share must be the reuse this request
        # itself caused -- see `reuse_covered`. A driver that lost track of what
        # it forwarded would report 0 + 0 and leave a client unable to derive
        # prefill throughput, which is exactly what happened on the serial
        # driver's path where these fields went unread for a release; the sum
        # alone would also admit a hit reported as a full prefill.
        prompt_n = sample.prompt_n
        cache_n = sample.cache_n
        reuse_ok = bench.reuse_covered(prompt_n, cache_n, prompt_tokens,
                                       reused[name])
        mode_passed = mode_passed and reuse_ok
        # The transport asked for decides the counter's unit: a speculative
        # request reports draft attempts, which the same response counts.
        steps_ok = bench.steps_covered(sample.decode_steps, sample.tokens,
                                 sample.drafts, name in mtp_modes)
        mode_passed = mode_passed and steps_ok
        passed = passed and mode_passed
        modes[name] = {
            "matched_prefix": prefix,
            "status": "pass" if mode_passed else "fail",
            "tokens": sample.tokens,
            "speculative_drafts": sample.drafts,
            "speculative_accepted": sample.accepted,
            "prompt_n": prompt_n,
            "cache_n": cache_n,
            "reused_tokens": reused[name],
            "reuse_covered": reuse_ok,
            "decode_steps": sample.decode_steps,
            "decode_steps_covered": steps_ok,
            "drafts_covered": drafts_ok,
        }
    return modes, passed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path,
                        default=os.environ.get("INSTINCT_TEST_MODEL"),
                        help="model path (default: $INSTINCT_TEST_MODEL)")
    parser.add_argument("--engine-build", type=Path, default=DEFAULT_BUILD,
                        help="build tree holding inference/instinct-{server,cli}")
    parser.add_argument("--backend", default="cuda", choices=("cpu", "cuda"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tokens", help="comma-separated prompt token IDs")
    source.add_argument("--prompt-tokens", type=int, default=64,
                        help="range 1..N (default 64)")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--score-continuation", action="append", default=[],
                        help="continuation token IDs (repeatable) for /score")
    parser.add_argument("--samples-config", type=json.loads,
                        help="group sampling JSON recipe (n/temperature/seed "
                             "plus optional truncation knobs); omitted disables")
    parser.add_argument("--cache-tokens", type=int, default=32768,
                        help="prompt-cache KV budget (suite parity.server.cache)")
    parser.add_argument("--cache-entries", type=int, default=8,
                        help="prompt-cache entry cap (suite parity.server.cache)")
    parser.add_argument("--max-concurrency", type=int, default=1,
                        help="server --max-concurrency for the main lifetime "
                             "(default 1: the shipped default)")
    parser.add_argument("--max-queued", type=max_queued_value, default=None,
                        help="server --max-queued (default: the server's own); "
                             "the rejection leg fills exactly this depth")
    bench.add_kv_cache_config_argument(parser)
    parser.add_argument("--max-connections", type=max_connections_value,
                        default=None,
                        help="server --max-connections (default: the "
                             "server's own); the gate opens cap+1 sockets")
    parser.add_argument("--port", type=int, default=0,
                        help="server port; 0 picks a free port")
    parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.model is None:
        print("server parity skipped (set INSTINCT_TEST_MODEL)")
        return 77
    for name in ("prompt_tokens", "max_new_tokens", "prefill_chunk",
                 "cache_tokens", "cache_entries"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.max_concurrency <= 0:
        parser.error("--max-concurrency must be positive")
    if args.samples_config is not None:
        try:
            bench.validate_samples("server_parity", args.samples_config)
        except bench.BenchError as error:
            parser.error(str(error))
    samples = args.samples_config
    server_binary = args.engine_build / "inference" / "instinct-server"
    cli_binary = args.engine_build / "inference" / "instinct-cli"
    for binary in (server_binary, cli_binary):
        if not binary.is_file():
            parser.error(f"binary not found: {binary}")
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")
    bench.validate_kv_cache_config(parser, args.kv_cache_config)

    if args.tokens is not None:
        try:
            tokens = bench.parse_csv_tokens(args.tokens)
        except ValueError:
            parser.error("invalid --tokens")
    else:
        tokens = bench.range_prompt_tokens(1, args.prompt_tokens)
    tokens_csv = bench.token_csv(tokens)
    score_csvs = []
    for raw in args.score_continuation:
        try:
            score_csvs.append(bench.token_csv(bench.parse_csv_tokens(raw)))
        except ValueError:
            parser.error("invalid --score-continuation")
    def server_config(max_concurrency: int) -> dict:
        """The startup options whose values `/model` advertises back.

        One dict feeds both the argv and the echo check, so a flag added to
        the command cannot be silently missing from what the gate verifies.
        """
        config = {"backend": args.backend,
                  "prefill_chunk": args.prefill_chunk,
                  "max_concurrency": max_concurrency}
        if args.max_queued is not None:
            config["max_queued"] = args.max_queued
        if args.max_connections is not None:
            config["max_connections"] = args.max_connections
        return config

    def server_command(port: int, max_concurrency: int) -> list[str]:
        command = [
            str(server_binary), "--model", str(args.model),
            "--host", "127.0.0.1", "--port", str(port),
            "--prefill-cache-tokens", str(args.cache_tokens),
            "--prefill-cache-entries", str(args.cache_entries),
        ]
        for key, value in server_config(max_concurrency).items():
            command += ["--" + key.replace("_", "-"), str(value)]
        command += bench.kv_cache_config_command_args(
            getattr(args, "kv_cache_config", None))
        return command

    port = args.port or bench.free_port()
    command = server_command(port, args.max_concurrency)

    code = bench.git_info()
    server_build = bench.build_info(server_binary, None)
    try:
        hardware = bench.probe_hardware(args.backend)
        model_sha = bench.model_sha256(args.model)
        process, log_path = bench.start_server(
            command, port, args.startup_timeout_s, "instinct-server-")
        try:
            model_info = bench.server_model_info(port, args.request_timeout_s)
            caps, cap_errors = advertised_caps(model_info)
            limits, limit_errors = advertised_limits(model_info)
            # These are configuration facts, so they are checked once, before
            # any probe runs; every later request is sized against them.
            if cap_errors or limit_errors:
                bench.fail("; ".join(cap_errors + limit_errors),
                           bench.EXIT_REGRESSION)
            # One socket per running sequence, one per queued task, and the
            # one that must be refused.
            needed = (caps["executor"]["max_queued"]
                      + caps["executor"]["max_concurrency"] + 1)
            if needed > caps["transport"]:
                bench.fail(
                    f"the gate needs max_connections >= max_queued + "
                    f"max_concurrency + 1 ({needed}); it is "
                    f"{caps['transport']}", bench.EXIT_USAGE)
            # What the gate asked the server to be, against what it says it is.
            # A wrong shape makes every later measurement meaningless, so this
            # stops the run -- but the block is written into the readout below
            # first, since the abort path writes no artifact of its own.
            echo_result, echo_passed = evaluate_config_echo(
                model_info, server_config(args.max_concurrency))
            if not echo_passed:
                bench.fail("; ".join(echo_result["errors"]),
                           bench.EXIT_REGRESSION)
            vocab = int(model_info["vocab_size"])
            context_length = int(model_info["context_length"])
            max_body_bytes = int(model_info["max_body_bytes"])
            max_header_bytes = caps["frame"]["max_header_bytes"]
            idle_timeout_ms = int(model_info["idle_timeout_ms"])
            chat_result, chat_passed = evaluate_chat_tokens(
                model_info.get("chat"), vocab)
            # Both speculative transports are part of this gate's claim, so a
            # checkpoint without a draft head cannot be gated: the requests
            # would come back 400 and the transports leg would never run.
            # A missing or non-boolean field is the server failing its `/model`
            # contract, not a model without MTP, so the two exit differently.
            # Supporting MTP-less models is a separate transport set.
            mtp = bench.mtp_reported(model_info)
            if mtp is None:
                bench.fail("/model mtp is not a boolean", bench.EXIT_REGRESSION)
            if not mtp:
                bench.fail("/model reports no MTP draft head; this gate "
                           "requires speculative transports", bench.EXIT_USAGE)
            # The speculative requests in this window are the only ones that
            # move the draft counters, so the process accounting below is a
            # continuation of these responses rather than a wider guess.
            spec_stats_before = read_stats(port, args.request_timeout_s)
            previous = spec_stats_before
            # Every request below re-sends the parity prompt, so the cache
            # reuse its own lookup moved is what its response must report. The
            # snapshots chain: one read per request, and the window's endpoints
            # are the speculative counters' before/after.
            server_streams = {}
            transport_reuse = {}
            for name, stream, speculative in TRANSPORTS:
                (server_streams[name], transport_reuse[name],
                 previous) = stats_around(
                    port, args.request_timeout_s, previous,
                    lambda: server_tokens(port, tokens_csv,
                                          args.max_new_tokens,
                                          args.request_timeout_s, stream,
                                          speculative))
            score_reuse = {}
            server_logprobs = []
            for index, continuation in enumerate(score_csvs):
                (sample, score_reuse[index],
                 previous) = stats_around(
                    port, args.request_timeout_s, previous,
                    lambda: server_scores(port, tokens_csv, [continuation],
                                          args.request_timeout_s))
                server_logprobs.append(sample)
            server_batch = None
            batch_reuse = None
            if len(score_csvs) > 1:
                (server_batch, batch_reuse,
                 previous) = stats_around(
                    port, args.request_timeout_s, previous,
                    lambda: server_scores(port, tokens_csv, score_csvs,
                                          args.request_timeout_s))
            group_streams = None
            group_reuse = None
            control_streams = None
            control_reuse = None
            if samples is not None:
                (group_streams, group_reuse,
                 previous) = stats_around(
                    port, args.request_timeout_s, previous,
                    lambda: server_samples(port, tokens_csv,
                                           args.max_new_tokens, samples,
                                           args.request_timeout_s))
                # Positive control that truncation is applied to the sampled
                # leg: top_k=1 with any positive temperature must replay the
                # greedy stream. A dropped top_k on both sides would still pass
                # the server-vs-CLI comparison but fail here.
                (control_streams, control_reuse,
                 previous) = stats_around(
                    port, args.request_timeout_s, previous,
                    lambda: server_samples(
                        port, tokens_csv, args.max_new_tokens,
                        {"n": samples["n"], "temperature": 1.0,
                         "seed": samples["seed"], "top_k": 1},
                        args.request_timeout_s))
            greedy = server_streams["nonstream"].tokens
            termination = None
            if greedy:
                # Stop at position k > 0 so the prefix before the stop is
                # exercised; cap at the third token to keep the probe cheap.
                prefix = greedy[:min(3, len(greedy))]
                (termination, termination_reuse,
                 previous) = stats_around(
                    port, args.request_timeout_s, previous,
                    lambda: termination_requests(
                        port, tokens_csv, args.request_timeout_s, prefix,
                        vocab))
            spec_stats_after = previous
            # A group's samples terminate independently: a stop token ends the
            # samples that emit it and the others run to the budget. The n=1
            # termination leg above has one stream, so it cannot see the
            # difference. The reference streams come from the samples leg when
            # the suite configured one: those are already pinned against the
            # CLI, so the expected cuts below are too. Without that config the
            # leg runs its own reference and says so in the readout.
            group_term_reference_source = ("samples" if group_streams is not None
                                           else "self")
            group_term_recipe = (samples if group_streams is not None
                                 else GROUP_TERMINATION_RECIPE)
            if group_streams is not None:
                group_term_reference = group_streams.streams
            else:
                (group_term_reference_sample, _,
                 previous) = stats_around(
                    port, args.request_timeout_s, previous,
                    lambda: group_termination_reference(
                        port, tokens_csv, args.max_new_tokens,
                        args.request_timeout_s))
                group_term_reference = group_term_reference_sample.streams
            group_term_target = group_termination_target(group_term_reference)
            before_group_term = previous
            (group_term_stopped, group_term_reuse,
             after_group_term) = stats_around(
                port, args.request_timeout_s, previous,
                lambda: group_termination_request(
                    port, tokens_csv, args.max_new_tokens, group_term_target,
                    args.request_timeout_s, group_term_recipe))
            group_term_result, group_term_passed = evaluate_group_termination(
                group_term_reference, group_term_stopped, group_term_target,
                len(tokens), group_term_reuse, before_group_term,
                after_group_term)
            group_term_result["reference"] = group_term_reference_source
            previous = after_group_term
            # The processor controls use the greedy stream as their oracle, so
            # they need two distinct leading tokens. They run after the window
            # above closes (they are not speculative) and each probe gets its
            # own window, since each one is a separate request.
            processors = None
            processor_reuse = {}
            if len(greedy) >= 2 and greedy[0] != greedy[1]:
                processors = {}
                for name, extra in logit_processor_probes(greedy[0]).items():
                    (processors[name], processor_reuse[name],
                     previous) = stats_around(
                        port, args.request_timeout_s, previous,
                        lambda: logit_processor_probe(
                            port, tokens_csv, args.request_timeout_s, extra))
            spec_stats_result, spec_stats_passed = evaluate_speculative_stats(
                spec_stats_before, spec_stats_after,
                [(sample.drafts, sample.accepted)
                 for sample in server_streams.values()
                 if sample.drafts is not None]
                + [(result.speculative_drafts, result.speculative_accepted)
                   for result in (termination or {}).values()
                   if result.speculative_drafts is not None])
            # The body cap is part of the transport contract: above the value
            # /model reports the request must be refused, at it framing must
            # let the token parser answer, and a prompt longer than the old
            # fixed 1 MiB cap must still be admitted.
            # Request framing violations join the same error contract.
            body_limits = body_limit_requests(port, max_body_bytes,
                                              args.request_timeout_s)
            framing = framing_requests(port, args.request_timeout_s)
            header_limits = header_limit_requests(port, args.request_timeout_s,
                                                  max_header_bytes)
            large_prompt = large_prompt_probe(port, context_length,
                                              args.request_timeout_s)
            error_result, error_passed = evaluate_errors(
                error_requests(port, args.request_timeout_s, vocab,
                               context_length, limits) + body_limits + framing
                + header_limits)
            if large_prompt is not None:
                error_passed = (error_passed
                                and large_prompt["status"] == "pass")

            cache_stats = read_stats(port, args.request_timeout_s)
            expected_requests = (len(TRANSPORTS) + len(score_csvs)
                                 + (1 if len(score_csvs) > 1 else 0)
                                 + (2 if samples is not None else 0)
                                 + (len(termination) if termination else 0)
                                 + (len(processors) if processors else 0)
                                 # The group-termination leg's stopped run,
                                 # plus its own reference when the suite
                                 # configured no samples leg to borrow one
                                 # from: both replay the parity prompt.
                                 + (1 if samples is not None else 2))
            cache_result, cache_passed = evaluate_cache(
                cache_stats, len(tokens), args.cache_tokens,
                args.cache_entries, expected_requests)
            # Run deadline probes after the cache snapshot: they use the
            # parity prompt (as a prefix) and must not disturb the cache
            # accounting. Every probe and control gets a window of its own,
            # because each of them hits that cached prefix.
            # One prompt for every expiring-deadline probe, so the group leg
            # really does replay the prompt the others were given.
            deadline_tokens = deadline_prompt_tokens(context_length)
            deadline_tokens_csv = deadline_prompt(context_length)
            deadline = {}
            deadline_reuse = {}
            previous = cache_stats
            for name, stream in TIMEOUT_TRANSPORTS:
                (deadline[name], deadline_reuse[name],
                 previous) = stats_around(
                    port, args.request_timeout_s, previous,
                    lambda: deadline_probe(
                        port, args.request_timeout_s, deadline_tokens_csv,
                        stream))
            control, control_reused, after_control = stats_around(
                port, args.request_timeout_s, previous,
                lambda: timeout_control_request(
                    port, tokens_csv, args.request_timeout_s,
                    limits["max_timeout_ms"]))
            timeout_result, timeout_passed = evaluate_timeout(
                deadline, deadline_tokens, deadline_reuse, control,
                len(tokens), control_reused, cache_stats, after_control)
            score_deadline, score_deadline_reused, score_deadline_stats = (
                stats_around(
                    port, args.request_timeout_s, after_control,
                    lambda: score_timeout_request(
                        port, tokens_csv, args.request_timeout_s, TIMEOUT_MS)))
            score_control, score_control_reused, timeout_stats = stats_around(
                port, args.request_timeout_s, score_deadline_stats,
                lambda: score_timeout_request(
                    port, tokens_csv, args.request_timeout_s,
                    unexpiring_deadline_ms(limits["max_timeout_ms"])))
            score_timeout_result, score_timeout_passed = (
                evaluate_score_timeout(score_deadline, len(tokens),
                                       score_deadline_reused, score_control,
                                       score_control_reused, after_control,
                                       timeout_stats))
            # A cancelled group is a request-shape claim the deadline legs
            # above cannot make: they send one sample, so nothing verifies that
            # a group which dies keeps reporting the samples it never ran.
            group_deadline, group_deadline_reused, group_deadline_stats = (
                stats_around(
                    port, args.request_timeout_s, timeout_stats,
                    lambda: group_timeout_request(
                        port, deadline_tokens_csv,
                        args.request_timeout_s)))
            group_timeout_result, group_timeout_passed = (
                evaluate_group_timeout(
                    group_deadline, deadline_tokens, group_deadline_reused,
                    timeout_stats, group_deadline_stats))
            # Speculative requests run on the serial driver; both transports
            # probe its cancellation path, each in a window of its own.
            spec_deadline = {}
            spec_deadline_reuse = {}
            spec_deadline_stats = group_deadline_stats
            for name, stream in TIMEOUT_TRANSPORTS:
                (spec_deadline[name], spec_deadline_reuse[name],
                 spec_deadline_stats) = stats_around(
                    port, args.request_timeout_s, spec_deadline_stats,
                    lambda: deadline_probe(
                        port, args.request_timeout_s, deadline_tokens_csv,
                        stream=stream, speculative=True))
            spec_timeout_result, spec_timeout_passed = (
                evaluate_speculative_timeout(
                    spec_deadline, deadline_tokens, spec_deadline_reuse,
                    group_deadline_stats, spec_deadline_stats))
            disconnect = disconnect_probe(
                port, tokens_csv, args.request_timeout_s)
            disconnect_stats = wait_counter(
                port, spec_deadline_stats, "cancelled", 1,
                args.request_timeout_s)
            disconnect_reused = (
                disconnect_stats["prefill_cache_reused_tokens"]
                - spec_deadline_stats["prefill_cache_reused_tokens"])
            disconnect_result, disconnect_passed = evaluate_disconnect(
                disconnect, len(tokens), disconnect_reused,
                spec_deadline_stats, disconnect_stats)
            # A queued request only becomes an abandon if the executor is busy
            # right up to the pop; run it after every other probe.
            abandon = abandon_probe(port, tokens_csv, args.request_timeout_s,
                                    disconnect_stats)
            abandon_stats = read_stats(port, args.request_timeout_s)
            abandon_result, abandon_passed = evaluate_abandon(
                abandon, disconnect_stats, abandon_stats)
            # Prefix reuse needs a longer prompt whose first part is the cached
            # parity prompt. It runs last so its extra cache entry cannot
            # disturb the exact-hit accounting above; its own counters are a
            # delta against the snapshot taken here.
            prefix_tokens = prefix_prompt(tokens)
            prefix_result_raw = server_generation(
                port, bench.token_csv(prefix_tokens), args.max_new_tokens,
                args.request_timeout_s)
            prefix_stats = read_stats(port, args.request_timeout_s)
            # Prefix adoption has two implementations: the interleaving driver
            # clones a source (non-speculative /generate, stream and n>1 ride
            # it), and the serial acquire path prefills from a prefix and
            # writes the extended prompt back (/score, speculative). The leg
            # above covers the first; this one covers the second, or the
            # scorer's adoption would be unpriced. Its suffix starts after the
            # generate leg's, so the entry that leg stored is not an exact hit:
            # each adopts the parity prompt through its own acquire.
            score_prefix_tokens = prefix_prompt(tokens,
                                                max(prefix_tokens) + 1)
            score_prefix_raw, _, score_prefix_stats = stats_around(
                port, args.request_timeout_s, prefix_stats,
                lambda: server_scores(
                    port, bench.token_csv(score_prefix_tokens),
                    [bench.token_csv(SCORE_PREFIX_CONTINUATION)],
                    args.request_timeout_s))
            # The interim-response leg reuses the parity prompt, so it would
            # count as one more exact cache hit; it runs after the cache and
            # delta accounting, before the at-rest snapshot.
            expect_continue_result, expect_continue_passed = (
                # One token is enough: the leg is about the interim response,
                # not the decode budget.
                expect_continue_probe(port, tokens_csv, 1,
                                      args.request_timeout_s))
            # The connection cap is the server's memory ceiling; fill it and
            # require a 503 rather than an accepted thread per client. Runs
            # before the at-rest snapshot so its rejection is in that readout;
            # the snapshot cannot reuse prefix_stats, which predates the probe.
            connections_before = read_stats(port, args.request_timeout_s)
            connections_result, connections_passed = connection_limit_probe(
                port, caps["transport"], args.request_timeout_s)
            # The accept loop counts the refusal before it writes the 503, so
            # one read after the probe sees it; a rejection that landed on a
            # fill socket instead is counted earlier still. A transport failure
            # measured nothing, so no delta is reported.
            if connections_result["http_status"] is not None:
                connections_stats, connections_stats_passed = (
                    evaluate_connection_count(
                        connections_before,
                        read_stats(port, args.request_timeout_s)))
                connections_result["stats"] = connections_stats
                connections_passed = (connections_passed
                                      and connections_stats_passed)
            # /model advertises the executor's shape; filling its queue forces
            # both the scheduling readout and the refusal path. It drains every
            # socket it opens, so the at-rest snapshot after it still sees a
            # quiet server. The gate's own --max-concurrency is what the
            # measurement is against: at the default 1 the queue drains one
            # task at a time, and the sampled active count is 1.
            rejection_before = read_stats(port, args.request_timeout_s)
            rejection_result, rejection_passed = rejection_probe(
                port, tokens_csv, caps["executor"], rejection_before,
                args.request_timeout_s)
            # Keep-alive framing is independent of the connection cap: several
            # requests on one fd must each be length-delimited. Runs before the
            # at-rest snapshot so its admission is in that readout.
            # The server must reclaim an idle keep-alive slot at its advertised
            # timeout; otherwise those slots count against the connection cap
            # until the read timeout.
            idle_result, idle_passed = idle_reclaim_probe(
                port, idle_timeout_ms, args.request_timeout_s)
            reuse_before = read_stats(port, args.request_timeout_s)
            # Each leg owns its /stats window: keep-alive's reuse claim covers
            # its own three requests, and the snapshot that closes it opens the
            # stream frame's, so neither leg's delta can absorb the other's.
            (keepalive_result, keepalive_passed), _, after_keepalive = (
                stats_around(
                    port, args.request_timeout_s, reuse_before,
                    lambda: keepalive_probe(
                        port, tokens_csv, args.request_timeout_s)))
            # An SSE response has no Content-Length, so only the closing
            # connection delimits it; urllib hides that from every other leg.
            # The probe replays the cached parity prompt, so the window it runs
            # in is also the reuse its account must report.
            stream_frame_raw, stream_frame_reused, after_frame = stats_around(
                port, args.request_timeout_s, after_keepalive,
                lambda: stream_frame_probe(
                    port, tokens_csv, args.request_timeout_s))
            stream_frame_result, stream_frame_passed = evaluate_stream_frame(
                stream_frame_raw, len(tokens), stream_frame_reused)
            # Three requests leave in one write, so the handler's buffer holds
            # the next one when it answers the current. Both generations replay
            # the cached parity prompt, so this window's reuse is theirs.
            pipeline_raw, pipeline_reused, after_pipeline = stats_around(
                port, args.request_timeout_s, after_frame,
                lambda: pipeline_probe(port, tokens_csv, args.max_new_tokens,
                                       args.request_timeout_s))
            # The verdict waits for the CLI dump below: the two replies must
            # replay the reference, not merely agree with each other.
            # Reconciliation must hold while a generation is running, not only
            # at rest; TaskQueue counts admission, handoff, and dequeue under
            # one lock, which is what makes it exact.
            live_result, live_passed = live_snapshot_probe(
                port, tokens_csv, args.request_timeout_s)
            # Reuse is observed, not inferred from "no error": the server
            # counts each request after the first on a connection, so three
            # requests on one connection leave exactly two behind.
            keepalive_stats, stats_passed = stats_record(
                reuse_before, after_keepalive,
                {"requests_reused": len(KEEPALIVE_ROUTES) - 1})
            keepalive_result["stats"] = keepalive_stats
            keepalive_passed = keepalive_passed and stats_passed
            # The version's default policy, and that an explicit Connection
            # header overrides it. Taught without a task: /health answers on
            # the connection thread, so a keeping connection is reusable and a
            # closing one ends at EOF regardless of what the executor is doing.
            version_result, version_passed = http_version_probe(
                port, args.request_timeout_s)
            # The at-rest telemetry readout covers every probe above; the
            # shutdown leg runs after it, with no further /stats since the
            # server is exiting.
            telemetry_stats = read_stats_at_rest(port, args.request_timeout_s)
            telemetry_metrics = read_metrics(port, args.request_timeout_s)
            # Destroys this server lifetime: signal with work queued and
            # require it to stop accepting, drain, and exit 0.
            shutdown = shutdown_probe(port, process, tokens_csv,
                                      args.request_timeout_s, telemetry_stats)
        finally:
            bench.stop_server(process)
        # Reclamation off must still wait for a client that has not sent yet,
        # and answer it. Its own lifetime: the flag is a startup option, and
        # the main lifetime's idle_reclaim leg asserts the opposite shape.
        pending_port = bench.free_port()
        pending_process, _ = bench.start_server(
            server_command(pending_port, 1) + ["--idle-timeout-ms", "0"],
            pending_port, args.startup_timeout_s, "instinct-server-")
        try:
            pending_result, pending_passed = pending_request_probe(
                pending_port, idle_timeout_ms, args.request_timeout_s)
        finally:
            bench.stop_server(pending_process)
        # Interleaving needs two live sequences, which the default lifetime
        # (max_concurrency 1) deliberately does not have: another lifetime
        # starts the same binary at 2. One extra model load, and the main
        # lifetime's cache accounting stays untouched.
        interleave_long = bench.token_csv(
            bench.range_prompt_tokens(INTERLEAVE_PROMPT_START,
                                      INTERLEAVE_LONG_TOKENS))
        interleave_short = bench.token_csv(
            bench.range_prompt_tokens(INTERLEAVE_PROMPT_START
                                      + INTERLEAVE_LONG_TOKENS,
                                      INTERLEAVE_SHORT_TOKENS))
        # The mixed-traffic leg runs in this lifetime too, and on its own
        # token range: it starts the executor's two owners at once (interleaved
        # sequences beside a deferred serial task) and reads the reconciliation
        # identity across every handoff. Its /score and group requests count
        # only here, where nothing else is watching the counters.
        mixed_long = bench.token_csv(bench.range_prompt_tokens(
            MIXED_PROMPT_START, MIXED_LONG_TOKENS))
        mixed_short = bench.token_csv(bench.range_prompt_tokens(
            MIXED_PLAIN_PROMPT_START, MIXED_PLAIN_TOKENS))
        interleave_port = bench.free_port()
        interleave_process, _ = bench.start_server(
            server_command(interleave_port, INTERLEAVE_CONCURRENCY),
            interleave_port, args.startup_timeout_s, "instinct-server-")
        try:
            mixed = mixed_traffic_probe(interleave_port, mixed_long,
                                        mixed_short, args.request_timeout_s)
            interleave_probe_result = interleaving_probe(
                interleave_port, interleave_long, interleave_short,
                args.request_timeout_s)
        finally:
            bench.stop_server(interleave_process)
        cli_interleave = {
            name: cli_tokens(cli_binary, args.model, csv,
                             INTERLEAVE_MAX_NEW_TOKENS, args.backend,
                             args.prefill_chunk, args.request_timeout_s)
            for name, csv in (("long", interleave_long),
                              ("short", interleave_short))
        }
        interleave_result, interleave_passed = evaluate_interleaving(
            interleave_probe_result, INTERLEAVE_CONCURRENCY, cli_interleave)
        mixed_result, mixed_passed = evaluate_mixed_traffic(mixed)
        cli_stream, cli_candidates, cli_group = cli_dumps(
            cli_binary, args.model, tokens_csv, args.max_new_tokens,
            score_csvs, args.backend, args.prefill_chunk,
            args.request_timeout_s, samples=samples)
        cli_prefix = cli_tokens(cli_binary, args.model,
                                bench.token_csv(prefix_tokens),
                                args.max_new_tokens, args.backend,
                                args.prefill_chunk, args.request_timeout_s)
        # The CLI's frames for the scoring prompt; the one-token greedy dump it
        # also writes is a byproduct this leg ignores.
        _, [cli_score_prefix], _ = cli_dumps(
            cli_binary, args.model, bench.token_csv(score_prefix_tokens), 1,
            [bench.token_csv(SCORE_PREFIX_CONTINUATION)], args.backend,
            args.prefill_chunk, args.request_timeout_s)
        mtp_modes = {name for name, _, speculative in TRANSPORTS if speculative}
        modes, passed = evaluate_transports(server_streams, cli_stream,
                                            args.max_new_tokens, mtp_modes,
                                            len(tokens), transport_reuse)
        pipeline_result, pipeline_passed = evaluate_pipeline(
            pipeline_raw, cli_stream, len(tokens), pipeline_reused,
            after_frame, after_pipeline)
        score_result = None
        if score_csvs and passed:
            score_result, score_passed = evaluate_score_run(
                server_logprobs, server_batch, cli_candidates, len(tokens),
                score_reuse, batch_reuse)
            passed = passed and score_passed
        samples_result = None
        if samples is not None and passed:
            samples_result, samples_passed = evaluate_samples(
                group_streams, cli_group, len(tokens), group_reuse)
            passed = passed and samples_passed
        control_result = None
        if samples is not None and passed:
            control_result, control_passed = evaluate_samples(
                control_streams, [cli_stream] * len(control_streams.streams),
                len(tokens), control_reuse)
            passed = passed and control_passed
        termination_result = None
        if termination is not None:
            # The termination probes were built from the server's greedy
            # prefix; anchor the expected stream to the CLI reference.
            termination_result, termination_passed = evaluate_termination(
                termination, cli_stream[:len(prefix)], len(tokens),
                termination_reuse)
            passed = passed and termination_passed
        processors_result = None
        if processors is not None:
            processors_result, processors_passed = evaluate_logit_processors(
                processors, greedy[0], greedy[:2], len(tokens),
                processor_reuse)
            passed = passed and processors_passed
        passed = passed and spec_stats_passed
        passed = passed and timeout_passed
        passed = passed and score_timeout_passed
        passed = passed and group_timeout_passed
        passed = passed and group_term_passed
        passed = passed and spec_timeout_passed
        passed = passed and disconnect_passed
        passed = passed and abandon_passed
        passed = passed and error_passed
        passed = passed and cache_passed
        prefix_result, prefix_passed = evaluate_prefix_hit(
            prefix_result_raw, cli_prefix, prefix_tokens, abandon_stats,
            prefix_stats)
        passed = passed and prefix_passed
        score_prefix_result, score_prefix_passed = evaluate_score_prefix_hit(
            score_prefix_raw, cli_score_prefix, score_prefix_tokens,
            prefix_stats, score_prefix_stats)
        passed = passed and score_prefix_passed
        telemetry_result, telemetry_passed = evaluate_telemetry(
            telemetry_stats, telemetry_metrics)
        passed = passed and telemetry_passed
        passed = passed and connections_passed
        passed = passed and idle_passed
        passed = passed and pending_passed
        passed = passed and keepalive_passed
        passed = passed and version_passed
        passed = passed and stream_frame_passed
        passed = passed and pipeline_passed
        passed = passed and live_passed
        passed = passed and rejection_passed
        passed = passed and expect_continue_passed
        passed = passed and chat_passed
        identity_result, identity_passed = evaluate_server_identity(
            model_info, server_build)
        passed = passed and identity_passed
        shutdown_result, shutdown_passed = evaluate_shutdown(shutdown)
        passed = passed and shutdown_passed
        passed = passed and interleave_passed
        passed = passed and mixed_passed
        result = {
            "schema": "instinct-server-parity.v55",
            "created_at": bench.utc_now(),
            "code": code,
            "model": {"path": str(args.model), "sha256": model_sha},
            "hardware": hardware,
            "server_build": server_build,
            "cli_build": bench.build_info(cli_binary, None),
            "backend": args.backend,
            "prompt_tokens": len(tokens),
            "max_new_tokens": args.max_new_tokens,
            "prefill_chunk": args.prefill_chunk,
            "status": "pass" if passed else "fail",
            "transports": modes,
            "cache": cache_result,
            "errors": error_result,
            "cli_tokens": cli_stream,
            "server_log": log_path,
        }
        config_text = bench.kv_cache_config_text(
            getattr(args, "kv_cache_config", None))
        if config_text is not None:
            result["kv_cache_config"] = config_text
        if score_result is not None:
            result["score"] = score_result
        result["speculative_stats"] = spec_stats_result
        if termination_result is not None:
            result["termination"] = termination_result
        if processors_result is not None:
            result["logit_processors"] = processors_result
        result["timeout"] = timeout_result
        result["score_timeout"] = score_timeout_result
        result["group_timeout"] = group_timeout_result
        result["group_termination"] = group_term_result
        result["speculative_timeout"] = spec_timeout_result
        result["disconnect"] = disconnect_result
        result["abandon"] = abandon_result
        result["prefix_hit"] = prefix_result
        result["score_prefix_hit"] = score_prefix_result
        if large_prompt is not None:
            result["large_prompt"] = large_prompt
        result["connections"] = connections_result
        result["keepalive"] = keepalive_result
        result["http_version"] = version_result
        result["stream_frame"] = stream_frame_result
        result["pipeline"] = pipeline_result
        result["live_snapshot"] = live_result
        result["rejection"] = rejection_result
        result["idle_reclaim"] = idle_result
        result["pending_request"] = pending_result
        result["chat"] = chat_result
        result["interleaving"] = interleave_result
        result["mixed_traffic"] = mixed_result
        result["server_identity"] = identity_result
        result["config_echo"] = echo_result
        result["expect_continue"] = expect_continue_result
        result["telemetry"] = telemetry_result
        result["shutdown"] = shutdown_result
        if samples_result is not None:
            samples_result["scope"] = "truncation-only"
            samples_result["config"] = samples
            samples_result["top_k_control"] = control_result
            result["samples"] = samples_result
        out = args.out or (bench.DEFAULT_RESULTS /
                           f"server-parity-{bench.utc_stamp()}.json")
        bench.write_json(out, result)
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code

    print(f"readout: {out}")
    print(f"status={'pass' if passed else 'fail'}")
    print(f"  speculative counters: {spec_stats_result['status']} "
          f"generations {spec_stats_result['speculative_generations_delta']}"
          f"/{spec_stats_result['expected_generations']} "
          f"drafts {spec_stats_result['speculative_drafts_delta']}"
          f"/{spec_stats_result['expected_drafts']} "
          f"accepted {spec_stats_result['speculative_accepted_delta']}"
          f"/{spec_stats_result['expected_accepted']}")
    for name, mode in modes.items():
        print(f"  {name}: matched_prefix "
              f"{mode['matched_prefix']}/{args.max_new_tokens} "
              f"{mode['status']}")
    if score_result is not None:
        for index, candidate in enumerate(score_result["candidates"]):
            single = candidate["single"]
            text = (f"  score[{index}]: single="
                    f"{single['max_abs_diff']} {single['status']}")
            if candidate["batch"] is not None:
                batch = candidate["batch"]
                text += (f" batch={batch['max_abs_diff']} "
                         f"{batch['status']}")
            print(text + counters_text(candidate["counters"]))
        if "batch_counters" in score_result:
            print("  score batch" +
                  counters_text(score_result["batch_counters"]))
    if samples_result is not None:
        for candidate in samples_result["candidates"]:
            print(f"  sample[{candidate['index']}]: matched_prefix "
                  f"{candidate['matched_prefix']}/{args.max_new_tokens} "
                  f"{candidate['status']}")
        print(f"  sample top_k=1 control: "
              f"{samples_result['top_k_control']['status']}")
        # The timings claim is separate from token equality, so a run that
        # fails only here must not print nothing but `pass` lines.
        print(f"  sample timings: prompt {samples_result['timings']['prompt_n']}"
              f"+{samples_result['timings']['cache_n']}"
              f" predicted {samples_result['timings']['predicted_n']} "
              f"{samples_result['timings']['status']}")
    if termination_result is not None:
        for name, case in termination_result["cases"].items():
            print(f"  termination[{name}]: finish={case['finish_reason']} "
                  f"tokens {case['tokens']} {case['status']}")
    if processors_result is not None:
        for name, case in processors_result["cases"].items():
            print(f"  logit_processors[{name}]: tokens {case['tokens']} "
                  f"expected {case['expected']} {case['status']}")
    for name, case in timeout_result["cases"].items():
        print(f"  timeout[{name}]: {case['finish_reason']} "
              f"tokens {len(case['tokens'])} prompt {case['prompt_n']}"
              f"+{case['cache_n']} {case['status']}")
    for name, case in score_timeout_result["cases"].items():
        print(f"  score_timeout[{name}]: cancelled={case['cancelled']} "
              f"logprobs {len(case['logprobs'])} prompt {case['prompt_n']}"
              f"+{case['cache_n']} {case['status']}")
    shape = group_timeout_result["cases"]["shape"]
    print(f"  group_timeout: samples={shape['results']}/"
          f"{shape['expected_results']} {group_timeout_result['status']}")
    print(f"  group_termination: stopped {group_term_result['stopped_samples']}"
          f"/{len(group_term_result['cases'])} on token "
          f"{group_term_result['target']} "
          f"(reference {group_term_result['reference']}) "
          f"{group_term_result['status']}")
    for name, case in spec_timeout_result["cases"].items():
        print(f"  speculative_timeout[{name}]: "
              f"finish={case['finish_reason']} "
              f"drafts={case['speculative_drafts']} "
              f"accepted={case['speculative_accepted']} {case['status']}")
    print(f"  disconnect: saw_token={disconnect_result['saw_token']} "
          f"finish={disconnect_result['finish_reason']} "
          f"prompt {disconnect_result['prompt_n']}"
          f"+{disconnect_result['cache_n']} {disconnect_result['status']}")
    print(f"  abandon: "
          f"abandoned={abandon_result['stats']['queue_abandoned_delta']} "
          f"finish={abandon_result['blocker_finish']} "
          f"{abandon_result['status']}")
    failed = [name for name, case in error_result["cases"].items()
              if case["status"] == "fail"]
    print(f"  errors: {error_result['status']}"
          + (f" (fail: {', '.join(failed)})" if failed else ""))
    print(f"  cache: hits {cache_result['prefill_cache_hits']} "
          f"misses {cache_result['prefill_cache_misses']} "
          f"entries {cache_result['prefill_cache_entries']} "
          f"{cache_result['status']}")
    print(f"  prefix_hit: reused {prefix_result['reused_tokens']}"
          f"/{prefix_result['prompt_tokens']} "
          f"matched_prefix {prefix_result['matched_prefix']}"
          f"/{args.max_new_tokens} {prefix_result['status']}")
    print(f"  score_prefix_hit: reused {score_prefix_result['reused_tokens']}"
          f"/{score_prefix_result['prompt_tokens']} "
          f"{score_prefix_result['counters']['status']} "
          f"{score_prefix_result['status']}")
    print(f"  body_limit: cap {max_body_bytes} (legacy {LEGACY_BODY_CAP}) "
          f"over={body_limits[0]['http_status']} "
          f"at={body_limits[1]['http_status']}")
    print(f"  header_limit: cap {max_header_bytes} "
          f"at={header_limits[0]['http_status']} "
          f"over={header_limits[1]['http_status']} "
          f"unterminated={header_limits[2]['http_status']}")
    if large_prompt is not None:
        print(f"  large_prompt: {large_prompt['body_bytes']} bytes "
              f"{large_prompt['prompt_tokens']} tokens "
              f"finish={large_prompt['finish_reason']} "
              f"{large_prompt['status']}")
    print(f"  server_identity: {identity_result['commit']} "
          f"dirty={identity_result['dirty']} {identity_result['status']}")
    print(f"  config_echo: {len(echo_result['echo'])} fields "
          f"{echo_result['status']}")
    print(f"  expect_continue: interim {expect_continue_result['interim_status']} "
          f"final {expect_continue_result['http_status']} "
          f"unsupported {expect_continue_result['unsupported']} "
          f"{expect_continue_result['status']}")
    print(f"  chat: im_start {chat_result['im_start_token']} "
          f"im_end {chat_result['im_end_token']} {chat_result['status']}")
    print(f"  pending_request: reclamation off, waited "
          f"{pending_result['delay_ms']} ms (past the {idle_timeout_ms} ms "
          f"default) -> {pending_result['http_status']} "
          f"{pending_result['status']}")
    print(f"  idle_reclaim: {idle_result['idle_ms']} ms -> silent "
          f"{idle_result['silent_ms']} ms, after request "
          f"{idle_result['after_request_ms']} ms {idle_result['status']}")
    print(f"  live_snapshot: {live_result['samples']} samples "
          f"in_flight={live_result['in_flight']} "
          f"deficit={live_result['deficit_samples']} "
          f"surplus={live_result['surplus_samples']} "
          f"{live_result['status']}")
    print(f"  stream_frame: connection={stream_frame_result['connection']} "
          f"length={stream_frame_result['content_length']} "
          f"{stream_frame_result['status']}")
    print(f"  pipeline: order={pipeline_result['expected_order']} "
          f"reuse={pipeline_result.get('window_reused_tokens')} "
          f"{pipeline_result['status']}")
    print(f"  keepalive: {keepalive_result['statuses']} "
          f"content_length={keepalive_result['content_length']} "
          f"reuses={keepalive_result['stats']['requests_reused_delta']} "
          f"{keepalive_result['status']}")
    print(f"  http_version: "
          + ", ".join(f"{name}={case['status']}"
                      for name, case in version_result["cases"].items())
          + f" {version_result['status']}")
    rejected = (connections_result.get("stats") or {}).get(
        "connections_rejected_delta")
    print(f"  connections: cap {connections_result['max_connections']} "
          f"over={connections_result['http_status']} "
          f"rejected {rejected} {connections_result['status']}")
    print(f"  rejection: queued {rejection_result['fill_depth']}/"
          f"{rejection_result['max_queued']} active "
          f"{rejection_result['sampled_active']}/"
          f"{rejection_result['max_concurrency']} -> "
          f"{rejection_result['http_status']} rejected+"
          f"{rejection_result['stats']['queue_rejected_delta']} "
          f"admitted={rejection_result['admitted']} "
          f"{rejection_result['status']}")
    print(f"  telemetry: requests {telemetry_result['requests']} = "
          f"accounted {telemetry_result['accounted']} "
          f"metrics {telemetry_result['metrics']['samples']} samples "
          f"{telemetry_result['status']}")
    print(f"  interleaving: ttft {interleave_result['ttft_ms']} ms "
          f"long {interleave_result['long_ms']} ms, peak active "
          f"{interleave_result['peak_active']}/"
          f"{interleave_result['max_concurrency']}, "
          f"{interleave_result['status']}")
    print(f"  mixed_traffic: {mixed_result['queued_kinds']} peak active "
          f"{mixed_result['peak_active']} queue {mixed_result['peak_queue']} "
          f"deficit {mixed_result['deficit_samples']} "
          f"{mixed_result['status']}")
    print(f"  shutdown: queued {shutdown_result['queued']} "
          f"replies {len(shutdown_result['replies'])}"
          f"/{SHUTDOWN_REQUESTS} exit {shutdown_result['exit_code']} "
          f"{shutdown_result['status']}")
    return bench.EXIT_OK if passed else bench.EXIT_REGRESSION


if __name__ == "__main__":
    sys.exit(main())
