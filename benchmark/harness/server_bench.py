#!/usr/bin/env python3
"""Exploratory HTTP readout for the token-ID server and its prompt cache.

Starts `instinct-server`, drives a repeat/alternate prompt workload over HTTP,
and records wall time plus the cache counters from `/stats`. This is not a
gate; see docs/design/19-perf-readout.md for the readout policy.

Example:
  python3 benchmark/harness/server_bench.py --model <gguf> \\
      --prompt-tokens 1024 --requests 6 --pattern alternate --compare-cache
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DEFAULT_SERVER = bench.ROOT / "build-cuda-release" / "inference" / "instinct-server"
DEFAULT_CACHE_TOKENS = 32768


def generate_body(tokens: str, max_new_tokens: int, samples: int) -> str:
    # The token-ID protocol does not percent-decode; keep commas literal.
    return (f"tokens={tokens}&max_new_tokens={max_new_tokens}"
            f"&temperature={1 if samples > 1 else 0}&n={samples}")


def http_request(url: str, timeout: float, body: bytes | None = None) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url, data=body, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _log_tail(log_path: str) -> str:
    try:
        return Path(log_path).read_text(encoding="utf-8", errors="replace")[-800:]
    except OSError:
        return ""


def wait_health(port: int, deadline_s: float, process, log_path: str) -> None:
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            bench.fail(f"server exited before health: {_log_tail(log_path)}",
                       bench.EXIT_SKIP)
        try:
            status, _ = http_request(f"http://127.0.0.1:{port}/health", 1.0)
            if status == 200:
                if process.poll() is not None:
                    bench.fail("server exited after health",
                               bench.EXIT_SKIP)
                return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.25)
    bench.fail(f"server on port {port} did not become healthy: {_log_tail(log_path)}",
               bench.EXIT_SKIP)


def read_stats(port: int) -> dict:
    status, body = http_request(f"http://127.0.0.1:{port}/stats", 5.0)
    if status != 200:
        bench.fail(f"/stats returned {status}", bench.EXIT_PARTIAL)
    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        bench.fail(f"invalid /stats JSON: {error}", bench.EXIT_PARTIAL)


def check_gpu_idle(hardware: dict) -> None:
    nvml = bench.NvmlMemory([gpu["index"] for gpu in hardware["gpus"]])
    busy = nvml.processes()
    if busy is None:
        bench.fail("NVML cannot enumerate compute processes", bench.EXIT_SKIP)
    if busy:
        detail = ", ".join(
            f"gpu {item['gpu_index']} pid {item['pid']} "
            f"({item['used_bytes'] / bench.MIB:.0f} MiB)"
            if item["used_bytes"] is not None
            else f"gpu {item['gpu_index']} pid {item['pid']} (unknown MiB)"
            for item in busy)
        bench.fail(f"GPU is busy: {detail}", bench.EXIT_NOISY)


def run_variant(args, cache_tokens: int, prompt_a: str, prompt_b: str,
                port: int, hardware: dict) -> dict:
    check_gpu_idle(hardware)
    command = [
        str(args.server), "--model", str(args.model), "--backend", args.backend,
        "--port", str(port), "--prefill-cache-tokens", str(cache_tokens),
        "--prefill-chunk", str(args.prefill_chunk),
    ]
    log = tempfile.NamedTemporaryFile(prefix="instinct-server-", suffix=".log",
                                      delete=False)
    log_path = log.name
    child_env = os.environ.copy()
    child_env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    with log:
        process = subprocess.Popen(command, stdout=log,
                               stderr=subprocess.STDOUT,
                               env=child_env)
    try:
        wait_health(port, args.startup_timeout_s, process, log_path)
        initial = read_stats(port)
        previous = initial
        samples = []
        for index in range(args.requests):
            tokens = prompt_a if args.pattern == "repeat" or index % 2 == 0 else prompt_b
            body = generate_body(tokens, args.max_new_tokens, args.n).encode()
            started = time.monotonic()
            status, response = http_request(
                f"http://127.0.0.1:{port}/generate", args.request_timeout_s, body)
            elapsed = time.monotonic() - started
            if status != 200:
                bench.fail(f"request {index} returned {status}: {response[:200]!r}",
                           bench.EXIT_PARTIAL)
            current = read_stats(port)
            hits = current["prefill_cache_hits"] - previous["prefill_cache_hits"]
            misses = (current["prefill_cache_misses"] -
                      previous["prefill_cache_misses"])
            if cache_tokens == 0:
                tag = "uncached"
            elif hits + misses == 1:
                tag = "hit" if hits else "miss"
            else:
                bench.fail(f"request {index} cache delta hits={hits} misses={misses}",
                           bench.EXIT_PARTIAL)
            samples.append({"time_s": elapsed, "cache": tag})
            previous = current
        after = read_stats(port)
        hit_times = [s["time_s"] for s in samples if s["cache"] == "hit"]
        miss_times = [s["time_s"] for s in samples if s["cache"] == "miss"]
        uncached_times = [s["time_s"] for s in samples if s["cache"] == "uncached"]
        hits = after["prefill_cache_hits"] - initial["prefill_cache_hits"]
        misses = after["prefill_cache_misses"] - initial["prefill_cache_misses"]
        observed = after["requests"] - initial["requests"]
        if observed != args.requests:
            bench.fail(f"observed {observed} requests, expected {args.requests}",
                       bench.EXIT_PARTIAL)
        return {
            "cache_tokens": cache_tokens,
            "cache_enabled": cache_tokens != 0,
            "samples": samples,
            "hit_stats": bench.median_mad(hit_times),
            "miss_stats": bench.median_mad(miss_times),
            "uncached_stats": bench.median_mad(uncached_times),
            "prefill_cache_hits": hits,
            "prefill_cache_misses": misses,
            "hit_rate": (hits / (hits + misses)) if (hits + misses) else None,
            "requests_observed": observed,
            "log": log_path,
        }
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", default="cuda", choices=("cuda",))
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=1)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--pattern", choices=("repeat", "alternate"),
                        default="alternate")
    parser.add_argument("--cache-tokens", type=int,
                        default=DEFAULT_CACHE_TOKENS,
                        help="cache budget per variant")
    parser.add_argument("--compare-cache", action="store_true",
                        help="run cache disabled (0) and the --cache-tokens budget")
    parser.add_argument("--port", type=int, default=18180)
    parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if (args.requests <= 0 or args.prompt_tokens <= 0 or args.n <= 0 or
            args.prefill_chunk <= 0):
        parser.error("requests, prompt-tokens, n, and prefill-chunk must be positive")
    if not args.server.is_file():
        parser.error(f"server not found: {args.server}")
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")

    try:
        hardware = bench.hardware_info()
        check_gpu_idle(hardware)
        code = bench.git_info()
        model_sha = bench.model_sha256(args.model)
        build = bench.build_info(args.server, None)
        prompt_a = bench.token_csv(bench.prompt_tokens(
            {"kind": "range", "start": 1, "count": args.prompt_tokens}))
        prompt_b = bench.token_csv(bench.prompt_tokens(
            {"kind": "range", "start": 2, "count": args.prompt_tokens}))
        budgets = ([0, args.cache_tokens] if args.compare_cache
                   else [args.cache_tokens])
        variants = [
            run_variant(args, budget, prompt_a, prompt_b, args.port + offset,
                        hardware)
            for offset, budget in enumerate(budgets)
        ]
        result = {
            "schema": "instinct-server-readout.v1",
            "created_at": bench.utc_now(),
            "code": code,
            "model": {"path": str(args.model), "sha256": model_sha},
            "backend": args.backend,
            "build": build,
            "hardware": hardware,
            "prompt_tokens": args.prompt_tokens,
            "max_new_tokens": args.max_new_tokens,
            "n": args.n,
            "prefill_chunk": args.prefill_chunk,
            "temperature": 1 if args.n > 1 else 0,
            "seed": 0,
            "stream": False,
            "pattern": args.pattern,
            "requests": args.requests,
            "variants": variants,
        }
        out = args.out or (bench.DEFAULT_RESULTS /
                           f"server-{bench.utc_stamp()}.json")
        bench.write_json(out, result)
        print(f"readout: {out}")
        for variant in variants:
            def fmt(stats):
                return "n/a" if stats["median"] is None else f"{stats['median']:.3f}s"
            print(f"  cache={variant['cache_tokens']:>5} "
                  f"hit={fmt(variant['hit_stats'])} "
                  f"miss={fmt(variant['miss_stats'])} "
                  f"uncached={fmt(variant['uncached_stats'])} "
                  f"hit_rate={variant['hit_rate']}")
        return bench.EXIT_OK
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code


if __name__ == "__main__":
    sys.exit(main())
