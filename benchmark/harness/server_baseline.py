#!/usr/bin/env python3
"""Burst throughput and memory readout for OpenAI-compatible baselines.

Starts an engine server with the given command, sends one burst of
`--concurrency` greedy token-ID requests per concurrency point, and records
aggregate throughput plus peak process-tree VRAM/RSS. Supports vLLM and
SGLang servers that expose `/v1/completions` (extra engine flags pass through
with repeated `--server-arg`).

Usage:
  server_baseline.py --engine vllm --server <vllm-bin> --model <gguf> \\
      --concurrency 2,4,8,16 --out readout.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402


def parse_concurrency(text: str) -> list[int]:
    try:
        values = sorted(set(bench.parse_csv_tokens(text)))
    except ValueError:
        raise argparse.ArgumentTypeError("concurrency list must be integers")
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("concurrency values must be positive")
    return values


def completions_sample(url: str, timeout_s: float, body: bytes) -> dict:
    wall_s, payload = bench.http_json(
        url, timeout_s, body, headers={"Content-Type": "application/json"})
    choices = payload.get("choices") or []
    if not choices:
        bench.fail("baseline response has no choices", bench.EXIT_PARTIAL)
    usage = payload.get("usage") or {}
    tokens = usage.get("completion_tokens")
    if tokens is None:
        tokens = payload.get("output_tokens")
    if not isinstance(tokens, int):
        bench.fail("baseline response carries no completion token count",
                   bench.EXIT_PARTIAL)
    return {"wall_s": wall_s, "timings": {"predicted_n": tokens}}


def completion_body(model_name: str, tokens: list[int],
                    max_new_tokens: int) -> bytes:
    return json.dumps({
        "model": model_name,
        "prompt": tokens,
        "max_tokens": max_new_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
    }).encode()


def server_command(args, port: int) -> list[str]:
    if args.engine == "vllm":
        command = [str(args.server), "serve", str(args.model),
                   "--served-model-name", args.model_name,
                   "--no-enable-prefix-caching",
                   "--host", "127.0.0.1", "--port", str(port)]
    else:
        command = [str(args.server), "-m", "sglang.launch_server",
                   "--model-path", str(args.model),
                   "--served-model-name", args.model_name,
                   "--disable-radix-cache",
                   "--host", "127.0.0.1", "--port", str(port)]
    return command + list(args.server_arg)


def run_point(args, concurrency: int, hardware: dict) -> dict:
    port = args.port or bench.free_port()
    command = server_command(args, port)
    process, log_path = bench.start_server(
        command, port, args.startup_timeout_s, f"{args.engine}-server-")
    sampler = bench.memory_sampler(process.pid, hardware)
    try:
        tokens = list(range(1, args.prompt_tokens + 1))
        body = completion_body(args.model_name, tokens, args.max_new_tokens)
        requests = [
            bench.BurstRequest(path="/v1/completions", body=body,
                               client=completions_sample,
                               label=str(index))
            for index in range(concurrency)
        ]
        result = bench.run_burst(port, requests, args.request_timeout_s,
                                 gauge=None)
        for sample in result.samples:
            if sample["timings"]["predicted_n"] != args.max_new_tokens:
                bench.fail(
                    f"baseline replied {sample['timings']['predicted_n']} "
                    f"tokens, expected {args.max_new_tokens}",
                    bench.EXIT_PARTIAL)
        memory = sampler.stop()
        return {
            "concurrency": concurrency,
            "requests_per_s": result.requests_per_s,
            "burst_wall_s": result.burst_wall_s,
            "decode_tokens_per_s": result.requests_per_s * args.max_new_tokens,
            "peak_device_bytes": memory["peak_device_bytes"],
            "max_rss_kb": memory["max_rss_kb"],
            "memory_samples": memory["samples"],
            "log": log_path,
        }
    finally:
        sampler.stop()
        bench.stop_server(process)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("vllm", "sglang"), required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-name", default="model")
    parser.add_argument("--server-arg", action="append", default=[],
                        help="extra server flag (repeatable)")
    parser.add_argument("--concurrency", type=parse_concurrency,
                        default=[2, 4, 8])
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--startup-timeout-s", type=float, default=600.0)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        hardware = bench.hardware_info()
        bench.check_gpu_idle(hardware)
        points = []
        for concurrency in args.concurrency:
            point = run_point(args, concurrency, hardware)
            points.append(point)
            peak = point["peak_device_bytes"]
            print(f"{args.engine} c={concurrency}: "
                  f"{point['requests_per_s']:.2f} req/s "
                  f"peak_device={peak} max_rss_kb={point['max_rss_kb']}",
                  file=sys.stderr)
        payload = {
            "schema": "instinct-server-baseline.v1",
            "created_at": bench.utc_now(),
            "protocol": "server_compare-burst",
            "engine": args.engine,
            "server": str(args.server),
            "code": bench.git_info(),
            "model": {"path": str(args.model),
                      "sha256": bench.model_sha256(args.model)},
            "hardware": hardware,
            "prompt_tokens": args.prompt_tokens,
            "max_new_tokens": args.max_new_tokens,
            "command": server_command(args, 0),
            "points": points,
        }
        errors = bench.schema_errors(
            payload, bench.ROOT / "contract" / "schema" /
            "instinct-server-baseline.v1.json", "server baseline")
        if errors:
            bench.fail("; ".join(errors[:5]), bench.EXIT_REGRESSION)
        bench.write_json(args.out, payload)
        return 0
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code


if __name__ == "__main__":
    sys.exit(main())
