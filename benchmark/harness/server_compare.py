#!/usr/bin/env python3
"""HTTP token parity and throughput readout: instinct-server vs llama-server.

Both legs get the same raw token-ID prompt and greedy decode budget, so no
tokenizer is involved. instinct uses POST /generate; llama.cpp uses
POST /completion with prompt=[ids], return_tokens=true and a greedy-only
sampler chain (samplers=["temperature"], temperature=0). EOS is disabled on
both sides (instinct eos=-1, llama ignore_eos=true) so the streams have the
same length, and prompt caching is off so every request prefills in full.
llama.cpp runs with the CLI reference's numeric setup (F32 KV, flash attention
off); its -b/-ub defaults to --prefill-chunk but can be overridden
independently with --llama-batch. With --stream both legs are driven over SSE
and the readout adds time-to-first-token; generated token IDs are still
compared. Select the GPU with CUDA_VISIBLE_DEVICES.

This is an exploratory readout, not a gate; see docs/design/19-perf-readout.md.

Example:
  SERVER=1 benchmark/setup_llama_cpp.sh
  python3 benchmark/harness/server_compare.py --model <gguf> \\
      --prompt-tokens 1024 --max-new-tokens 16 [--stream]
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DEFAULT_INSTINCT = bench.DEFAULT_SERVER
DEFAULT_LLAMA = (bench.ROOT / "third_party" / "llama.cpp" / "build" / "bin" /
                 "llama-server")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def matched_prefix(left: list[int], right: list[int]) -> int:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def instinct_body(tokens_csv: str, max_new_tokens: int,
                  stream: bool = False) -> bytes:
    # eos=-1 disables the default EOS so the stream length is exactly
    # max_new_tokens, matching llama's ignore_eos=true.
    return bench.generate_body(tokens_csv, max_new_tokens, 1, eos=-1,
                               stream=stream).encode()


def llama_body(tokens: list[int], max_new_tokens: int,
               stream: bool = False) -> bytes:
    return json.dumps({
        "prompt": tokens,
        "n_predict": max_new_tokens,
        "temperature": 0.0,
        "samplers": ["temperature"],
        "return_tokens": True,
        "cache_prompt": False,
        "ignore_eos": True,
        "stream": stream,
    }).encode()


def request_json(port: int, path: str, body: bytes, timeout_s: float,
                 headers: dict | None = None) -> tuple[float, dict]:
    started = time.monotonic()
    status, response = bench.http_request(
        f"http://127.0.0.1:{port}{path}", timeout_s, body, headers=headers)
    wall_s = time.monotonic() - started
    if status != 200:
        bench.fail(f"{path} returned {status}: {response[:200]!r}",
                   bench.EXIT_PARTIAL)
    return wall_s, bench.parse_json_body(response, path)


def llama_decode_steps(predicted_n) -> int | None:
    # The final sampled token does not need a forward pass, matching the
    # instinct server's decode_steps accounting.
    return max(predicted_n - 1, 0) if predicted_n is not None else None


def make_row(tokens: list[int], finish_reason, wall_s: float, ttft_s,
             timings: dict, decode_steps: int | None) -> dict:
    return {
        "tokens": tokens,
        "finish_reason": finish_reason,
        "wall_s": wall_s,
        "ttft_s": ttft_s,
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "decode_steps": decode_steps,
    }


def sample_instinct(port: int, body: bytes, timeout_s: float) -> dict:
    wall_s, payload = request_json(port, "/generate", body, timeout_s)
    timings = payload.get("timings") or {}
    return make_row(payload["tokens"], payload.get("finish_reason"), wall_s,
                    None, timings, timings.get("decode_steps"))


def sample_instinct_stream(port: int, body: bytes, timeout_s: float) -> dict:
    started = time.monotonic()
    last_arrival = started
    tokens = []
    ttft_s = None
    finish_reason = None
    timings = {}
    url = f"http://127.0.0.1:{port}/generate"
    for arrival, payload in bench.http_sse(url, timeout_s, body):
        last_arrival = arrival
        if "error" in payload:
            bench.fail(f"/generate stream error: {payload['error']}",
                       bench.EXIT_PARTIAL)
        if "token" in payload:
            if ttft_s is None:
                ttft_s = arrival - started
            tokens.append(payload["token"])
        if "finish_reason" in payload:
            finish_reason = payload["finish_reason"]
            timings = payload.get("timings") or {}
    if finish_reason is None or not timings:
        bench.fail("/generate stream ended without finish and timings",
                   bench.EXIT_PARTIAL)
    return make_row(tokens, finish_reason, last_arrival - started, ttft_s,
                    timings, timings.get("decode_steps"))


def sample_llama(port: int, body: bytes, timeout_s: float) -> dict:
    wall_s, payload = request_json(port, "/completion", body, timeout_s,
                                   headers={"Content-Type": "application/json"})
    timings = payload.get("timings") or {}
    return make_row(payload.get("tokens") or [], payload.get("stop_type"),
                    wall_s, None, timings,
                    llama_decode_steps(timings.get("predicted_n")))


def sample_llama_stream(port: int, body: bytes, timeout_s: float) -> dict:
    started = time.monotonic()
    last_arrival = started
    tokens = []
    ttft_s = None
    finish_reason = None
    timings = {}
    url = f"http://127.0.0.1:{port}/completion"
    for arrival, payload in bench.http_sse(
            url, timeout_s, body,
            headers={"Content-Type": "application/json"}):
        last_arrival = arrival
        if "error" in payload:
            bench.fail(f"/completion stream error: {payload['error']}",
                       bench.EXIT_PARTIAL)
        chunk = payload.get("tokens") or []
        if chunk:
            if ttft_s is None:
                ttft_s = arrival - started
            tokens.extend(chunk)
        if payload.get("stop"):
            finish_reason = payload.get("stop_type")
            timings = payload.get("timings") or timings
    if finish_reason is None or not timings:
        bench.fail("/completion stream ended without stop and timings",
                   bench.EXIT_PARTIAL)
    return make_row(tokens, finish_reason, last_arrival - started, ttft_s,
                    timings, llama_decode_steps(timings.get("predicted_n")))


def summarize(label: str, command: list[str], log_path: str,
              samples: list[dict], max_new_tokens: int) -> dict:
    streams = [sample["tokens"] for sample in samples]
    if any(len(stream) != max_new_tokens for stream in streams):
        bench.fail(f"{label} stream length is not {max_new_tokens}",
                   bench.EXIT_PARTIAL)
    prefill = [bench.tokens_per_s(sample["prompt_n"] or 0,
                                  sample["prompt_ms"] or 0)
               for sample in samples]
    decode = [bench.tokens_per_s(sample["decode_steps"] or 0,
                                 sample["predicted_ms"] or 0)
              for sample in samples]
    return {
        "command": command,
        "log": log_path,
        "samples": samples,
        "streams_deterministic": all(stream == streams[0]
                                     for stream in streams),
        "wall_s": bench.median_mad([sample["wall_s"] for sample in samples]),
        "ttft_s": bench.median_mad([sample["ttft_s"] for sample in samples]),
        "prefill_tokens_per_s": bench.median_mad(prefill),
        "decode_tokens_per_s": bench.median_mad(decode),
    }


def run_leg(command: list[str], port: int, body: bytes, sampler,
            log_prefix: str, args) -> tuple[list[dict], str]:
    process, log_path = bench.start_server(command, port,
                                           args.startup_timeout_s, log_prefix)
    try:
        samples = [sampler(port, body, args.request_timeout_s)
                   for _ in range(args.reps)]
    finally:
        bench.stop_server(process)
    return samples, log_path


def llama_build(path: Path, list_devices: bool) -> dict:
    version = subprocess.run([str(path), "--version"], capture_output=True,
                             text=True, timeout=30)
    first_line = (version.stdout + version.stderr).strip().splitlines()
    devices = []
    if list_devices:
        listing = subprocess.run([str(path), "--list-devices"],
                                 capture_output=True, text=True, timeout=30)
        devices = [line.strip() for line in listing.stdout.splitlines()
                   if line.strip() and not line.startswith("Available devices")]
    return {
        "binary": str(path),
        "sha256": bench.sha256_file(path),
        "version": first_line[0] if first_line else None,
        "devices": devices,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--instinct-server", type=Path, default=DEFAULT_INSTINCT)
    parser.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA)
    parser.add_argument("--backend", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prefill-chunk", type=int, default=128,
                        help="instinct prefill chunk")
    parser.add_argument("--llama-batch", type=int,
                        help="llama -b/-ub (default: --prefill-chunk)")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--stream", action="store_true",
                        help="drive both legs over SSE and report TTFT")
    parser.add_argument("--ngl", type=int, default=999,
                        help="llama.cpp GPU layers")
    parser.add_argument("--port", type=int, default=0,
                        help="fixed port for both legs; 0 picks a free port")
    parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    for name in ("prompt_tokens", "max_new_tokens", "reps", "prefill_chunk"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.llama_batch is not None and args.llama_batch <= 0:
        parser.error("--llama-batch must be positive")
    if args.backend == "cpu" and args.ngl != 0:
        parser.error("--backend cpu requires --ngl 0")
    if not args.instinct_server.is_file():
        parser.error(f"instinct-server not found: {args.instinct_server}")
    if not args.llama_server.is_file():
        parser.error(f"llama-server not found: {args.llama_server}; "
                     "build it with SERVER=1 benchmark/setup_llama_cpp.sh")
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")

    tokens = bench.range_prompt_tokens(1, args.prompt_tokens)
    tokens_csv = bench.token_csv(tokens)
    context = max(4096, args.prompt_tokens + args.max_new_tokens + 32)
    llama_batch = args.llama_batch or args.prefill_chunk

    try:
        hardware = None
        if args.backend == "cuda":
            hardware = bench.hardware_info()
            bench.check_gpu_idle(hardware)
        model_sha = bench.model_sha256(args.model)
        llama_info = llama_build(args.llama_server, args.ngl > 0)
        if args.ngl > 0 and not any("CUDA" in device
                                    for device in llama_info["devices"]):
            bench.fail(f"llama-server sees no CUDA device: "
                       f"{llama_info['devices']}", bench.EXIT_SKIP)
        instinct_port = args.port or free_port()
        instinct_command = [
            str(args.instinct_server), "--model", str(args.model),
            "--backend", args.backend, "--host", "127.0.0.1",
            "--port", str(instinct_port),
            "--prefill-cache-tokens", "0",
            "--prefill-chunk", str(args.prefill_chunk),
        ]
        instinct_samples, instinct_log = run_leg(
            instinct_command, instinct_port,
            instinct_body(tokens_csv, args.max_new_tokens, stream=args.stream),
            sample_instinct_stream if args.stream else sample_instinct,
            "instinct-server-", args)

        llama_port = args.port or free_port()
        llama_command = [
            str(args.llama_server), "-m", str(args.model),
            "-ngl", str(args.ngl), "-fa", "off",
            "-ctk", "f32", "-ctv", "f32", "-c", str(context),
            "-b", str(llama_batch), "-ub", str(llama_batch),
            "--host", "127.0.0.1", "--port", str(llama_port),
        ]
        llama_samples, llama_log = run_leg(
            llama_command, llama_port,
            llama_body(tokens, args.max_new_tokens, stream=args.stream),
            sample_llama_stream if args.stream else sample_llama,
            "llama-server-", args)

        prefix = matched_prefix(instinct_samples[0]["tokens"],
                                llama_samples[0]["tokens"])
        result = {
            "schema": "instinct-server-compare.v2",
            "created_at": bench.utc_now(),
            "code": bench.git_info(),
            "model": {"path": str(args.model), "sha256": model_sha},
            "hardware": hardware,
            "instinct_build": bench.build_info(args.instinct_server, None),
            "llama_build": llama_info,
            "prompt_tokens": args.prompt_tokens,
            "max_new_tokens": args.max_new_tokens,
            "prefill_chunk": args.prefill_chunk,
            "llama_batch": llama_batch,
            "reps": args.reps,
            "stream": args.stream,
            "matched_prefix": prefix,
            "instinct": summarize("instinct", instinct_command, instinct_log,
                                  instinct_samples, args.max_new_tokens),
            "llama": summarize("llama", llama_command, llama_log,
                               llama_samples, args.max_new_tokens),
        }
        out = args.out or (bench.DEFAULT_RESULTS /
                           f"server-compare-{bench.utc_stamp()}.json")
        bench.write_json(out, result)
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code

    print(f"readout: {out}")
    print(f"matched_prefix: {prefix}/{args.max_new_tokens}")
    for name in ("instinct", "llama"):
        leg = result[name]
        wall = leg["wall_s"]["median"]
        prefill = leg["prefill_tokens_per_s"]["median"]
        decode = leg["decode_tokens_per_s"]["median"]
        ttft = leg["ttft_s"]["median"]
        timing = ("" if ttft is None else f" ttft={ttft:.3f}s")
        print(f"  {name}: wall={wall:.3f}s{timing} "
              f"prefill={prefill:.1f} t/s decode={decode:.1f} t/s "
              f"deterministic={leg['streams_deterministic']}")
    return bench.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
