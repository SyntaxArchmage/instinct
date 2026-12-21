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

With --concurrency both legs are also driven through a burst: the same N
token-ID prompts are released at once on each server, so the readout can show
what the engine's single FIFO executor costs against llama-server's continuous
batching. llama-server is started with -np N so it really has N slots.

This is an exploratory readout, not a gate; see docs/design/19-perf-readout.md.

Example:
  SERVER=1 benchmark/setup_llama_cpp.sh
  python3 benchmark/harness/server_compare.py --model <gguf> \\
      --prompt-tokens 1024 --max-new-tokens 16 [--stream]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DEFAULT_INSTINCT = bench.DEFAULT_SERVER
DEFAULT_LLAMA = (bench.ROOT / "third_party" / "llama.cpp" / "build" / "bin" /
                 "llama-server")


def parse_lengths(text: str) -> list[int]:
    try:
        values = bench.parse_csv_tokens(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            "prompt lengths must be comma-separated integers")
    if any(value <= 0 for value in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(
            "prompt lengths must be unique positive integers")
    return values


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


def llama_decode_steps(predicted_n) -> int | None:
    # The final sampled token does not need a forward pass, matching the
    # instinct server's decode_steps accounting.
    return max(predicted_n - 1, 0) if predicted_n is not None else None




def sample_instinct(port: int, body: bytes, timeout_s: float) -> dict:
    wall_s, payload = bench.http_json(
        f"http://127.0.0.1:{port}/generate", timeout_s, body)
    timings = payload.get("timings") or {}
    return bench.server_compare_row(payload["tokens"],
                                    payload.get("finish_reason"), wall_s,
                                    None, timings,
                                    timings.get("decode_steps"))


def sample_instinct_stream(port: int, body: bytes, timeout_s: float) -> dict:
    result = bench.instinct_stream(
        f"http://127.0.0.1:{port}/generate", timeout_s, body)
    return bench.server_compare_row(result.tokens, result.finish_reason,
                                    result.wall_s, result.ttft_s,
                                    result.timings,
                                    result.timings.get("decode_steps"))


def sample_llama(port: int, body: bytes, timeout_s: float) -> dict:
    wall_s, payload = bench.http_json(
        f"http://127.0.0.1:{port}/completion", timeout_s, body,
        headers={"Content-Type": "application/json"})
    timings = payload.get("timings") or {}
    return bench.server_compare_row(payload.get("tokens") or [],
                                    payload.get("stop_type"), wall_s, None,
                                    timings,
                                    llama_decode_steps(
                                        timings.get("predicted_n")))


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
    return bench.server_compare_row(tokens, finish_reason,
                                    last_arrival - started, ttft_s, timings,
                                    llama_decode_steps(
                                        timings.get("predicted_n")))


def summarize_burst(result: bench.BurstResult, max_new_tokens: int,
                    expected: list[int], sequential_wall_s: float,
                    allow_drift: bool = False) -> dict:
    """The concurrent leg: latency, aggregate rate, and the queueing behind it.

    Every request carries the same greedy prompt, and `expected` is that
    prompt's sequential stream, so the burst also proves concurrency does not
    change what is decoded -- not merely that it is reproducible. With
    `allow_drift`, the throughput readout records whether streams matched
    without failing the run (batching near-ties can flip greedy tokens).

    `speedup` compares the burst against running the same requests one at a
    time on this server (`requests x sequential wall`), so it measures what
    concurrency bought *this* server. A raw cross-engine req/s ratio would not:
    the two engines' single-request prefill differs several-fold, which has
    nothing to do with scheduling.
    """
    if any(len(sample["streams"]) != 1
           or len(sample["streams"][0]) != max_new_tokens
           for sample in result.samples):
        bench.fail("a burst stream is not max_new_tokens long",
                   bench.EXIT_PARTIAL)
    streams_match = all(sample["streams"] == [expected]
                        for sample in result.samples)
    if not streams_match and not allow_drift:
        bench.fail("a burst stream differs from the sequential one",
                   bench.EXIT_PARTIAL)
    serial_wall_s = len(result.samples) * sequential_wall_s
    return {**bench.burst_summary(result),
            "streams_match": streams_match,
            "serial_wall_s": serial_wall_s,
            "speedup": serial_wall_s / result.burst_wall_s}


def require_prompt_accounting(label: str, samples: list[dict],
                              prompt_tokens: int) -> None:
    """Every sample of a cache-off leg accounts for the prompt it sent.

    Both legs run with the prompt cache off, so nothing may be reported as
    reused; the prefill rate prices `prompt_n` alone and cannot tell a lost
    counter from a cheap prefill. Checked as each case finishes, so a broken
    leg fails before the other one pays a model load and a full rep set.
    """
    for sample in samples:
        if not bench.reuse_covered(sample["prompt_n"], sample["cache_n"],
                                   prompt_tokens, 0):
            # Both halves of the expected shape are spelled out: the numbers
            # alone leave a reader to work out whether the sum or the reuse
            # was the one that moved.
            bench.fail(f"{label} prompt_n={sample['prompt_n']} "
                       f"cache_n={sample['cache_n']} does not account for "
                       f"prompt {prompt_tokens} with the cache off (expected "
                       f"prompt_n={prompt_tokens}, cache_n=0)",
                       bench.EXIT_PARTIAL)


def summarize(label: str, samples: list[dict],
              max_new_tokens: int) -> dict:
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
        "samples": samples,
        "streams_deterministic": all(stream == streams[0]
                                     for stream in streams),
        "wall_s": bench.median_mad([sample["wall_s"] for sample in samples]),
        "ttft_s": bench.median_mad([sample["ttft_s"] for sample in samples]),
        "prefill_tokens_per_s": bench.median_mad(prefill),
        "decode_tokens_per_s": bench.median_mad(decode),
    }


def run_leg(label: str, command: list[str], port: int, cases, sampler,
            log_prefix: str, args, burst_bodies: list[bytes] | None = None,
            burst_path: str = "/generate", gauge: str | None = "stats",
            hardware: dict | None = None
            ) -> tuple[list[list[dict]], dict | None, str, dict]:
    process, log_path = bench.start_server(command, port,
                                           args.startup_timeout_s, log_prefix)
    memory_sampler = bench.memory_sampler(process.pid, hardware)
    burst = None
    try:
        samples = []
        for length, body, warmup_body in cases:
            for _ in range(args.warmup):
                sampler(port, warmup_body, args.request_timeout_s)
            reps = [sampler(port, body, args.request_timeout_s)
                    for _ in range(args.reps)]
            require_prompt_accounting(label, reps, length)
            samples.append(reps)
        if burst_bodies:
            result = bench.run_burst(
                port, [bench.BurstRequest(burst_path, body)
                       for body in burst_bodies],
                args.request_timeout_s, gauge)
            # The burst repeats the first case's prompt, so its token stream
            # must equal that case's sequential stream.
            serial_wall_s = statistics.median(
                [sample["wall_s"] for sample in samples[0]])
            burst = summarize_burst(result, args.max_new_tokens,
                                    samples[0][0]["tokens"], serial_wall_s,
                                    allow_drift=args.allow_burst_drift)
    except bench.BenchError as error:
        bench.fail(f"{error}; {bench.log_tail(log_path)}", error.code)
    finally:
        memory = memory_sampler.stop()
        bench.stop_server(process)
    return samples, burst, log_path, memory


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
    parser.add_argument("--prompt-tokens", type=parse_lengths, default=[1024],
                        help="comma-separated prompt lengths, e.g. 64,1024,4096")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--prefill-chunk", type=int, default=128,
                        help="instinct prefill chunk")
    parser.add_argument("--llama-batch", type=int,
                        help="llama -b/-ub (default: --prefill-chunk)")
    parser.add_argument("--llama-kv", choices=("f32", "f16"), default="f32",
                        help="llama K/V cache type (default f32, the parity "
                             "reference)")
    parser.add_argument("--llama-fa", choices=("on", "off"), default="off",
                        help="llama flash attention (default off)")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1,
                        help="discarded 1-token requests per case "
                             "(default 1)")
    parser.add_argument("--stream", action="store_true",
                        help="drive both legs over SSE and report TTFT")
    parser.add_argument("--concurrency", type=int, default=0,
                        help="after the sequential reps, drive this many "
                             f"requests at once on each leg (max "
                             f"{bench.CONCURRENCY_MAX}, 0 disables)")
    parser.add_argument("--instinct-max-concurrency", type=int, default=None,
                        help="pass --max-concurrency to instinct-server "
                             "(default: server default 1)")
    parser.add_argument("--instinct-max-queued", type=int, default=None,
                        help="pass --max-queued to instinct-server")
    parser.add_argument("--require-match", action="store_true",
                        help="fail when matched_prefix != max-new-tokens")
    parser.add_argument("--allow-burst-drift", action="store_true",
                        help="let a burst stream differ from the sequential "
                             "stream (throughput-only burst readout)")
    parser.add_argument("--ngl", type=int,
                        help="llama.cpp GPU layers (default: 999 for cuda, "
                             "0 for cpu)")
    parser.add_argument("--port", type=int, default=0,
                        help="fixed port for both legs; 0 picks a free port")
    parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    for name in ("max_new_tokens", "reps", "prefill_chunk"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if not 0 <= args.concurrency <= bench.CONCURRENCY_MAX:
        parser.error(f"--concurrency must be in [0, {bench.CONCURRENCY_MAX}]")
    if args.concurrency and args.stream:
        parser.error("--concurrency drives non-stream requests only")
    if args.llama_batch is not None and args.llama_batch <= 0:
        parser.error("--llama-batch must be positive")
    for name in ("instinct_max_concurrency", "instinct_max_queued"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    ngl = args.ngl if args.ngl is not None else (
        999 if args.backend == "cuda" else 0)
    if ngl < 0:
        parser.error("--ngl must be non-negative")
    if not args.instinct_server.is_file():
        parser.error(f"instinct-server not found: {args.instinct_server}")
    if not args.llama_server.is_file():
        parser.error(f"llama-server not found: {args.llama_server}; "
                     "build it with SERVER=1 benchmark/setup_llama_cpp.sh")
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")

    case_plan = []
    for length in args.prompt_tokens:
        tokens = bench.range_prompt_tokens(1, length)
        tokens_csv = bench.token_csv(tokens)
        case_plan.append({
            "length": length,
            "instinct": bench.parity_generate_body(
                tokens_csv, args.max_new_tokens, stream=args.stream),
            "instinct_warm": bench.parity_generate_body(
                tokens_csv, 1, stream=args.stream),
            "llama": llama_body(tokens, args.max_new_tokens,
                                stream=args.stream),
            "llama_warm": llama_body(tokens, 1, stream=args.stream),
        })
    context = max(4096, max(args.prompt_tokens) + args.max_new_tokens + 32)
    llama_batch = args.llama_batch or args.prefill_chunk

    try:
        hardware = bench.probe_hardware(args.backend)
        model_sha = bench.model_sha256(args.model)
        llama_info = llama_build(args.llama_server, ngl > 0)
        if ngl > 0 and not any("CUDA" in device
                                    for device in llama_info["devices"]):
            bench.fail(f"llama-server sees no CUDA device: "
                       f"{llama_info['devices']}", bench.EXIT_SKIP)
        instinct_port = args.port or bench.free_port()
        instinct_command = [
            str(args.instinct_server), "--model", str(args.model),
            "--backend", args.backend, "--host", "127.0.0.1",
            "--port", str(instinct_port),
            "--prefill-cache-tokens", "0",
            "--prefill-chunk", str(args.prefill_chunk),
        ]
        if args.instinct_max_concurrency is not None:
            instinct_command += ["--max-concurrency",
                                 str(args.instinct_max_concurrency)]
        if args.instinct_max_queued is not None:
            instinct_command += ["--max-queued",
                                 str(args.instinct_max_queued)]
        instinct_cases = [(case["length"], case["instinct"],
                           case["instinct_warm"]) for case in case_plan]
        # The burst repeats the first case's prompt on every request, so its
        # body is that case's own body.
        instinct_burst = None
        if args.concurrency:
            instinct_burst = [case_plan[0]["instinct"]] * args.concurrency
        instinct_samples, instinct_burst, instinct_log, instinct_memory = (
            run_leg(
                "instinct", instinct_command, instinct_port, instinct_cases,
                sample_instinct_stream if args.stream else sample_instinct,
                "instinct-server-", args, instinct_burst, hardware=hardware))

        llama_port = args.port or bench.free_port()
        # llama.cpp splits -c across slots, so a burst needs the context
        # budget scaled by the slot count or each sequence gets a fraction.
        slots = max(args.concurrency, 1)
        llama_command = [
            str(args.llama_server), "-m", str(args.model),
            "-ngl", str(ngl), "-fa", args.llama_fa,
            "-ctk", args.llama_kv, "-ctv", args.llama_kv,
            "-c", str(context * slots),
            "-np", str(slots),
            "-b", str(llama_batch), "-ub", str(llama_batch),
            # The burst reads the executor gauges from /metrics, which is off
            # by default. --cache-ram 0 turns off llama's RAM prompt cache:
            # every request already says cache_prompt=false, so the cache could
            # only pay for a KV save+restore per request, inside the wall time
            # the burst compares.
            "--metrics", "--cache-ram", "0",
            "--host", "127.0.0.1", "--port", str(llama_port),
        ]
        llama_cases = [(case["length"], case["llama"], case["llama_warm"])
                       for case in case_plan]
        llama_burst = None
        if args.concurrency:
            llama_burst = [case_plan[0]["llama"]] * args.concurrency
        llama_samples, llama_burst, llama_log, llama_memory = run_leg(
            "llama", llama_command, llama_port, llama_cases,
            sample_llama_stream if args.stream else sample_llama,
            "llama-server-", args, llama_burst, "/completion",
            gauge="metrics", hardware=hardware)

        cases = []
        for plan, instinct_reps, llama_reps in zip(case_plan, instinct_samples,
                                                   llama_samples):
            cases.append({
                "prompt_tokens": plan["length"],
                "matched_prefix": bench.matched_prefix(
                    instinct_reps[0]["tokens"], llama_reps[0]["tokens"]),
                "instinct": summarize("instinct", instinct_reps,
                                      args.max_new_tokens),
                "llama": summarize("llama", llama_reps, args.max_new_tokens),
            })
        result = {
            "schema": "instinct-server-compare.v1",
            "created_at": bench.utc_now(),
            "code": bench.git_info(),
            "model": {"path": str(args.model), "sha256": model_sha},
            "hardware": hardware,
            "instinct_build": bench.build_info(args.instinct_server, None),
            "llama_build": llama_info,
            "legs": {
                "instinct": {"command": instinct_command,
                             "log": instinct_log,
                             "memory": instinct_memory},
                "llama": {"command": llama_command, "log": llama_log,
                          "memory": llama_memory},
            },
            "prompt_tokens": args.prompt_tokens,
            "max_new_tokens": args.max_new_tokens,
            "prefill_chunk": args.prefill_chunk,
            "llama_batch": llama_batch,
            "reps": args.reps,
            "warmup": args.warmup,
            "stream": args.stream,
            "cases": cases,
            "burst": ({"instinct": instinct_burst, "llama": llama_burst}
                      if args.concurrency else None),
        }
        out = args.out or (bench.DEFAULT_RESULTS /
                           f"server-compare-{bench.utc_stamp()}.json")
        print(f"readout: {out}")
        for case in cases:
            print(f"  prompt={case['prompt_tokens']} matched_prefix="
                  f"{case['matched_prefix']}/{args.max_new_tokens}")
            for name in ("instinct", "llama"):
                leg = case[name]
                wall = leg["wall_s"]["median"]
                prefill = leg["prefill_tokens_per_s"]["median"]
                decode = leg["decode_tokens_per_s"]["median"]
                ttft = leg["ttft_s"]["median"]
                timing = ("" if ttft is None else f" ttft={ttft:.3f}s")
                print(f"    {name}: wall={wall:.3f}s{timing} "
                      f"prefill={prefill:.1f} t/s decode={decode:.1f} t/s "
                      f"deterministic={leg['streams_deterministic']}")
        if args.concurrency:
            burst = result["burst"]
            for name in ("instinct", "llama"):
                leg = burst[name]
                shape = ("no executor gauges" if leg["peak_active"] is None
                         else f"peak active={leg['peak_active']}, active>1 in "
                              f"{leg['overlap_samples']}/"
                              f"{leg['stats_samples']} "
                              f"({leg['gauge_source']} samples)")
                print(f"  burst: {leg['requests']} at once on {name}: "
                      f"wall median={leg['wall_s']['median']:.2f}s "
                      f"max={leg['max_wall_s']:.2f}s "
                      f"burst wall={leg['burst_wall_s']:.2f}s "
                      f"({leg['requests_per_s']:.2f} req/s, "
                      f"{leg['speedup']:.2f}x vs serial), {shape}")
                memory = result["legs"][name]["memory"]
                print(f"    memory: peak_device_bytes="
                      f"{memory['peak_device_bytes']} "
                      f"max_rss_kb={memory['max_rss_kb']}")
        # Recorded even when the flag is off: a readout that does not say how
        # far the two legs agreed is not a comparison.
        result["match"] = bench.server_compare_match(cases, args.max_new_tokens)
        bench.validate_server_compare(result)
        bench.write_json(out, result)
        if args.require_match:
            unmatched = [case["prompt_tokens"] for case in cases
                         if case["prompt_tokens"]
                         not in result["match"]["full_match_prompts"]]
            if unmatched:
                bench.fail("matched_prefix is not a full match for prompts "
                           f"{unmatched}", bench.EXIT_REGRESSION)
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code
    return bench.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
