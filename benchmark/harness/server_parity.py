#!/usr/bin/env python3
"""Server/CLI parity gate (tokens + score) for the token-ID HTTP server.

Drives instinct-server and instinct-cli with the same raw token-ID prompt,
greedy budget, and disabled EOS, and compares JSON/SSE token streams with the
CLI's raw token dump. When a score continuation is supplied, it also compares
/score logprobs with the CLI's raw f32 dump. Both sides use the engine's
generate()/scoring path, so equality is a stable invariant for any backend;
cross-implementation parity with llama.cpp lives in server_compare.py and
remains exploratory because it depends on the reference margin.

Exit 1 on mismatch after writing the readout.

Example:
  python3 benchmark/harness/server_parity.py --model <gguf> \\
      --engine-build build --backend cpu
"""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DEFAULT_BUILD = bench.ROOT / "build-cuda-release"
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


def parse_vec(data: bytes, code: str, what: str) -> list:
    if len(data) % 4 != 0:
        bench.fail(f"{what} size {len(data)} is not 4-byte-aligned",
                   bench.EXIT_PARTIAL)
    return list(struct.unpack(f"<{len(data) // 4}{code}", data))


def parse_i32(data: bytes) -> list[int]:
    return parse_vec(data, "i", "token stream")


def parse_f32(data: bytes) -> list[float]:
    return parse_vec(data, "f", "score stream")


def cli_dump(cli: Path, model: Path, extra_args: list[str],
             out_flag: str, dump_name: str, timeout_s: float) -> bytes:
    with tempfile.TemporaryDirectory() as directory:
        out_path = Path(directory) / dump_name
        command = [str(cli), "--model", str(model), *extra_args,
                   out_flag, str(out_path)]
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=timeout_s)
        if result.returncode != 0:
            bench.fail(f"instinct-cli failed ({result.returncode}): "
                       f"{(result.stderr or result.stdout)[-400:]}",
                       bench.EXIT_PARTIAL)
        return out_path.read_bytes()


def cli_tokens(cli: Path, model: Path, tokens_csv: str, max_new_tokens: int,
               backend: str, prefill_chunk: int,
               timeout_s: float) -> list[int]:
    data = cli_dump(cli, model, [
        "--tokens", tokens_csv,
        "--max-new-tokens", str(max_new_tokens), "--eos", "-1",
        "--backend", backend, "--prefill-chunk", str(prefill_chunk),
    ], "--tokens-out", "tokens.i32", timeout_s)
    return parse_i32(data)


def cli_scores(cli: Path, model: Path, tokens_csv: str,
               continuation_csv: str, backend: str, prefill_chunk: int,
               timeout_s: float) -> list[float]:
    data = cli_dump(cli, model, [
        "--tokens", tokens_csv, "--score", continuation_csv,
        "--backend", backend, "--prefill-chunk", str(prefill_chunk),
    ], "--score-out", "scores.f32", timeout_s)
    return parse_f32(data)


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
                            result.speculative_accepted)
    _, payload = bench.http_json(url, timeout_s, body)
    return ServerSample(payload["tokens"], payload.get("speculative_drafts"),
                        payload.get("speculative_accepted"))


def server_scores(port: int, tokens_csv: str, continuation_csv: str,
                  timeout_s: float) -> list[float]:
    body = bench.score_body(tokens_csv, [continuation_csv]).encode()
    _, payload = bench.http_json(
        f"http://127.0.0.1:{port}/score", timeout_s, body)
    if payload.get("cancelled"):
        bench.fail("/score was cancelled", bench.EXIT_PARTIAL)
    return payload["logprobs"]


def as_f32(value: float) -> float:
    # JSON prints %.9g, which is enough to round-trip a float32. Cast it back
    # so the comparison is exact against the CLI's raw f32 dump.
    return struct.unpack("<f", struct.pack("<f", value))[0]


def evaluate_scores(server_logprobs: list[float],
                    cli_logprobs: list[float]) -> tuple[dict, bool]:
    server_f32 = [as_f32(value) for value in server_logprobs]
    matched = len(server_f32) == len(cli_logprobs)
    max_diff = max((abs(server - cli)
                    for server, cli in zip(server_f32, cli_logprobs)),
                   default=None)
    passed = matched and bool(server_f32) and server_f32 == cli_logprobs
    return {
        "status": "pass" if passed else "fail",
        "matched_length": matched,
        "max_abs_diff": max_diff,
        "server_logprobs": server_f32,
        "cli_logprobs": cli_logprobs,
    }, passed


def evaluate_transports(server_samples: dict[str, ServerSample],
                        cli_stream: list[int], expected: int,
                        mtp_modes: set[str]) -> tuple[dict, bool]:
    modes = {}
    passed = True
    for name, sample in server_samples.items():
        prefix = bench.matched_prefix(sample.tokens, cli_stream)
        mode_passed = (sample.tokens == cli_stream
                       and len(sample.tokens) == expected)
        if name in mtp_modes:
            # Token equality alone cannot prove the MTP driver ran: a server
            # that ignored speculative=1 would also match greedy. Require the
            # draft counters that only the speculative driver reports.
            mode_passed = (mode_passed and sample.drafts is not None
                           and sample.drafts > 0)
        passed = passed and mode_passed
        modes[name] = {
            "matched_prefix": prefix,
            "status": "pass" if mode_passed else "fail",
            "tokens": sample.tokens,
            "speculative_drafts": sample.drafts,
            "speculative_accepted": sample.accepted,
        }
    return modes, passed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine-build", type=Path, default=DEFAULT_BUILD,
                        help="build tree holding inference/instinct-{server,cli}")
    parser.add_argument("--backend", default="cuda", choices=("cpu", "cuda"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tokens", help="comma-separated prompt token IDs")
    source.add_argument("--prompt-tokens", type=int, default=64,
                        help="range 1..N (default 64)")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--prefill-chunk", type=int, default=128)
    parser.add_argument("--score-continuation",
                        help="comma-separated continuation token IDs for /score")
    parser.add_argument("--port", type=int, default=0,
                        help="server port; 0 picks a free port")
    parser.add_argument("--startup-timeout-s", type=float, default=180.0)
    parser.add_argument("--request-timeout-s", type=float, default=600.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    for name in ("prompt_tokens", "max_new_tokens", "prefill_chunk"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    server_binary = args.engine_build / "inference" / "instinct-server"
    cli_binary = args.engine_build / "inference" / "instinct-cli"
    for binary in (server_binary, cli_binary):
        if not binary.is_file():
            parser.error(f"binary not found: {binary}")
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")

    if args.tokens is not None:
        try:
            tokens = bench.parse_csv_tokens(args.tokens)
        except ValueError:
            parser.error("invalid --tokens")
    else:
        tokens = bench.range_prompt_tokens(1, args.prompt_tokens)
    tokens_csv = bench.token_csv(tokens)
    score_csv = None
    if args.score_continuation is not None:
        try:
            score_tokens = bench.parse_csv_tokens(args.score_continuation)
        except ValueError:
            parser.error("invalid --score-continuation")
        score_csv = bench.token_csv(score_tokens)
    port = args.port or bench.free_port()
    command = [
        str(server_binary), "--model", str(args.model),
        "--backend", args.backend, "--host", "127.0.0.1", "--port", str(port),
        "--prefill-cache-tokens", "0",
        "--prefill-chunk", str(args.prefill_chunk),
    ]

    try:
        hardware = bench.probe_hardware(args.backend)
        model_sha = bench.model_sha256(args.model)
        process, log_path = bench.start_server(
            command, port, args.startup_timeout_s, "instinct-server-")
        try:
            server_samples = {
                name: server_tokens(port, tokens_csv, args.max_new_tokens,
                                    args.request_timeout_s, stream,
                                    speculative)
                for name, stream, speculative in TRANSPORTS
            }
            server_logprobs = (server_scores(port, tokens_csv, score_csv,
                                             args.request_timeout_s)
                               if score_csv is not None else None)
        finally:
            bench.stop_server(process)
        cli_stream = cli_tokens(cli_binary, args.model, tokens_csv,
                                args.max_new_tokens, args.backend,
                                args.prefill_chunk, args.request_timeout_s)
        mtp_modes = {name for name, _, speculative in TRANSPORTS if speculative}
        modes, passed = evaluate_transports(server_samples, cli_stream,
                                            args.max_new_tokens, mtp_modes)
        score_result = None
        if score_csv is not None and passed:
            cli_logprobs = cli_scores(cli_binary, args.model, tokens_csv,
                                      score_csv, args.backend,
                                      args.prefill_chunk,
                                      args.request_timeout_s)
            score_result, score_passed = evaluate_scores(
                server_logprobs, cli_logprobs)
            passed = passed and score_passed
        result = {
            "schema": "instinct-server-parity.v4",
            "created_at": bench.utc_now(),
            "code": bench.git_info(),
            "model": {"path": str(args.model), "sha256": model_sha},
            "hardware": hardware,
            "server_build": bench.build_info(server_binary, None),
            "cli_build": bench.build_info(cli_binary, None),
            "backend": args.backend,
            "prompt_tokens": len(tokens),
            "max_new_tokens": args.max_new_tokens,
            "prefill_chunk": args.prefill_chunk,
            "status": "pass" if passed else "fail",
            "transports": modes,
            "cli_tokens": cli_stream,
            "server_log": log_path,
        }
        if score_result is not None:
            result["score"] = score_result
        out = args.out or (bench.DEFAULT_RESULTS /
                           f"server-parity-{bench.utc_stamp()}.json")
        bench.write_json(out, result)
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code

    print(f"readout: {out}")
    print(f"status={'pass' if passed else 'fail'}")
    for name, mode in modes.items():
        print(f"  {name}: matched_prefix "
              f"{mode['matched_prefix']}/{args.max_new_tokens} "
              f"{mode['status']}")
    if score_result is not None:
        print(f"  score: max_abs_diff={score_result['max_abs_diff']} "
              f"{score_result['status']}")
    return bench.EXIT_OK if passed else bench.EXIT_REGRESSION


if __name__ == "__main__":
    sys.exit(main())
