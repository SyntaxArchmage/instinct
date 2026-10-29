#!/usr/bin/env python3
"""Server/CLI token parity gate for the token-ID HTTP server.

Drives instinct-server and instinct-cli with the same raw token-ID prompt,
greedy budget, and disabled EOS. Both use the engine's generate() path, so the
token streams must match exactly for any backend. This is the stable
server-plumbing invariant; cross-implementation parity with llama.cpp lives in
server_compare.py and remains exploratory because it depends on the reference
margin.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

DEFAULT_BUILD = bench.ROOT / "build-cuda-release"


def parse_i32(data: bytes) -> list[int]:
    if len(data) % 4 != 0:
        bench.fail(f"token stream size {len(data)} is not i32-aligned",
                   bench.EXIT_PARTIAL)
    return list(struct.unpack(f"<{len(data) // 4}i", data))


def cli_tokens(cli: Path, model: Path, tokens_csv: str, max_new_tokens: int,
               backend: str, prefill_chunk: int,
               timeout_s: float) -> list[int]:
    with tempfile.TemporaryDirectory() as directory:
        out_path = Path(directory) / "tokens.i32"
        command = [
            str(cli), "--model", str(model), "--tokens", tokens_csv,
            "--max-new-tokens", str(max_new_tokens), "--eos", "-1",
            "--tokens-out", str(out_path), "--backend", backend,
            "--prefill-chunk", str(prefill_chunk),
        ]
        result = subprocess.run(command, capture_output=True, text=True,
                                timeout=timeout_s)
        if result.returncode != 0:
            bench.fail(f"instinct-cli failed ({result.returncode}): "
                       f"{(result.stderr or result.stdout)[-400:]}",
                       bench.EXIT_PARTIAL)
        return parse_i32(out_path.read_bytes())


def server_tokens(port: int, tokens_csv: str, max_new_tokens: int,
                  timeout_s: float, stream: bool) -> list[int]:
    url = f"http://127.0.0.1:{port}/generate"
    body = bench.parity_generate_body(tokens_csv, max_new_tokens,
                                      stream=stream)
    if stream:
        return bench.instinct_stream(url, timeout_s, body).tokens
    _, payload = bench.http_json(url, timeout_s, body)
    return payload["tokens"]


def evaluate_transports(server_streams: dict[str, list[int]],
                        cli_stream: list[int],
                        expected: int) -> tuple[dict, bool]:
    modes = {}
    passed = True
    for name, server_stream in server_streams.items():
        prefix = bench.matched_prefix(server_stream, cli_stream)
        mode_passed = (server_stream == cli_stream
                       and len(server_stream) == expected)
        passed = passed and mode_passed
        modes[name] = {
            "matched_prefix": prefix,
            "status": "pass" if mode_passed else "fail",
            "tokens": server_stream,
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
            tokens = [int(value) for value in args.tokens.split(",")]
        except ValueError:
            parser.error("invalid --tokens")
    else:
        tokens = bench.range_prompt_tokens(1, args.prompt_tokens)
    tokens_csv = bench.token_csv(tokens)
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
            server_streams = {
                name: server_tokens(port, tokens_csv, args.max_new_tokens,
                                    args.request_timeout_s, stream)
                for name, stream in (("nonstream", False), ("stream", True))
            }
        finally:
            bench.stop_server(process)
        cli_stream = cli_tokens(cli_binary, args.model, tokens_csv,
                                args.max_new_tokens, args.backend,
                                args.prefill_chunk, args.request_timeout_s)
        modes, passed = evaluate_transports(server_streams, cli_stream,
                                            args.max_new_tokens)
        result = {
            "schema": "instinct-server-parity.v2",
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
    return bench.EXIT_OK if passed else bench.EXIT_REGRESSION


if __name__ == "__main__":
    sys.exit(main())
