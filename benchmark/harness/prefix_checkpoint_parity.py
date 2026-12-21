#!/usr/bin/env python3
"""Parity check for periodic prefix checkpoints (`prefix_checkpoint_tokens`).

A long request stores a cache entry at every interval boundary during its
prefill. A later request that shares only that prefix (and diverges before the
prompt end) must reuse the boundary entry and reproduce the cache-off tokens.

  python3 benchmark/harness/prefix_checkpoint_parity.py --model <gguf> \
      --server build-cuda-release/inference/instinct-server
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

INTERVAL = 256
SHARED = 512


def generate(port: int, tokens: list[int], new: int) -> dict:
    body = bench.parity_generate_body(bench.token_csv(tokens), new)
    return bench.http_json(f"http://127.0.0.1:{port}/generate", 600, body)[1]


def run(args, extra: list[str], with_seed: bool) -> dict:
    command = [str(args.server), "--model", str(args.model), "--backend", "cuda",
               "--port", str(args.port)] + extra
    process, _ = bench.start_server(command, args.port, args.startup_timeout_s,
                                    "checkpoint-parity-")
    try:
        prompt = bench.range_prompt_tokens(1000, 1024)
        if with_seed:
            generate(args.port, prompt, 1)
        shared = prompt[:SHARED]
        divergent = shared + bench.range_prompt_tokens(50000, 64)
        return generate(args.port, divergent, 4)
    finally:
        bench.stop_server(process)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--port", type=int, default=18083)
    p.add_argument("--startup-timeout-s", type=float, default=900)
    args = p.parse_args(argv)

    bench.check_gpu_idle(bench.hardware_info())
    with tempfile.TemporaryDirectory(prefix="checkpoint-parity-") as tmp:
        config = Path(tmp) / "kvcfg.json"
        config.write_text(json.dumps({
            "schema": "kv-cache-config.v1",
            "prefix_checkpoint_tokens": INTERVAL,
        }))
        reference = run(args, ["--prefill-cache-tokens", "0"], with_seed=False)
        cached = run(args, ["--kv-cache-config", str(config)], with_seed=True)

    failures = 0
    same = reference["tokens"] == cached["tokens"]
    print(f"tokens {'match' if same else 'DIFFER'}  "
          f"cache_n={cached['timings']['cache_n']} "
          f"prompt_ms={cached['timings']['prompt_ms']:.1f} "
          f"(reference {reference['timings']['prompt_ms']:.1f})")
    if not same:
        failures += 1
    if cached["timings"]["cache_n"] != SHARED:
        print(f"FAIL: reused {cached['timings']['cache_n']} tokens, "
              f"expected checkpoint prefix {SHARED}")
        failures += 1
    print("PASS" if not failures else f"FAIL: {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
