#!/usr/bin/env python3
"""Parity check for cache_generated_tokens.

After a request finishes, its prompt plus the tokens it generated are cached,
so the next turn (which repeats them) starts from there. Runs greedy requests on
a cache-off reference server and on a server with the switch on, and checks:

  R2  prompt + generated + 64 new tokens: tokens match, and the cache served
      the prompt and the generated tokens (cache_n covers them).
  R3  exactly the cached sequence: the saved logits are stale after a greedy
      batched decode, so such an entry must not answer an exact repeat; the
      cache has to fall back to a shorter prefix and recompute the logits.

  python3 benchmark/harness/generated_cache_parity.py --model <gguf> \
      --server build-cuda-release/inference/instinct-server
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

NEW = 48


def generate(port: int, tokens: list[int], new: int) -> dict:
    body = bench.generate_body(bench.token_csv(tokens), new, 1, eos=-1,
                               temperature=0.0).encode()
    return bench.http_json(f"http://127.0.0.1:{port}/generate", 600, body)[1]


def run(args, extra: list[str]) -> list[dict]:
    command = [str(args.server), "--model", str(args.model), "--backend", "cuda",
               "--port", str(args.port)] + extra
    bench.check_gpu_idle(bench.hardware_info())
    process, _ = bench.start_server(command, args.port, args.startup_timeout_s,
                                    "generated-parity-")
    try:
        prompt = bench.range_prompt_tokens(1000, 1024)
        r1 = generate(args.port, prompt, NEW)
        # The last sampled token is never decoded, so the cached sequence is
        # the prompt plus all generated tokens but the last.
        cached = prompt + r1["tokens"][:-1]
        r2 = generate(args.port, prompt + r1["tokens"] + bench.range_prompt_tokens(20000, 64), 16)
        r3 = generate(args.port, cached, 16)
        return [r1, r2, r3]
    finally:
        bench.stop_server(process)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--port", type=int, default=18082)
    p.add_argument("--startup-timeout-s", type=float, default=900)
    args = p.parse_args(argv)

    config = Path(tempfile.mkdtemp(prefix="generated-parity-")) / "kvcfg.json"
    config.write_text('{"schema": "kv-cache-config.v1", "cache_generated_tokens": true}')
    reference = run(args, ["--prefill-cache-tokens", "0"])
    cached = run(args, ["--kv-cache-config", str(config)])

    failures = 0
    for label, ref, got in zip(("R1", "R2", "R3"), reference, cached):
        same = ref["tokens"] == got["tokens"]
        print(f"{label} tokens {'match' if same else 'DIFFER'}  cache_n={got['timings']['cache_n']:<5}"
              f" prompt_ms={got['timings']['prompt_ms']:.1f}"
              f" (reference {ref['timings']['prompt_ms']:.1f})")
        failures += 0 if same else 1
    covered = 1024 + NEW - 1
    for label, got in (("R2", cached[1]),):
        if got["timings"]["cache_n"] < covered:
            print(f"FAIL: {label} reused {got['timings']['cache_n']} tokens, "
                  f"expected the prompt plus generated tokens ({covered})")
            failures += 1
    print("PASS" if not failures else f"FAIL: {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
