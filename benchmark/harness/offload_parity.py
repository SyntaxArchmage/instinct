#!/usr/bin/env python3
"""Parity check for the host-offload tier.

A cache entry that was parked in host memory and rebuilt must generate exactly
what a freshly prefilled one does. The check runs the same greedy requests on
two servers:

  reference  prefill cache off: every request prefills from scratch.
  offload    device budget of about one prompt and kv_tier host_offload, so each
             new prompt parks the previous one and a repeat has to rebuild it.

It then compares the generated tokens request by request, and confirms from the
server log that the offload server really parked and rebuilt entries (otherwise
the comparison would prove nothing).

  python3 benchmark/harness/offload_parity.py --model <gguf> \
      --server build-cuda-release/inference/instinct-server --async-offload --idle-prefetch
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_parity  # noqa: E402

NEW_TOKENS = 32
PROMPT_TOKENS = 1024
PARKED_TOKENS = 384
RESIDENT_TOKENS = 512


def prompt(start: int, count: int = PROMPT_TOKENS) -> list[int]:
    return bench.range_prompt_tokens(start, count)


def generate(port: int, tokens: list[int]) -> dict:
    body = bench.generate_body(bench.token_csv(tokens), NEW_TOKENS, 1, eos=-1,
                               temperature=0.0).encode()
    return bench.http_json(f"http://127.0.0.1:{port}/generate", 600, body)[1]


def sequence() -> list[tuple[str, list[int]]]:
    a, b, c = prompt(1000), prompt(5000), prompt(9000)
    small = prompt(30000, PARKED_TOKENS)
    return [
        ("A", a),               # miss, stored
        ("B", b),               # miss; parks A
        ("C", c),               # miss; parks B
        ("A-again", a),         # exact hit on a parked entry: rebuild A
        ("A-extended", a + prompt(20000, 128)),  # prefix hit on A
        ("B-again", b),         # rebuild B (A is parked again)
        ("C-again", c),
    ] + [(f"{name}-round{n}", tokens)
         for n in range(2, 6)    # steady state: parked blocks get reused
         for name, tokens in (("A", a), ("B", b), ("C", c))] + [
        ("small", small),
        ("large", prompt(40000)),
        ("leave-room", prompt(50000, RESIDENT_TOKENS)),
        ("after-idle", small),
    ]


def run(args, name: str, extra: list[str]) -> tuple[list[dict], str]:
    port = args.port
    command = [str(args.server), "--model", str(args.model), "--backend", "cuda",
               "--port", str(port)] + extra
    hardware = bench.hardware_info()
    bench.check_gpu_idle(hardware)
    process, log_path = bench.start_server(command, port, args.startup_timeout_s,
                                           f"offload-parity-{name}-")
    results = []
    try:
        for label, tokens in sequence():
            if label == "after-idle" and name == "offload":
                time.sleep(0.1)
                expected = RESIDENT_TOKENS + (PARKED_TOKENS if args.idle_prefetch else 0)
                stats = server_parity.poll_stats(
                    port, lambda row: row["prefill_cache_tokens"] == expected, 5)
                if stats["prefill_cache_tokens"] != expected:
                    bench.fail(f"expected {expected} resident tokens after idle, "
                               f"got {stats['prefill_cache_tokens']}", bench.EXIT_PARTIAL)
            results.append({"label": label, **generate(port, tokens)})
    finally:
        bench.stop_server(process)
    return results, Path(log_path).read_text(errors="replace")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--port", type=int, default=18081)
    p.add_argument("--startup-timeout-s", type=float, default=900)
    p.add_argument("--async-offload", action="store_true")
    p.add_argument("--idle-prefetch", action="store_true")
    p.add_argument("--paged", action="store_true")
    args = p.parse_args(argv)

    config = Path(tempfile.mkdtemp(prefix="offload-parity-")) / "kvcfg.json"
    config.write_text(json.dumps({
        "schema": "kv-cache-config.v1", "kv_tier": "host_offload",
        "host_cache_tokens": 16384, "async_offload": args.async_offload,
        "idle_prefetch": args.idle_prefetch,
        "backend": "paged_radix" if args.paged else "contiguous_snapshot",
    }))

    reference, _ = run(args, "reference", ["--prefill-cache-tokens", "0"])
    # Device budget: one 1024-token prompt plus a little, so every new prompt
    # parks the previous one.
    offload, log = run(args, "offload",
                       ["--prefill-cache-tokens", "1200",
                        "--prefill-cache-entries", "8",
                        "--kv-cache-config", str(config)])

    failures = 0
    for ref, got in zip(reference, offload):
        same = ref["tokens"] == got["tokens"]
        cache_n = got["timings"]["cache_n"]
        print(f"{ref['label']:<12} tokens {'match' if same else 'DIFFER'}  "
              f"cache_n={cache_n:<5} prompt_ms={got['timings']['prompt_ms']:.1f} "
              f"(reference prompt_ms={ref['timings']['prompt_ms']:.1f})")
        failures += 0 if same else 1

    summary = re.search(r"host tier: demotions=(\d+) \(([\d.]+) ms\) "
                        r"promotions=(\d+) \(([\d.]+) ms\)", log)
    if summary is None:
        print("FAIL: the offload server printed no host-tier summary")
        return 1
    demotions, promotions = int(summary.group(1)), int(summary.group(3))
    print(f"host tier: demotions={demotions} ({summary.group(2)} ms) "
          f"promotions={promotions} ({summary.group(4)} ms)")
    if demotions == 0 or promotions == 0:
        print("FAIL: nothing was parked and rebuilt, so the match proves nothing")
        return 1
    # The rebuilt entries must actually have served their requests.
    print(f"mean demotion {float(summary.group(2)) / demotions:.1f} ms, "
          f"mean promotion {float(summary.group(4)) / promotions:.1f} ms")
    if args.idle_prefetch:
        idle = re.search(r"idle prefetch: promotions=(\d+) hits=(\d+)", log)
        if not idle or idle.groups() != ("1", "1"):
            print("FAIL: expected exactly one idle promotion and one hit")
            failures += 1
        else:
            print(idle.group(0))
    for label, expected in (("A-again", PROMPT_TOKENS), ("A-extended", PROMPT_TOKENS),
                            ("B-again", PROMPT_TOKENS), ("after-idle", PARKED_TOKENS)):
        got = next(r for r in offload if r["label"] == label)
        if got["timings"]["cache_n"] != expected:
            print(f"FAIL: {label} did not reuse exactly {expected} tokens")
            failures += 1
    if failures:
        print(f"FAIL: {failures} problem(s)")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
