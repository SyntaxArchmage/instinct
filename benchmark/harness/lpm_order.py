#!/usr/bin/env python3
"""Check schedule_policy: lpm changes the order waiting requests are served.

With one executor slot busy on a long cold prompt, a cold request and then a
request whose prompt is mostly cached both wait. First-come-first-served runs
the cold one next; longest-prefix-match runs the cached one next, so it finishes
first. The cache is warmed with the hot prompt before the race.

  python3 benchmark/harness/lpm_order.py --model <gguf> \
      --server build-cuda-release/inference/instinct-server
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402


def generate(port: int, tokens: list[int], new: int = 1) -> dict:
    body = bench.generate_body(bench.token_csv(tokens), new, 1, eos=-1, temperature=0.0).encode()
    return bench.http_json(f"http://127.0.0.1:{port}/generate", 900, body)[1]


def race(args, policy: str) -> list[str]:
    config = Path(tempfile.mkdtemp(prefix="lpm-order-")) / "kvcfg.json"
    config.write_text(f'{{"schema": "kv-cache-config.v1", "schedule_policy": "{policy}"}}')
    command = [str(args.server), "--model", str(args.model), "--backend", "cuda",
               "--port", str(args.port), "--max-concurrency", "1",
               "--kv-cache-config", str(config), "--prefill-cache-tokens", "8192"]
    bench.check_gpu_idle(bench.hardware_info())
    process, _ = bench.start_server(command, args.port, args.startup_timeout_s, "lpm-order-")
    finished: list[str] = []
    lock = threading.Lock()
    try:
        hot = bench.range_prompt_tokens(1000, 1024)
        generate(args.port, hot)                                    # warm the cache
        blocker = bench.range_prompt_tokens(30000, 2048)            # cold, keeps the slot busy
        cold = bench.range_prompt_tokens(60000, 1024)               # cold, arrives first
        cached = hot + bench.range_prompt_tokens(90000, 32)         # mostly cached, arrives second

        def send(name: str, tokens: list[int]) -> None:
            generate(args.port, tokens)
            with lock:
                finished.append(name)

        threads = []
        for name, tokens, delay in (("blocker", blocker, 0.0), ("cold", cold, 0.4),
                                    ("cached", cached, 0.2)):
            time.sleep(delay)
            t = threading.Thread(target=send, args=(name, tokens))
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
    finally:
        bench.stop_server(process)
    return finished


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--port", type=int, default=18085)
    p.add_argument("--startup-timeout-s", type=float, default=900)
    args = p.parse_args(argv)

    fcfs, lpm = race(args, "fcfs"), race(args, "lpm")
    print(f"fcfs finish order: {fcfs}")
    print(f"lpm  finish order: {lpm}")
    failures = 0
    if fcfs[1:] != ["cold", "cached"]:
        print("FAIL: fcfs did not serve the cold request before the cached one")
        failures += 1
    if lpm[1:] != ["cached", "cold"]:
        print("FAIL: lpm did not serve the cached request first")
        failures += 1
    print("PASS" if not failures else f"FAIL: {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
