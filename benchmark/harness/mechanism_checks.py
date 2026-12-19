#!/usr/bin/env python3
"""End-to-end checks that two switches change behavior the way they claim to.

pin    A parent request sent with pin=600 must still hit after enough other
       requests to evict it; without the switch it is evicted (LRU).
dedup  Two concurrent requests sharing a long prefix: with pending_dedup the
       second waits for the first's prefill and reuses it, so the pair forwards
       the shared tokens once; without it both prefill them.

  python3 benchmark/harness/mechanism_checks.py --model <gguf> \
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


def generate(port: int, tokens: list[int], pin: int = 0) -> dict:
    body = bench.generate_body(bench.token_csv(tokens), 1, 1, eos=-1, temperature=0.0)
    if pin:
        body += f"&pin={pin}"
    return bench.http_json(f"http://127.0.0.1:{port}/generate", 900, body.encode())[1]


def start(args, keys: dict, extra: list[str]):
    config = Path(tempfile.mkdtemp(prefix="mechanism-")) / "kvcfg.json"
    import json
    config.write_text(json.dumps({"schema": "kv-cache-config.v1", **keys}))
    command = [str(args.server), "--model", str(args.model), "--backend", "cuda",
               "--port", str(args.port), "--kv-cache-config", str(config)] + extra
    bench.check_gpu_idle(bench.hardware_info())
    return bench.start_server(command, args.port, args.startup_timeout_s, "mechanism-")


def pin_run(args, on: bool) -> int:
    process, _ = start(args, {"semantic_pin": True} if on else {},
                       ["--prefill-cache-tokens", "3500", "--prefill-cache-entries", "8"])
    try:
        parent = bench.range_prompt_tokens(1000, 1024)
        generate(args.port, parent, pin=600)
        for i in range(4):                                  # enough to push the parent out
            generate(args.port, bench.range_prompt_tokens(20000 + i * 2000, 1024))
        return generate(args.port, parent + bench.range_prompt_tokens(90000, 16))["timings"]["cache_n"]
    finally:
        bench.stop_server(process)


def dedup_run(args, on: bool) -> tuple[int, int, int]:
    process, _ = start(args, {"pending_dedup": True} if on else {},
                       ["--max-concurrency", "2", "--prefill-cache-tokens", "16384"])
    try:
        shared = bench.range_prompt_tokens(1000, 2048)
        replies: dict[str, dict] = {}

        def send(name: str, tail_start: int) -> None:
            replies[name] = generate(args.port, shared + bench.range_prompt_tokens(tail_start, 64))

        threads = [threading.Thread(target=send, args=("first", 50000)),
                   threading.Thread(target=send, args=("second", 60000))]
        threads[0].start()
        time.sleep(0.3)               # the first is mid-prefill when the second arrives
        threads[1].start()
        for t in threads:
            t.join()
        forwarded = sum(r["timings"]["prompt_n"] for r in replies.values())
        return forwarded, replies["first"]["timings"]["cache_n"], replies["second"]["timings"]["cache_n"]
    finally:
        bench.stop_server(process)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--port", type=int, default=18086)
    p.add_argument("--startup-timeout-s", type=float, default=900)
    args = p.parse_args(argv)

    failures = 0
    off, on = pin_run(args, False), pin_run(args, True)
    print(f"pin: follow-up cache_n  off={off}  on={on}")
    if off >= 1024 or on < 1024:
        print("FAIL: expected a miss without the pin and a hit with it")
        failures += 1

    off_f, off_a, off_b = dedup_run(args, False)
    on_f, on_a, on_b = dedup_run(args, True)
    print(f"dedup: tokens forwarded by the pair  off={off_f}  on={on_f}  "
          f"(second's cache_n off={off_b} on={on_b})")
    if not (on_f < off_f and on_b >= 2048 and off_b < 2048):
        print("FAIL: dedup did not remove the duplicated prefill")
        failures += 1
    print("PASS" if not failures else f"FAIL: {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
