#!/usr/bin/env python3
"""Parity check for persist: the prompt cache survives a restart.

Server 1 answers a few requests and is stopped, which saves its cache to disk.
Server 2 starts with the same config and must restore it: the same prompts hit
(exact and as a prefix) and generate exactly what a cache-off reference does.
Also checks that a saved file for another model is ignored, not trusted.

  python3 benchmark/harness/persist_parity.py --model <gguf> \
      --server build-cuda-release/inference/instinct-server
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

NEW = 16


def generate(port: int, tokens: list[int]) -> dict:
    body = bench.generate_body(bench.token_csv(tokens), NEW, 1, eos=-1,
                               temperature=0.0).encode()
    return bench.http_json(f"http://127.0.0.1:{port}/generate", 600, body)[1]


def run(args, extra: list[str], prompts: list[list[int]]) -> tuple[list[dict], str]:
    command = [str(args.server), "--model", str(args.model), "--backend", "cuda",
               "--port", str(args.port)] + extra
    bench.check_gpu_idle(bench.hardware_info())
    process, log_path = bench.start_server(command, args.port, args.startup_timeout_s,
                                           "persist-parity-")
    try:
        replies = [generate(args.port, p) for p in prompts]
    finally:
        bench.stop_server(process, timeout_s=300)
    return replies, Path(log_path).read_text(errors="replace")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--port", type=int, default=18084)
    p.add_argument("--startup-timeout-s", type=float, default=900)
    args = p.parse_args(argv)

    work = Path(tempfile.mkdtemp(prefix="persist-parity-"))
    saved = work / "cache.bin"
    config = work / "kvcfg.json"
    config.write_text('{"schema": "kv-cache-config.v1", "kv_tier": "host_offload", '
                      f'"host_cache_tokens": 16384, "persist": true, "persist_path": "{saved}"}}')
    cached = ["--kv-cache-config", str(config), "--prefill-cache-tokens", "4096"]

    a, b = bench.range_prompt_tokens(1000, 1024), bench.range_prompt_tokens(5000, 1024)
    a_ext = a + bench.range_prompt_tokens(20000, 64)
    reference, _ = run(args, ["--prefill-cache-tokens", "0"], [a, b, a_ext])
    first, log1 = run(args, cached, [a, b])
    print(f"server 1 log: {re.findall(r'saved .*', log1)}")
    if not saved.exists():
        print("FAIL: server 1 did not write the cache file")
        return 1
    print(f"cache file: {saved.stat().st_size / 2**20:.0f} MiB")
    second, log2 = run(args, cached, [a, b, a_ext])
    restored = re.search(r"restored (\d+) cached prompts", log2)
    print(f"server 2 log: {re.findall(r'restored .*', log2)}")

    failures = 0
    if restored is None or int(restored.group(1)) < 2:
        print("FAIL: server 2 restored nothing")
        failures += 1
    for label, ref, got in zip(("A (exact)", "B (exact)", "A+ (prefix)"), reference, second):
        same = ref["tokens"] == got["tokens"]
        t = got["timings"]
        print(f"{label:<12} tokens {'match' if same else 'DIFFER'}  cache_n={t['cache_n']:<5} "
              f"prompt_ms={t['prompt_ms']:.1f} (reference {ref['timings']['prompt_ms']:.1f})")
        failures += 0 if same else 1
        if t["cache_n"] < 1024:
            print(f"FAIL: {label} did not use the restored cache")
            failures += 1

    # A file for another model must be ignored, never loaded.
    saved.write_bytes(saved.read_bytes()[:64] + b"\0" * 64)
    third, log3 = run(args, cached, [a])
    if "ignoring" not in log3 or third[0]["timings"]["cache_n"] != 0:
        print("FAIL: a corrupt cache file was not ignored")
        failures += 1
    print("PASS" if not failures else f"FAIL: {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
