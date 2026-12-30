#!/usr/bin/env python3
"""Measure one warm suffix workload with resident and host-pressure prefixes."""

import argparse
import json
import os
import re
import statistics
import time
import urllib.request
from pathlib import Path

import bench
import cache_retention as replay
from cache_retention_gpu import Guard, file_sha256, snapshot


def request(base, tokens, cache_n, prompt_n):
    result = bench.instinct_stream(base + "/generate", 600,
                                  bench.parity_generate_body(bench.token_csv(tokens), 8, stream=True))
    if (len(result.tokens) != 8 or result.timings["cache_n"] != cache_n
            or result.timings["prompt_n"] != prompt_n):
        raise RuntimeError(f"unexpected cache reuse: {result.timings}")
    return {"tokens": result.tokens, "ttft_ms": result.ttft_s * 1000,
            "wall_ms": result.wall_s * 1000, "timings": result.timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("VRAM_CAP_MIB") != "24564":
        parser.error("run under vram_cap.py --limit-mib 24564")
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "kv-config.json"
    config.write_text(json.dumps({"schema": "kv-cache-config.v1", "backend": "paged_radix",
                                  "kv_tier": "host_offload", "host_cache_tokens": 1048576,
                                  "paged_reserve_mib": 3584, "prefill_chunk": 128}))
    port = bench.free_port()
    command = [str(args.server.resolve()), "--model", str(args.model.resolve()),
               "--backend", "cuda", "--port", str(port), "--kv-cache-config", str(config),
               "--prefill-cache-tokens", "1048576", "--prefill-cache-entries", "64",
               "--max-concurrency", "1"]
    log = args.out / "server.log"
    device = snapshot()[args.gpu]
    guard = Guard(command, args.gpu, log, allowed_pids=(os.getppid(),))
    base = f"http://127.0.0.1:{port}"
    prefixes = [list(range(1000 + task * 40000, 1000 + task * 40000 + 32768))
                for task in range(4)]
    report = {"provenance": replay.source_identity(), "server_sha256": file_sha256(args.server),
              "gpu": args.gpu, "device": device, "model": str(args.model.resolve()),
              "cap_mib": 24564, "prefix_tokens": 32768,
              "suffix_tokens": 1024, "tasks": 4, "output_tokens": 8, "setup": [],
              "resident_exact": [], "resident_suffix": [], "pressure_suffix": [],
              "resident_max_kv_tokens": 32768 + 8 * (1024 + 8)}
    sampler = None
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if guard.process.poll() is not None:
                raise RuntimeError("server exited before readiness")
            try:
                urllib.request.urlopen(base + "/health", timeout=1).close()
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("readiness timeout")
        sampler = bench.memory_sampler(guard.process.pid)
        report["setup"].append(request(base, prefixes[0], 0, 32768))
        print("resident prefix setup complete", flush=True)
        for _ in range(2):
            report["resident_exact"].append(request(base, prefixes[0], 32768, 0))
        for index in range(8):
            suffix = list(range(180000 + index * 1024, 181024 + index * 1024))
            row = request(base, prefixes[0] + suffix, 32768, 1024)
            report["resident_suffix"].append(row)
            print(f"resident suffix {index + 1}/8: prompt {row['timings']['prompt_ms']:.3f} ms", flush=True)
        for task in range(1, 4):
            report["setup"].append(request(base, prefixes[task], 0, 32768))
            print(f"pressure setup task {task} complete", flush=True)
        for index in range(8):
            task = index % 4
            suffix = list(range(188192 + index * 1024, 189216 + index * 1024))
            row = request(base, prefixes[task] + suffix, 32768, 1024)
            row["task"] = task
            report["pressure_suffix"].append(row)
            print(f"pressure suffix {index + 1}/8: prompt {row['timings']['prompt_ms']:.3f} ms", flush=True)
        with urllib.request.urlopen(base + "/stats", timeout=10) as response:
            report["stats"] = json.load(response)
    finally:
        if sampler:
            report["memory"] = sampler.stop()
        try:
            guard.finish(stop=True)
        finally:
            (args.out / "raw.json").write_text(json.dumps(report, indent=2) + "\n")
    text = log.read_text()
    pool = re.search(r"paged KV pool: (\d+) blocks, (\d+) tokens", text)
    host = re.search(r"host tier: demotions=(\d+) \(([\d.]+) ms\) promotions=(\d+) \(([\d.]+) ms\)", text)
    if (not pool or not host or int(pool[2]) >= 4 * 32768 or int(host[3]) != 8
            or int(pool[2]) <= report["resident_max_kv_tokens"]):
        raise RuntimeError("workload did not demonstrate host pressure")
    report.update({"pool_tokens": int(pool[2]), "demotions": int(host[1]),
                   "demote_ms": float(host[2]), "promotions": int(host[3]),
                   "promote_ms": float(host[4])})
    clone_ms = statistics.median(row["timings"]["prompt_ms"] for row in report["resident_exact"])
    for name in ("resident_suffix", "pressure_suffix"):
        report[name + "_median"] = {
            "prompt_ms": statistics.median(row["timings"]["prompt_ms"] for row in report[name]),
            "ttft_ms": statistics.median(row["ttft_ms"] for row in report[name]),
            "wall_ms": statistics.median(row["wall_ms"] for row in report[name])}
        report[name + "_mean"] = {
            "prompt_ms": statistics.mean(row["timings"]["prompt_ms"] for row in report[name]),
            "ttft_ms": statistics.mean(row["ttft_ms"] for row in report[name]),
            "wall_ms": statistics.mean(row["wall_ms"] for row in report[name])}
    report["resident_clone_ms"] = clone_ms
    report["estimated_T_new_ms"] = report["resident_suffix_median"]["prompt_ms"] - clone_ms
    if report["estimated_T_new_ms"] <= 0:
        raise RuntimeError("resident suffix did not exceed clone time")
    report["limitations"] = ["Resident clone subtraction estimates suffix computation plus host overhead.",
                             "Different fresh suffixes are used; pressure minus resident is not pure copy time.",
                             "No overlap is implemented; total T_new does not establish layer deadlines.",
                             "One fixed capacity and workload; no framework comparison or quality gate."]
    report["model_sha256"] = file_sha256(args.model)
    (args.out / "warm-suffix.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("estimated_T_new_ms", "pool_tokens",
                                                 "promotions", "resident_suffix_median",
                                                 "pressure_suffix_median")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
