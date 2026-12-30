#!/usr/bin/env python3
"""One fixed 24G pressure point: four 32K tasks, main versus host extents."""

import argparse
import json
import os
import re
import socket
import statistics
import time
import urllib.request
from pathlib import Path

import bench
import cache_retention as replay
from cache_retention_gpu import Guard, file_sha256


def task_for(index, hot_task):
    if hot_task is None:
        return index % 4
    return hot_task if index % 2 == 0 else (index // 2) % 3


def measure(server, model, gpu, out, name, suffix_tokens=0, hot_task=None,
            shared_prefix=0, checkpoint=0):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = out / "kv-config.json"
    config.write_text(json.dumps({"schema": "kv-cache-config.v1", "backend": "paged_radix",
                                  "kv_tier": "host_offload", "host_cache_tokens": 524288,
                                  "paged_reserve_mib": 3584, "prefill_chunk": 128,
                                  "prefix_checkpoint_tokens": checkpoint}))
    command = [str(server), "--model", str(model), "--backend", "cuda", "--port", str(port),
               "--kv-cache-config", str(config), "--prefill-cache-tokens", "1048576",
               "--prefill-cache-entries", "12", "--max-concurrency", "1"]
    log = out / f"{name}.server.log"
    guard = Guard(command, gpu, log, allowed_pids=(os.getppid(),))
    base = f"http://127.0.0.1:{port}"
    setup = []
    samples = []
    golden = {}
    sampler = None
    stats = {}
    started = time.monotonic()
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
        prompts = [list(range(1000 + index * 40000, 1000 + index * 40000 + 32768))
                   for index in range(4)]
        if shared_prefix:
            for prompt in prompts[1:]:
                prompt[:shared_prefix] = prompts[0][:shared_prefix]
        for index, prompt in enumerate(prompts):
            body = bench.parity_generate_body(bench.token_csv(prompt), 8, stream=True)
            result = bench.instinct_stream(base + "/generate", 600, body)
            reused = shared_prefix if index else 0
            if (len(result.tokens) != 8 or result.timings["cache_n"] != reused
                    or result.timings["prompt_n"] != 32768 - reused):
                raise RuntimeError("setup did not prefill the expected fresh task suffix")
            golden[index] = result.tokens
            setup.append({"task": index, "wall_ms": result.wall_s * 1000,
                          "ttft_ms": result.ttft_s * 1000, "timings": result.timings})
            print(f"{name}: setup task {index}, {result.wall_s:.3f}s", flush=True)
        for index in range(32):
            task = task_for(index, hot_task)
            fresh = 0 if task == hot_task else suffix_tokens
            cached = len(prompts[task])
            if fresh:
                start = 180000 + index * suffix_tokens
                prompts[task].extend(range(start, start + fresh))
            result = bench.instinct_stream(base + "/generate", 600,
                                          bench.parity_generate_body(bench.token_csv(prompts[task]), 8, stream=True))
            if (len(result.tokens) != 8 or result.timings["cache_n"] != cached
                    or result.timings["prompt_n"] != fresh
                    or (not fresh and result.tokens != golden[task])):
                raise RuntimeError("host hit changed tokens or recomputed the prompt")
            if fresh:
                golden[f"request-{index}"] = result.tokens
            samples.append({"task": task, "wall_ms": result.wall_s * 1000,
                            "ttft_ms": result.ttft_s * 1000, "timings": result.timings})
            if index % 8 == 7:
                print(f"{name}: {index + 1}/32 pressure hits complete", flush=True)
        with urllib.request.urlopen(base + "/stats", timeout=10) as response:
            stats = json.load(response)
        elapsed_s = time.monotonic() - started
    finally:
        memory = sampler.stop() if sampler else {}
        guard.finish(stop=True)
    text = log.read_text()
    pool = re.search(r"paged KV pool: (\d+) blocks, (\d+) tokens", text)
    host = re.search(r"host tier: demotions=(\d+) \(([\d.]+) ms\) promotions=(\d+) \(([\d.]+) ms\)", text)
    residency_match = re.search(r"KV residency: cached=(\d+) nodes=(\d+) hits=(\d+) restored=(\d+) evicted=(\d+) sources=(\d+)", text)
    residency = (dict(zip(("cached", "nodes", "hits", "restored", "evicted", "sources"),
                          map(int, residency_match.groups()))) if residency_match else None)
    pressure = (residency["restored"] > 0 and residency["evicted"] > 0 and residency["sources"] >= 4
                if residency else host is not None and int(host[3]) >= 32)
    if (not pool or not host or not pressure or int(pool[2]) >= 4 * 32768
            or (residency and residency["cached"] > int(pool[1]))):
        raise RuntimeError("the fixed point did not produce host pressure and promotions")
    return {"name": name, "binary_sha256": file_sha256(server), "setup": setup,
            "shared_prefix_tokens": shared_prefix, "prefix_checkpoint_tokens": checkpoint,
            "samples": samples, "golden_tokens": golden, "stats": stats, "memory": memory,
            "pool_tokens": int(pool[2]), "demotions": int(host[1]), "demote_ms": float(host[2]),
            "kv_residency": residency,
            "promotions": int(host[3]), "promote_ms": float(host[4]), "elapsed_s": elapsed_s,
            "median_ttft_ms": statistics.median(row["ttft_ms"] for row in samples),
            "median_wall_ms": statistics.median(row["wall_ms"] for row in samples),
            "steady_wall_ms": sum(row["wall_ms"] for row in samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--suffix-tokens", type=int, choices=(0, 128), default=0)
    parser.add_argument("--candidate-first", action="store_true")
    parser.add_argument("--hot-task", type=int, choices=(3,), default=None)
    parser.add_argument("--shared-prefix-tokens", type=int, choices=(0, 16384), default=0)
    parser.add_argument("--candidate-checkpoint-tokens", type=int, choices=(0, 16384), default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.hot_task is not None and args.suffix_tokens != 128:
        parser.error("--hot-task requires --suffix-tokens 128")
    if args.shared_prefix_tokens and (args.hot_task is not None or args.suffix_tokens != 128):
        parser.error("shared-prefix workload requires uniform --suffix-tokens 128")
    if args.candidate_checkpoint_tokens and args.shared_prefix_tokens != args.candidate_checkpoint_tokens:
        parser.error("candidate checkpoint must match the shared-prefix boundary")
    if os.environ.get("VRAM_CAP_MIB") != "24564":
        parser.error("run under vram_cap.py --limit-mib 24564")
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    order = [("base", args.base), ("candidate", args.candidate)]
    if args.candidate_first:
        order.reverse()
    for name, server in order:
        result = measure(server.resolve(), args.model.resolve(), args.gpu, args.out, name,
                         args.suffix_tokens, args.hot_task, shared_prefix=args.shared_prefix_tokens,
                         checkpoint=args.candidate_checkpoint_tokens if name == "candidate" else 0)
        results.append(result)
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    results.sort(key=lambda result: result["name"] != "base")
    if results[0]["golden_tokens"] != results[1]["golden_tokens"]:
        raise RuntimeError("base and candidate generated different tokens")
    def shape(result):
        return [(row["task"], row["timings"]["cache_n"], row["timings"]["prompt_n"])
                for row in result["samples"]]
    if shape(results[0]) != shape(results[1]):
        raise RuntimeError("base and candidate measured different request shapes")
    max_lengths = {task: 32768 for task in range(4)}
    for row in results[0]["samples"]:
        max_lengths[row["task"]] = max(max_lengths[row["task"]],
            row["timings"]["cache_n"] + row["timings"]["prompt_n"])
    working_set = sum(max_lengths.values())
    report = {"provenance": replay.source_identity(), "cap_mib": 24564,
              "run_order": [name for name, _ in order],
              "prompt_tokens": 32768, "tasks": 4,
              "initial_working_set_tokens": 131072,
              "working_set_tokens": working_set,
              "shared_prefix_tokens": args.shared_prefix_tokens,
              "logical_unique_working_set_tokens": working_set - 3 * args.shared_prefix_tokens,
              "new_tokens_per_request": None if args.hot_task is not None else args.suffix_tokens,
              "fresh_tokens_per_request": [row["timings"]["prompt_n"] for row in results[0]["samples"]],
              "max_prompt_tokens": max(max_lengths.values()),
              "hot_task": args.hot_task,
              "concurrency": 1, "output_tokens": 8, "measured_requests": 32,
              "results": results,
              "speedups": {metric: results[0][metric] / results[1][metric] if results[1][metric] else None
                           for metric in ("median_ttft_ms", "median_wall_ms", "steady_wall_ms", "promote_ms", "elapsed_s")}}
    (args.out / "ab.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["speedups"], indent=2), flush=True)


if __name__ == "__main__":
    main()
