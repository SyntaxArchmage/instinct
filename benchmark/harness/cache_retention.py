#!/usr/bin/env python3
"""Exploratory, ancestor-closed cache replay; no engine promotion gate."""

from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import heapq
import json
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ("lru", "lfu", "slru", "priority", "session", "branch", "free-tail")


class Tree:
    def __init__(self):
        self.parent = [-1]
        self.depth = [0]
        self.index = {}

    def path(self, blocks):
        parent = 0
        path = []
        for block in blocks:
            key = (parent, block)
            node = self.index.get(key)
            if node is None:
                node = len(self.parent)
                self.index[key] = node
                self.parent.append(parent)
                self.depth.append(self.depth[parent] + 1)
            parent = node
            path.append(node)
        return path


class Cache:
    def __init__(self, tree, capacity, policy, free_blocks=0, opening_blocks=32):
        if capacity < 1 or policy not in POLICIES:
            raise ValueError("invalid cache configuration")
        self.tree = tree
        self.capacity = capacity
        self.policy = policy
        self.free_blocks = free_blocks
        self.opening_blocks = opening_blocks
        self.resident = set()
        self.count = collections.Counter()
        self.last = collections.Counter()
        self.live_children = collections.Counter()
        self.observed_children = collections.defaultdict(set)
        self.chain_end = {}
        self.owner = {}
        self.session_last = {}
        self.leaves = []
        self.tick = 0
        self.evictions = 0
        self.free_evictions = 0

    def key(self, node):
        recency = self.last[node]
        if self.policy == "lfu":
            score = (self.count[node], recency)
        elif self.policy == "slru":
            score = (int(self.count[node] >= 2), recency)
        elif self.policy == "priority":
            score = (int(self.tree.depth[node] <= self.opening_blocks), recency)
        elif self.policy == "session":
            score = (self.session_last.get(self.owner.get(node), 0), recency)
        elif self.policy == "free-tail":
            distance = self.chain_end[node] - self.tree.depth[node] + 1
            score = (int(distance > self.free_blocks), recency)
        else:
            score = (recency,)
        return (*score, -self.tree.depth[node], node)

    def push(self, node):
        if node in self.resident and self.live_children[node] == 0:
            heapq.heappush(self.leaves, (self.key(node), node))

    def victim(self, protected):
        skipped = []
        try:
            while self.leaves:
                key, node = heapq.heappop(self.leaves)
                if node not in self.resident or self.live_children[node]:
                    continue
                if key != self.key(node):
                    self.push(node)
                    continue
                if node in protected:
                    skipped.append((key, node))
                    continue
                return node
            raise RuntimeError("no unprotected leaf despite sufficient capacity")
        finally:
            for entry in skipped:
                heapq.heappush(self.leaves, entry)

    def remove(self, node):
        if self.live_children[node]:
            raise RuntimeError("attempt to evict an ancestor")
        if self.policy == "free-tail":
            distance = self.chain_end[node] - self.tree.depth[node] + 1
            self.free_evictions += distance <= self.free_blocks
        self.resident.remove(node)
        self.evictions += 1
        parent = self.tree.parent[node]
        self.live_children[parent] -= 1
        self.push(parent)

    def access(self, path, session):
        if len(path) > self.capacity:
            raise ValueError("request exceeds cache capacity; admission not modeled")
        self.tick += 1
        self.session_last[session] = self.tick
        hit = 0
        for node in path:
            if node not in self.resident:
                break
            hit += 1
        for node in path:
            self.observed_children[self.tree.parent[node]].add(node)
            self.last[node] = self.tick
            self.count[node] += 1
            self.owner[node] = session
        for node in reversed(path):
            children = self.observed_children[node]
            self.chain_end[node] = (
                self.chain_end[next(iter(children))]
                if len(children) == 1 else self.tree.depth[node])
            self.push(node)
        protected = set(path)
        deficit = len(self.resident) + len(path) - hit - self.capacity
        while deficit > 0:
            node = self.victim(protected)
            while True:
                parent = self.tree.parent[node]
                self.remove(node)
                deficit -= 1
                if (self.policy != "branch" or deficit <= 0 or parent == 0
                        or parent in protected or self.live_children[parent]
                        or len(self.observed_children[parent]) != 1):
                    break
                node = parent
        for node in path[hit:]:
            self.resident.add(node)
            self.live_children[self.tree.parent[node]] += 1
        if path:
            self.push(path[-1])
        if len(self.leaves) > max(1024, 4 * self.capacity):
            self.leaves = []
            for node in self.resident:
                self.push(node)
        return hit


def belady_relaxation(paths, capacity):
    accesses = [node for path in paths for node in path]
    future = collections.defaultdict(collections.deque)
    for position, node in enumerate(accesses):
        future[node].append(position)
    resident = set()
    heap = []
    next_use = {}
    misses = 0
    for position, node in enumerate(accesses):
        future[node].popleft()
        if node not in resident:
            misses += 1
            if len(resident) == capacity:
                while heap:
                    neg_next, victim = heapq.heappop(heap)
                    if victim in resident and -neg_next == next_use[victim]:
                        resident.remove(victim)
                        break
            resident.add(node)
        upcoming = future[node][0] if future[node] else math.inf
        next_use[node] = upcoming
        heapq.heappush(heap, (-upcoming, node))
    return misses


def fixture(path, order, sessions):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    rows = rows[:sessions]
    if not rows or any("hash_ids" not in request
                       for row in rows for request in row["requests"]):
        raise ValueError("fixture must contain ordered hash_ids; length metadata is insufficient")
    records = []
    for session, row in enumerate(rows):
        for index, request in enumerate(row["requests"]):
            if order in ("aligned-start", "chronological"):
                key = (request["t"], session, index)
            elif order == "round-robin":
                key = (index, session)
            else:
                key = (index // 5, session, index)
            records.append((key, session, request["hash_ids"]))
    return [(session, blocks) for _, session, blocks in sorted(records)]


def synthetic(name):
    trunk = list(range(32))
    branches = [trunk + list(range(1000 + branch * 512, 1256 + branch * 512))
                for branch in range(8)]
    if name == "task-switch":
        return [(session, branches[session] + [10000 + step])
                for step in range(8) for session in (0, 1, 2, 0, 3, 4, 0, 5, 6, 7, 0)]
    if name == "new-task":
        return [(session, branches[session]) for session in range(8)] + [
            (8, trunk + list(range(20000, 20256)))] * 8
    return [(session, branches[session] + [10000 + step])
            for step in range(8) for session in range(8)]


def curve_time(tokens, curve):
    points = [(0, 0.0), *sorted(curve)]
    index = bisect.bisect_left([point[0] for point in points], tokens)
    if index == 0:
        return 0.0
    index = min(index, len(points) - 1)
    low, high = points[index - 1], points[index]
    return low[1] + (tokens - low[0]) * (high[1] - low[1]) / (high[0] - low[0])


def replay(records, capacity_tokens, block_tokens, policy, free_tokens, curve=None,
           transfer_us=None):
    if curve:
        if (transfer_us is None or not math.isfinite(transfer_us) or transfer_us <= 0
                or any(not math.isfinite(seconds) or tokens <= 0 or seconds <= 0
                       for tokens, seconds in curve)
                or any(first[0] >= second[0] or first[1] >= second[1]
                       for first, second in zip(curve, curve[1:]))):
            raise ValueError("calibration must be finite, positive and strictly increasing")
    tree = Tree()
    paths = [tree.path(blocks) for _, blocks in records]
    capacity = capacity_tokens // block_tokens
    cache = Cache(tree, capacity, policy, free_tokens // block_tokens)
    seen = set()
    misses = restores = compulsory = hit_blocks = 0
    request_metrics = []
    for (session, _), path in zip(records, paths):
        known = 0
        for node in path:
            if node not in seen:
                break
            known += 1
        hit = cache.access(path, session)
        novel = len(path) - known
        lost = known - hit
        seen.update(path)
        hit_blocks += hit
        misses += len(path) - hit
        restores += lost
        compulsory += novel
        request_metrics.append({"hit_blocks": hit, "restore_blocks": lost,
                                "new_blocks": novel, "depth_blocks": len(path)})
    result = {"policy": policy, "capacity_tokens": capacity * block_tokens,
              "block_tokens": block_tokens,
              "free_tokens": free_tokens if policy == "free-tail" else 0,
              "requests": len(records), "unique_tree_tokens": (len(tree.parent) - 1) * block_tokens,
              "hit_tokens": hit_blocks * block_tokens,
              "no_host_recompute_tokens": misses * block_tokens,
              "compulsory_tokens": compulsory * block_tokens,
              "unlimited_host_restore_tokens": restores * block_tokens,
              "evictions": cache.evictions,
              "free_evictions": cache.free_evictions,
              "request_metrics": request_metrics}
    if curve and transfer_us is not None:
        result.update(calibrated_predictions(result, curve, transfer_us))
    return result


def source_identity():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)
    sources = [ROOT / path for path in (
        "benchmark/harness/cache_retention.py", "benchmark/harness/cache_retention_gpu.py",
        "benchmark/harness/test_cache_retention.py", "benchmark/harness/cache_retention_fixture.py",
        "benchmark/harness/cache_retention_24g.py",
        "benchmark/harness/cache_retention_queue.py",
        "benchmark/harness/cache_retention_dedup.py",
        "benchmark/harness/cache_retention_warm_suffix.py",
        "inference/tests/unit/probe_cuda_retention.cpp",
        "inference/tests/unit/test_cuda_host_extents.cpp",
        "inference/tests/unit/test_cuda_layer_reload.cpp",
        "inference/models/qwen3.8-27b/cuda/model.h",
        "inference/models/qwen3.8-27b/cuda/model.cu",
        "inference/models/qwen3.8-27b/cuda/paged_kv.h",
        "inference/models/qwen3.8-27b/cuda/paged_model.h",
        "inference/models/qwen3.8-27b/cuda/paged_reload.h",
        "inference/include/scheduler/residency_tree.h",
        "inference/include/scheduler/kv_claims.h",
        "inference/include/frontend/prefill_cache.h",
        "inference/include/frontend/session.h",
        "inference/tests/unit/test_residency_tree.cpp",
        "inference/tests/unit/test_kv_claims.cpp",
        "inference/tests/unit/test_prefill_cache.cpp",
        "inference/tests/unit/test_cuda_residency.cpp",
        "inference/tests/unit/test_cuda_device_buffer.cpp",
        "inference/src/runtime/cuda/pinned_buffer.h",
        "inference/src/runtime/cuda/pinned_buffer.cpp",
        "inference/apps/server/main.cpp",
        "CMakeLists.txt", "inference/CMakeLists.txt")]
    return {"commit": commit, "dirty": bool(subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=ROOT)),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sources if path.exists()}}


def calibrated_predictions(result, curve, transfer_us):
    no_host = serial = pipeline = 0.0
    block_tokens = result.get("block_tokens", 64)
    for request in result["request_metrics"]:
        depth = request["depth_blocks"] * block_tokens
        known = depth - request["new_blocks"] * block_tokens
        if depth > max(point[0] for point in curve):
            raise ValueError("prefill calibration does not cover replay depth")
        total = curve_time(depth, curve)
        new = max(0.0, total - curve_time(known, curve))
        restore = request["restore_blocks"] * block_tokens * transfer_us / 1e6
        no_host += max(0.0, total - curve_time(request["hit_blocks"] * block_tokens, curve))
        serial += new + restore
        pipeline += new + max(0.0, restore - new)
    return {"predicted_no_host_prefill_s": no_host,
            "predicted_serial_host_prefill_s": serial,
            "predicted_ideal_pipeline_prefill_s": pipeline}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=24)
    parser.add_argument("--capacities", default="131072,262144,524288,1048576")
    parser.add_argument("--free-tokens", default="1024,8192,32768,131072")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--orders", default="aligned-start,round-robin,task-bursts,task-switch,new-task,subagents")
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text()) if args.calibration else {}
    curve = calibration.get("prefill_curve")
    transfer_us = calibration.get("transfer_us_per_token")
    results = []
    bounds = []
    for scenario in args.orders.split(","):
        if scenario not in ("aligned-start", "chronological", "round-robin", "task-bursts", "task-switch", "new-task", "subagents"):
            parser.error("unknown scenario")
        generated = scenario in ("task-switch", "new-task", "subagents")
        records = synthetic(scenario) if generated else fixture(args.fixture, scenario, args.sessions)
        capacities = (32768, 65536, 98304) if generated else tuple(map(int, args.capacities.split(",")))
        tree = Tree()
        paths = [tree.path(blocks) for _, blocks in records]
        for capacity in capacities:
            bounds.append({"scenario": scenario, "capacity_tokens": capacity,
                           "relaxed_belady_miss_tokens": belady_relaxation(paths, capacity // 64) * 64})
            for policy in POLICIES:
                allowances = tuple(map(int, args.free_tokens.split(","))) if policy == "free-tail" else (0,)
                for allowance in allowances:
                    result = replay(records, capacity, 64, policy, allowance, curve, transfer_us)
                    result.update({"scenario": scenario, "synthetic": generated})
                    results.append(result)
            print(f"{scenario} capacity={capacity}: complete", flush=True)
    metadata_path = args.fixture.with_suffix(".meta.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    report = {"provenance": source_identity(), "seed": 0, "fixture_metadata": metadata,
              "config_sha256": hashlib.sha256(json.dumps({
                  "sessions": args.sessions, "capacities": args.capacities,
                  "free_tokens": args.free_tokens, "block_tokens": 64,
                  "orders": args.orders,
                  "calibration": calibration}, sort_keys=True).encode()).hexdigest(),
              "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
              "block_tokens": 64, "kernel_tier": "not-applicable-cpu-simulation",
              "calibration": calibration, "bounds": bounds, "results": results,
              "limitations": ["Only chronological over a fixture with original timestamps represents the observed timeline.",
                              "Synthetic scenarios use invented shared trunks, not Owner block hashes.",
                              "Host estimates assume unlimited backing storage and prior write-through backups.",
                              "Ideal pipeline estimates omit layer fill/drain and shared PCIe contention.",
                              "Belady is an independent-block lower bound, not a realizable radix policy.",
                              "Scores resemble SGLang strategies; this is not SGLang end-to-end execution.",
                              "Output/decode time, live-request pinning across concurrent requests, and GDN checkpoints are omitted."]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
