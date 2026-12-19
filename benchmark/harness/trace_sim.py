#!/usr/bin/env python3
"""Trace-driven prefix-cache simulator on the AgentX corpus.

Replays every request's KV block ids (64 tokens per block) through an LRU block
cache with an optional host tier and reports how many prompt tokens still have
to be prefilled. It answers which mechanism is worth building, on the real
workload, before any GPU time is spent.

Model, deliberately simple:
  * A request hits the longest run of leading blocks found in the cache.
  * After a request all its blocks are device-resident (computed or reloaded).
  * Blocks are touched deepest-first, so LRU evicts leaves before shared
    prefixes, as a radix cache does.
  * Device overflow demotes to the host tier (LRU); host overflow drops.
  * `hash_id_scope` is local: ids only relate within one trace. Cross-session
    sharing is NOT in the data, so `--shared-prefix-blocks S` assumes every
    trace starts with the same S-block prefix and is reported as a sensitivity.
  * Lanes model concurrent tasks; idle gaps are capped like AgentX (300 s).
  * Block-level hits are an upper bound for this engine: a recurrent (GDN)
    state exists only where an entry was stored.

  python3 benchmark/harness/trace_sim.py benchmark/data/agentx/traces.jsonl
"""

from __future__ import annotations

import argparse
import heapq
import json
import multiprocessing
from array import array
from collections import OrderedDict


BLOCK_TOKENS = 64
BLOCK_BYTES = 64 * 131072          # f32 KV, 16 full-attention layers
MODEL_WINDOW = 262144              # qwen35.context_length
DATA: list = []                    # per trace: list of (t, in_tokens, block ids)


def load(path: str, window: int) -> list:
    traces = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            reqs = []
            for r in d["requests"]:
                if r.get("type") == "subagent":
                    reqs += [(y["t"], y["in"], y["hash_ids"]) for y in r["requests"]
                             if y.get("hash_ids")]
                elif r.get("hash_ids"):
                    reqs.append((r["t"], r["in"], r["hash_ids"]))
            reqs = sorted(((t, n, array("i", h)) for t, n, h in reqs if n <= window),
                          key=lambda r: r[0])
            if reqs:
                traces.append(reqs)
    return traces


def percentile(values: list, q: float) -> float:
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(q / 100 * len(ordered)))])


def timeline(traces: list, lanes: int, idle_cap: float) -> list:
    """(sim_time, trace_index, request) in time order. Each lane runs its traces
    back to back; gaps inside a trace are capped at `idle_cap`."""
    events = []
    clocks = [0.0] * lanes
    for index, reqs in enumerate(traces):
        lane = min(range(lanes), key=clocks.__getitem__)
        now, last = clocks[lane], reqs[0][0]
        for t, n, h in reqs:
            now += min(t - last, idle_cap)
            last = t
            events.append((now, index, n, h))
        clocks[lane] = now + 1.0
    events.sort(key=lambda e: e[0])
    return events


def simulate(cfg: dict) -> dict:
    device_cap, host_cap = cfg["device"], cfg["host"]
    shared = cfg["shared"]
    dev: OrderedDict = OrderedDict()
    host: OrderedDict = OrderedDict()
    total = reused_dev = reused_host = 0
    recompute = []

    def key(index, j, block):
        # The assumed shared prefix is keyed by position; everything else by
        # (trace, local id), because local ids mean nothing across traces.
        return j if j < shared else (index + 1) << 32 | int(block)

    for _, index, n_in, blocks in cfg["events"]:
        keys = [key(index, j, b) for j, b in enumerate(blocks)]
        hit_dev = hit_host = 0
        for k in keys:
            if k in dev:
                hit_dev += 1
            elif k in host:
                hit_host += 1
            else:
                break
        hits = hit_dev + hit_host
        total += n_in
        reused = min(hits * BLOCK_TOKENS, n_in)
        reused_dev += min(hit_dev * BLOCK_TOKENS, n_in)
        reused_host += reused - min(hit_dev * BLOCK_TOKENS, n_in)
        recompute.append(n_in - reused)
        for k in reversed(keys):           # deepest block becomes the oldest
            if k in dev:
                dev.move_to_end(k)
            else:
                host.pop(k, None)
                dev[k] = None
        while len(dev) > device_cap:
            old, _ = dev.popitem(last=False)
            if host_cap:
                host[old] = None
                if len(host) > host_cap:
                    host.popitem(last=False)
    return {
        "name": cfg["name"], "tokens": total,
        "hit_device": reused_dev / total, "hit_host": reused_host / total,
        "recomputed": sum(recompute) / total,
        "recompute_p50": percentile(recompute, 50),
        "recompute_p90": percentile(recompute, 90),
        "reload_gib": reused_host / BLOCK_TOKENS * BLOCK_BYTES / 2**30,
        "requests": len(recompute),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("traces")
    p.add_argument("--lanes", type=int, default=2, help="concurrent tasks")
    p.add_argument("--idle-cap-s", type=float, default=300.0)
    p.add_argument("--device-blocks", type=int, default=7000,
                   help="~56 GiB of KV on an 80 GB card after the weights")
    p.add_argument("--host-blocks", type=int, default=16384, help="~128 GiB")
    p.add_argument("--shared-prefix-blocks", type=int, nargs="*", default=[0, 256])
    p.add_argument("--prefill-tok-s", type=float, default=560.0)
    p.add_argument("--h2d-gb-s", type=float, default=46.0)
    args = p.parse_args()

    traces = load(args.traces, MODEL_WINDOW)
    events = timeline(traces, args.lanes, args.idle_cap_s)
    print(f"{len(traces)} traces, {len(events)} requests (<= {MODEL_WINDOW} tokens), "
          f"{args.lanes} lanes")

    big = 1 << 40
    cfgs = []
    for s in args.shared_prefix_blocks:
        tag = f"shared={s}"
        cfgs += [
            {"name": f"device only        {tag}", "device": args.device_blocks, "host": 0},
            {"name": f"device + host tier {tag}", "device": args.device_blocks, "host": args.host_blocks},
            {"name": f"unbounded (ceiling){tag}", "device": big, "host": 0},
        ]
    for c in cfgs:
        c["events"], c["shared"] = events, int(c["name"].rsplit("=", 1)[1])
    with multiprocessing.get_context("fork").Pool(min(len(cfgs), 12)) as pool:
        results = pool.map(simulate, cfgs)

    print(f"{'config':<34}{'dev hit':>8}{'host hit':>9}{'recompute':>10}"
          f"{'p50 tok':>9}{'p90 tok':>9}{'reload GiB':>11}{'est. hours':>11}")
    for r in results:
        seconds = (r["recomputed"] * r["tokens"]) / args.prefill_tok_s \
            + r["reload_gib"] * 2**30 / (args.h2d_gb_s * 1e9)
        print(f"{r['name']:<34}{r['hit_device']:>8.1%}{r['hit_host']:>9.1%}"
              f"{r['recomputed']:>10.1%}{r['recompute_p50']:>9.0f}"
              f"{r['recompute_p90']:>9.0f}{r['reload_gib']:>11.0f}{seconds / 3600:>11.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
