#!/usr/bin/env python3
"""All-round metrics of the capped-memory replays.

    python3 benchmark/harness/serving_lib/metrics.py data/replay-cap [--json data/cap-summary.json]

Reads <dir>/<tier>g/<config>-rep<N>.json (not committed: per-request records),
prints one markdown table per tier and writes aggregates only. Every time is
measured at the client on the streamed reply, identically for both engines.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

CARD_TOTAL_MIB = 81559
# A request is good when its first token and its token spacing are both in time.
SLOS = {"1s/50ms": (1.0, 0.050), "2s/100ms": (2.0, 0.100), "5s/100ms": (5.0, 0.100)}


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q / 100 * len(ordered)))]


def run_metrics(data: dict) -> dict:
    rec = data["records"]
    begin = min(r["start"] for r in rec)
    end = max(r["start"] + r["latency"] for r in rec)
    wall = end - begin
    prompt, output = sum(r["len"] for r in rec), sum(r["out"] for r in rec)
    latency, ttft = [r["latency"] for r in rec], [r["ttft"] for r in rec]
    tpot = [r["tpot"] for r in rec if r["tpot"] is not None]
    gaps = [r["max_gap"] for r in rec if r["max_gap"] is not None]
    m = {"requests": len(rec),
         "wall_s": wall, "latency_sum_s": sum(latency), "latency_mean_s": sum(latency) / len(rec),
         **{f"latency_p{q}_s": pct(latency, q) for q in (50, 90, 99)},
         **{f"ttft_p{q}_s": pct(ttft, q) for q in (50, 90, 99)},
         **{f"tpot_p{q}_ms": 1000 * pct(tpot, q) for q in (50, 90, 99)},
         "stall_p99_s": pct(gaps, 99),
         "requests_per_s": len(rec) / wall, "output_tok_per_s": output / wall,
         "prompt_tok_per_s": prompt / wall}
    if all(record["computed"] is not None for record in rec):
        m["recomputed_pct"] = 100 * sum(record["computed"] for record in rec) / prompt
    for name, (first, spacing) in SLOS.items():
        good = [r for r in rec if r["ttft"] <= first and (r["tpot"] is None or r["tpot"] <= spacing)]
        m[f"slo_{name}_pct"] = 100 * len(good) / len(rec)
        m[f"goodput_{name}_req_s"] = len(good) / wall
    window = [s for s in data.get("samples", []) if begin <= s["t"] <= end]
    if window:
        power = sum(s["power_w"] for s in window) / len(window)
        m["power_w"] = power
        m["energy_j_per_output_tok"] = power * wall / output
        if data.get("cap_mib"):
            used = max(s["memory_mib"] for s in window) - (CARD_TOTAL_MIB - data["cap_mib"])
            m["peak_memory_gib"] = used / 1024
    return m


ROWS = [("recomputed_pct", "recomputed %", 1), ("latency_sum_s", "latency sum s", 0),
        ("latency_p50_s", "latency p50 s", 2), ("latency_p90_s", "latency p90 s", 2),
        ("latency_p99_s", "latency p99 s", 2), ("ttft_p50_s", "TTFT p50 s", 2), ("ttft_p90_s", "TTFT p90 s", 2),
        ("ttft_p99_s", "TTFT p99 s", 2), ("tpot_p50_ms", "TPOT p50 ms", 1), ("tpot_p90_ms", "TPOT p90 ms", 1),
        ("tpot_p99_ms", "TPOT p99 ms", 1), ("stall_p99_s", "longest stall p99 s", 2),
        ("requests_per_s", "throughput req/s", 3), ("output_tok_per_s", "output tok/s", 1),
        *[(f"slo_{k}_pct", f"SLO {k} %", 1) for k in SLOS],
        *[(f"goodput_{k}_req_s", f"goodput {k} req/s", 3) for k in SLOS],
        ("power_w", "GPU power W", 0), ("energy_j_per_output_tok", "J per output tok", 2),
        ("peak_memory_gib", "peak GPU GiB", 1), ("same_output_pct", "output = paged %", 1)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("directory", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()

    summary = {}
    for tier in sorted((d for d in args.directory.glob("*g") if d.is_dir()), key=lambda d: int(d.name[:-1])):
        runs: dict = {}
        for path in sorted(tier.glob("*-rep*.json")):
            name, rep = re.fullmatch(r"(.+)-rep(\d+)", path.stem).groups()
            runs.setdefault(name, {})[rep] = json.loads(path.read_text())
        if not runs:
            continue
        configs = {}
        for name, reps in runs.items():
            per_rep = []
            for rep, data in reps.items():
                m = run_metrics(data)
                # Exact caching must not change a greedy output.
                reference = runs.get("instinct-paged", {}).get(rep)
                if reference and name.startswith("instinct-") and name != "instinct-paged":
                    want = {(r["trace"], r["req"]): r["digest"] for r in reference["records"]}
                    m["same_output_pct"] = 100 * sum(
                        want.get((r["trace"], r["req"])) == r["digest"] for r in data["records"]) / len(data["records"])
                per_rep.append(m)
            # Some figures (agreement with a reference run) exist for only some repetitions.
            keys = {k for r in per_rep for k in r}
            configs[name] = {"repetitions": len(per_rep),
                             **{k: statistics.median(r[k] for r in per_rep if k in r) for k in keys}}
        summary[tier.name] = configs
        names = sorted(configs)
        print(f"\n### {tier.name}\n\n| metric | " + " | ".join(names) + " |")
        print("|---|" + "---:|" * len(names))
        for key, label, digits in ROWS:
            cells = [f"{configs[n][key]:.{digits}f}" if key in configs[n] else "--" for n in names]
            print(f"| {label} | " + " | ".join(cells) + " |")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
