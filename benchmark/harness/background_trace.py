#!/usr/bin/env python3
"""Fixed background-serving workload: a seeded trace, its replay, and the
background metrics for one serving mode.

A trace is a list of requests that all arrive while the server is busy: a
mixture of three request classes with heterogeneous prompt and output lengths,
either all at t=0 (burst) or with Poisson arrivals. The same trace file is
replayed against the foreground and the background server, so the two runs
differ only in the serving mode.

  python3 benchmark/harness/background_trace.py generate --out trace.json \\
      --count 64 --seed 1 --arrival burst
  python3 benchmark/harness/background_trace.py replay --trace trace.json \\
      --server http://127.0.0.1:8080 --concurrency 64 --out run.json
  python3 benchmark/harness/background_trace.py summarize --run run.json

Metrics are the background ones: total output tokens per second over the
makespan, the makespan itself, and per-request completion percentiles (the
fairness signal). First-token latency and inter-token interval are recorded but
are not the objective here.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_bench  # noqa: E402

# (name, weight, prompt median, prompt sigma, output median, output sigma).
# Medians are tokens; lognormal tails give the heterogeneity the scheduler sees.
CLASSES = (
    ("chat", 0.4, 256, 0.5, 128, 0.5),
    ("long-prompt", 0.3, 2048, 0.4, 64, 0.5),
    ("long-output", 0.3, 128, 0.5, 512, 0.4),
)
MAX_PROMPT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 1024
# Token-id ranges are spaced so no two requests share a prefix (a shared prefix
# would be a prompt-cache hit and skew the comparison).
TOKEN_STRIDE = 4096
TOKEN_SPACE = 140000
TOKEN_BASE = 1000


@dataclass(frozen=True)
class TraceRequest:
    index: int
    request_class: str
    arrival_s: float
    prompt_tokens: int
    output_tokens: int


def _lognormal_int(rng: random.Random, median: float, sigma: float,
                   low: int, high: int) -> int:
    value = int(round(rng.lognormvariate(math.log(median), sigma)))
    return max(low, min(high, value))


def generate_trace(count: int, seed: int, arrival: str = "burst",
                   rate: float = 0.0) -> list[TraceRequest]:
    """Deterministic for a given (count, seed, arrival, rate). `arrival` is
    'burst' (every request at t=0) or 'poisson' (exponential gaps at `rate`
    requests per second)."""
    if count < 1:
        raise ValueError("count must be at least 1")
    if arrival not in ("burst", "poisson"):
        raise ValueError(f"unknown arrival process: {arrival!r}")
    if arrival == "poisson" and rate <= 0:
        raise ValueError("poisson arrivals need a positive rate")
    rng = random.Random(seed)
    weights = [entry[1] for entry in CLASSES]
    trace: list[TraceRequest] = []
    clock = 0.0
    for index in range(count):
        name, _, p_med, p_sig, o_med, o_sig = rng.choices(CLASSES, weights)[0]
        if arrival == "poisson":
            clock += rng.expovariate(rate)
        trace.append(TraceRequest(
            index=index,
            request_class=name,
            arrival_s=0.0 if arrival == "burst" else clock,
            prompt_tokens=_lognormal_int(rng, p_med, p_sig, 1, MAX_PROMPT_TOKENS),
            output_tokens=_lognormal_int(rng, o_med, o_sig, 1, MAX_OUTPUT_TOKENS),
        ))
    return trace


def trace_to_json(trace: list[TraceRequest]) -> str:
    return json.dumps([asdict(item) for item in trace], indent=2) + "\n"


def trace_from_json(text: str) -> list[TraceRequest]:
    return [TraceRequest(**item) for item in json.loads(text)]


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile; `values` must be non-empty."""
    if not values:
        raise ValueError("percentile of an empty list")
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def summarize(rows: list[dict]) -> dict:
    """Background metrics from replay rows. Each row has `start_s`, `end_s`
    (seconds since the replay began) and `output_tokens` actually returned."""
    if not rows:
        raise ValueError("no replay rows to summarize")
    makespan = max(row["end_s"] for row in rows)
    completions = [row["end_s"] for row in rows]
    total_tokens = sum(row["output_tokens"] for row in rows)
    return {
        "requests": len(rows),
        "output_tokens": total_tokens,
        "makespan_s": makespan,
        "tokens_per_s": total_tokens / makespan if makespan > 0 else 0.0,
        "completion_p50_s": percentile(completions, 0.50),
        "completion_p99_s": percentile(completions, 0.99),
    }


def prompt_csv(index: int, prompt_tokens: int) -> str:
    start = TOKEN_BASE + (index * TOKEN_STRIDE) % TOKEN_SPACE
    return server_bench.make_prompt(start, prompt_tokens)[0]


def replay(trace: list[TraceRequest], server: str, concurrency: int,
           timeout_s: float = 7200.0) -> list[dict]:
    """Send every request to `server` (`/generate`), at most `concurrency` in
    flight, honoring arrival times. Returns one row per request."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    rows: list[dict | None] = [None] * len(trace)
    gate = threading.BoundedSemaphore(concurrency)
    origin = time.monotonic()
    lock = threading.Lock()

    def run_one(item: TraceRequest) -> None:
        delay = item.arrival_s - (time.monotonic() - origin)
        if delay > 0:
            time.sleep(delay)
        with gate:
            body = bench.generate_body(
                prompt_csv(item.index, item.prompt_tokens),
                item.output_tokens, 1, eos=-1, temperature=0.0,
                speculative=False, stream=False).encode()
            start = time.monotonic() - origin
            status, response = bench.http_request(
                f"{server}/generate", timeout_s, body,
                {"Content-Type": "application/json"})
            end = time.monotonic() - origin
        produced = 0
        if status == 200:
            produced = len(json.loads(response).get("tokens", []))
        with lock:
            rows[item.index] = {
                "index": item.index,
                "request_class": item.request_class,
                "start_s": start,
                "end_s": end,
                "status": status,
                "output_tokens": produced,
            }

    threads = [threading.Thread(target=run_one, args=(item,)) for item in trace]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return [row for row in rows if row is not None]


def mode_of(summary_name: str) -> str:
    """`summary-background-2.json` -> `background`: the mode is everything
    between the `summary-` prefix and the repetition suffix."""
    stem = Path(summary_name).stem.removeprefix("summary-")
    return stem.rsplit("-", 1)[0]


def compare(runs_by_mode: dict[str, list[dict]]) -> list[dict]:
    """One row per mode: mean tokens/s with its min/max across repetitions, and
    the means of makespan and p50 completion."""
    rows = []
    for mode, runs in runs_by_mode.items():
        if not runs:
            raise ValueError(f"mode {mode!r} has no runs")
        tps = [run["tokens_per_s"] for run in runs]
        rows.append({
            "mode": mode,
            "runs": len(runs),
            "tokens_per_s_mean": sum(tps) / len(tps),
            "tokens_per_s_min": min(tps),
            "tokens_per_s_max": max(tps),
            "makespan_s_mean": sum(run["makespan_s"] for run in runs) / len(runs),
            "completion_p50_s_mean": sum(run["completion_p50_s"] for run in runs) / len(runs),
        })
    return rows


def format_table(rows: list[dict]) -> str:
    header = (f"{'mode':<14}{'runs':>5}{'tokens/s':>11}{'min':>9}{'max':>9}"
              f"{'makespan s':>12}{'p50 s':>9}")
    lines = [header]
    for row in rows:
        lines.append(
            f"{row['mode']:<14}{row['runs']:>5}"
            f"{row['tokens_per_s_mean']:>11.2f}{row['tokens_per_s_min']:>9.2f}"
            f"{row['tokens_per_s_max']:>9.2f}{row['makespan_s_mean']:>12.2f}"
            f"{row['completion_p50_s_mean']:>9.2f}")
    return "\n".join(lines) + "\n"


def load_runs_by_mode(directory: Path) -> dict[str, list[dict]]:
    """Group `summary-<mode>-<rep>.json` files in `directory` by mode."""
    runs: dict[str, list[dict]] = {}
    for path in sorted(directory.glob("summary-*.json")):
        runs.setdefault(mode_of(path.name), []).append(json.loads(path.read_text()))
    if not runs:
        raise ValueError(f"no summary-*.json files in {directory}")
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--count", type=int, required=True)
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--arrival", choices=("burst", "poisson"), default="burst")
    gen.add_argument("--rate", type=float, default=0.0)

    rep = sub.add_parser("replay")
    rep.add_argument("--trace", type=Path, required=True)
    rep.add_argument("--server", default="http://127.0.0.1:8080")
    rep.add_argument("--concurrency", type=int, default=64)
    rep.add_argument("--timeout-s", type=float, default=7200.0,
                     help="per-request timeout; a request queued behind the "
                          "executor can wait most of a long run's makespan")
    rep.add_argument("--out", type=Path, required=True)

    summ = sub.add_parser("summarize")
    summ.add_argument("--run", type=Path, required=True)

    comp = sub.add_parser("compare")
    comp.add_argument("--dir", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.command == "generate":
        trace = generate_trace(args.count, args.seed, args.arrival, args.rate)
        args.out.write_text(trace_to_json(trace))
        return 0
    if args.command == "replay":
        trace = trace_from_json(args.trace.read_text())
        rows = replay(trace, args.server.rstrip("/"), args.concurrency,
                      timeout_s=args.timeout_s)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(summarize(rows), indent=2))
        return 0
    if args.command == "compare":
        sys.stdout.write(format_table(compare(load_runs_by_mode(args.dir))))
        return 0
    rows = json.loads(args.run.read_text())
    print(json.dumps(summarize(rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
