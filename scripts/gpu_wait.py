#!/usr/bin/env python3
"""Poll GPU idleness before a perf measurement.

Idle means: no compute process on the watched GPUs and utilization at or
below --busy-util for every sample in a continuous window.

  gpu_wait.py status                 print current state, exit 0 idle / 1 busy
  gpu_wait.py wait --idle-s 600      block until idle for 600 s straight,
                                     exit 0 on success, 3 on timeout

No lock: other users may still start jobs; the wait only reduces overlap.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def run(args: list[str]) -> str:
    out = subprocess.run(args, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def sample(gpus: list[str]) -> tuple[dict[str, tuple[int, int]], list[str]]:
    """Return ({gpu: (util_pct, mem_mib)}, compute_apps_lines) for watched GPUs."""
    rows = run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits"])
    state: dict[str, tuple[int, int]] = {}
    for line in rows.splitlines():
        idx, util, mem = [x.strip() for x in line.split(",")]
        if idx in gpus:
            state[idx] = (int(util), int(mem))
    apps = run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits"]).splitlines()
    return state, [a for a in apps if a.strip()]


def is_idle(state: dict[str, tuple[int, int]], apps: list[str], busy_util: int) -> tuple[bool, str]:
    busy = [f"gpu{i} util={u}% mem={m}MiB" for i, (u, m) in state.items() if u > busy_util]
    if apps:
        busy.append(f"{len(apps)} compute process(es)")
    return (not busy, "; ".join(busy) or "idle")


def cmd_status(a: argparse.Namespace) -> int:
    state, apps = sample(a.gpus)
    idle, why = is_idle(state, apps, a.busy_util)
    print(("IDLE " if idle else "BUSY ") + why)
    for i, (u, m) in sorted(state.items()):
        print(f"  gpu{i}: util={u}% mem={m}MiB")
    return 0 if idle else 1


def cmd_wait(a: argparse.Namespace) -> int:
    deadline = time.monotonic() + a.timeout_s
    idle_since: float | None = None
    while True:
        state, apps = sample(a.gpus)
        idle, why = is_idle(state, apps, a.busy_util)
        now = time.monotonic()
        if idle:
            idle_since = idle_since or now
            held = now - idle_since
            print(f"idle for {held:.0f}s / {a.idle_s}s", flush=True)
            if held >= a.idle_s:
                print("GPU idle window reached")
                return 0
        else:
            idle_since = None
            print(f"busy: {why}", flush=True)
        if now >= deadline:
            print(f"timeout after {a.timeout_s}s without {a.idle_s}s idle window", file=sys.stderr)
            return 3
        time.sleep(a.poll_s)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpus", type=lambda s: s.split(","), default=["0", "1"])
    p.add_argument("--busy-util", type=int, default=0, help="utilization %% treated as busy")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    w = sub.add_parser("wait")
    w.add_argument("--idle-s", type=float, default=600)
    w.add_argument("--timeout-s", type=float, default=3600)
    w.add_argument("--poll-s", type=float, default=5)
    w.set_defaults(fn=cmd_wait)
    a = p.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
