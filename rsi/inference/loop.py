#!/usr/bin/env python3
"""Run one RSI inference iteration: parity -> measure -> gate -> store.

The driver only orchestrates existing tools (`bench.py parity`,
`bench.py run`, `record_run.py`); it does not build, measure, or mutate
engine configuration itself. Build and ctest are caller preconditions, and
the tree must be clean so the measured candidate is the current commit.
A failed parity artifact is still measured and stored, so the gate records
`parity=failed` and the store keeps a REJECT.

Example:
  python3 rsi/inference/loop.py --model <gguf> \
      --engine-build build-cuda-release --tier smoke \
      --suite benchmark/suite/suite.v1.json \
      --baseline benchmark/baseline/expected-h800-qwen38-q4_0.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmark" / "harness" / "bench.py"
RECORD = ROOT / "rsi" / "inference" / "record_run.py"
DEFAULT_OUT = ROOT / "benchmark" / "results" / "readout"
EXIT_FAILURE = 1
EXIT_STALE = 4


def utc_stamp() -> str:
    # Same format as bench.utc_stamp; the loop keeps its own copy so the
    # driver does not import the harness.
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def working_tree_clean() -> bool:
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return False
    return not status.strip()


def read_handoff(path: Path) -> dict | None:
    """The artifact pointer `bench.py run --handoff-out` wrote, or None.

    A handoff that is absent, unparseable, or not the expected object is treated
    as a failed measurement step; the harness owns the contract's contents.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or "run_path" not in payload:
        return None
    return payload


def run_step(command: list[str], timeout_s: float) -> int:
    print("+ " + " ".join(str(part) for part in command), file=sys.stderr)
    try:
        return subprocess.run(command, timeout=timeout_s).returncode
    except OSError as error:
        print(f"error: cannot run {command[0]}: {error}", file=sys.stderr)
        return EXIT_FAILURE


def parity_command(args, parity_path: Path) -> list[str]:
    command = [
        sys.executable, str(BENCH), "parity",
        "--model", str(args.model),
        "--engine-build", str(args.engine_build),
        "--out", str(parity_path),
        "--suite", str(args.suite),
    ]
    if args.bench_build is not None:
        command += ["--bench-build", str(args.bench_build)]
    return command


def run_command(args, results: Path, cli: Path, parity_path: Path | None,
                handoff_path: Path) -> list[str]:
    command = [
        sys.executable, str(BENCH), "run",
        "--tier", args.tier,
        "--model", str(args.model),
        "--cli", str(cli),
        "--out", str(results),
        "--baseline", str(args.baseline),
        "--suite", str(args.suite),
        # The harness names its own run directory, so it hands back the
        # artifact paths instead of this driver globbing the results tree.
        "--handoff-out", str(handoff_path),
    ]
    if parity_path is not None:
        command += ["--parity", str(parity_path)]
    return command


def record_command(args, run_path: Path, gate_path: Path,
                   parity_path: Path | None) -> list[str]:
    command = [
        sys.executable, str(RECORD),
        "--run", str(run_path), "--gate", str(gate_path),
        "--baseline", str(args.baseline),
    ]
    if parity_path is not None:
        command += ["--parity", str(parity_path)]
    if args.root is not None:
        command += ["--root", str(args.root)]
    return command


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine-build", type=Path, required=True)
    parser.add_argument("--bench-build", type=Path,
                        help="build tree with llama-logits (bench.py default "
                             "when omitted)")
    parser.add_argument("--tier", default="smoke")
    # The suite names the model's cases and parity prompts, and the baseline
    # pins hardware, model and build identity. Neither has a default: they are
    # checkpoint-coupled, and a machine without its own accepted pair cannot
    # gate (bench.py's 27B suite is not every checkpoint's suite).
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--parity", type=Path,
                        help="reuse an existing parity artifact")
    source.add_argument("--skip-parity", action="store_true",
                        help="measure without a parity artifact")
    parser.add_argument("--out", type=Path,
                        help="bench.py results root (default: readout/)")
    parser.add_argument("--root", type=Path,
                        help="eval-result root (default: record_run default)")
    parser.add_argument("--timeout-s", type=float, default=7200.0,
                        help="per-step timeout (default 7200)")
    args = parser.parse_args(argv)

    cli = args.engine_build / "inference" / "instinct-cli"
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")
    if not cli.is_file():
        parser.error(f"CLI not found: {cli}")
    if not args.baseline.is_file():
        parser.error(f"baseline not found: {args.baseline}")
    if not args.suite.is_file():
        parser.error(f"suite not found: {args.suite}")
    if args.parity is not None and not args.parity.is_file():
        parser.error(f"parity artifact not found: {args.parity}")
    if not working_tree_clean():
        print("error: working tree is not clean; the measured candidate must "
              "be the current commit", file=sys.stderr)
        return EXIT_STALE

    results = args.out if args.out is not None else DEFAULT_OUT
    results.mkdir(parents=True, exist_ok=True)
    stamp = utc_stamp()

    parity_path = args.parity
    if parity_path is None and not args.skip_parity:
        parity_path = results / f"parity-{stamp}.json"
        code = run_step(parity_command(args, parity_path), args.timeout_s)
        if code != 0 and not parity_path.is_file():
            return code
        if code != 0:
            print("warning: parity failed; measuring so the gate can record it",
                  file=sys.stderr)

    handoff_path = results / f"handoff-{stamp}.json"
    run_code = run_step(
        run_command(args, results, cli, parity_path, handoff_path),
        args.timeout_s)
    handoff = read_handoff(handoff_path)
    if handoff is None:
        print("error: measurement wrote no handoff", file=sys.stderr)
        return run_code or EXIT_FAILURE
    gate_path = Path(handoff["gate_path"]) if handoff.get("gate_path") else None
    if gate_path is None or not gate_path.is_file():
        print(f"error: measurement did not reach the gate "
              f"({handoff.get('gate_status')})", file=sys.stderr)
        return run_code or EXIT_FAILURE

    record_code = run_step(
        record_command(args, Path(handoff["run_path"]), gate_path,
                       parity_path), args.timeout_s)
    # The store must not hide the gate's verdict: a noisy/partial run keeps
    # its own exit code even when record_run rejects the non-final status.
    return run_code if run_code != 0 else record_code


if __name__ == "__main__":
    sys.exit(main())
