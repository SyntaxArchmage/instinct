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
      --engine-build build-cuda-release --tier smoke
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "benchmark" / "harness" / "bench.py"
RECORD = ROOT / "rsi" / "inference" / "record_run.py"
DEFAULT_OUT = ROOT / "benchmark" / "results" / "readout"
DEFAULT_BASELINE = ROOT / "benchmark" / "baseline" / "expected-h800-qwen38-q4_0.json"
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
    ]
    if args.bench_build is not None:
        command += ["--bench-build", str(args.bench_build)]
    return command


def run_command(args, results: Path, cli: Path,
                parity_path: Path | None) -> list[str]:
    command = [
        sys.executable, str(BENCH), "run",
        "--tier", args.tier,
        "--model", str(args.model),
        "--cli", str(cli),
        "--out", str(results),
        "--baseline", str(args.baseline),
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
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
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
    if args.parity is not None and not args.parity.is_file():
        parser.error(f"parity artifact not found: {args.parity}")
    if not working_tree_clean():
        print("error: working tree is not clean; the measured candidate must "
              "be the current commit", file=sys.stderr)
        return EXIT_STALE

    results = args.out if args.out is not None else DEFAULT_OUT
    results.mkdir(parents=True, exist_ok=True)
    before = {path.parent for path in results.glob("*/run.json")}

    parity_path = args.parity
    if parity_path is None and not args.skip_parity:
        parity_path = results / f"parity-{utc_stamp()}.json"
        code = run_step(parity_command(args, parity_path), args.timeout_s)
        if code != 0 and not parity_path.is_file():
            return code
        if code != 0:
            print("warning: parity failed; measuring so the gate can record it",
                  file=sys.stderr)

    run_code = run_step(
        run_command(args, results, cli, parity_path), args.timeout_s)
    new_runs = sorted(path for path in results.glob("*/run.json")
                      if path.parent not in before)
    gates = [path.parent / "gate.json" for path in new_runs
             if (path.parent / "gate.json").is_file()]
    if not gates:
        print("error: measurement did not reach the gate", file=sys.stderr)
        return run_code or EXIT_FAILURE
    if len(gates) > 1:
        print(f"error: {len(gates)} gate artifacts from one run",
              file=sys.stderr)
        return EXIT_FAILURE
    gate_path = gates[0]

    record_code = run_step(
        record_command(args, gate_path.parent / "run.json", gate_path,
                       parity_path), args.timeout_s)
    # The store must not hide the gate's verdict: a noisy/partial run keeps
    # its own exit code even when record_run rejects the non-final status.
    return run_code if run_code != 0 else record_code


if __name__ == "__main__":
    sys.exit(main())
