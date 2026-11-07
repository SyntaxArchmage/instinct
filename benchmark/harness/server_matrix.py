#!/usr/bin/env python3
"""Run a versioned serving scenario suite and write one readout per scenario.

The catalog (benchmark/suite/server-suite.v1.json, modelled by server_suite.py)
owns every workload knob: tiers name the complete measurement recipe and the
scenario IDs to run; scenarios name their request shape. CLI flags carry
infrastructure only (model, server binary, interpreter, output directory);
nothing about what is measured comes from the environment.

Usage: server_matrix.py --model <gguf> [--tier standard] [--suite FILE]
                        [--server BIN] [--out-dir DIR] [--stamp S] [--list]
"""

from __future__ import annotations

import argparse
import dataclasses
import signal
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_suite  # noqa: E402

DEFAULT_SUITE = bench.ROOT / "benchmark" / "suite" / "server-suite.v1.json"
MANIFEST_SCHEMA_PATH = bench.ROOT / "contract" / "schema" / "server-matrix.v1.json"
MANIFEST_SCHEMA = "server-matrix.v1"
BENCH = Path(__file__).resolve().parent / "server_bench.py"


@dataclasses.dataclass(frozen=True)
class Run:
    """Infrastructure for one matrix run; no workload semantics live here."""
    model: Path
    server: Path | None
    python: str
    stamp: str
    prefix: Path


def collect_provenance(run: Run) -> dict:
    server = run.server if run.server is not None else bench.DEFAULT_SERVER
    return {"code": bench.git_info(), "hardware": bench.hardware_info(),
            "build": bench.build_info(server, None)}


def scenario_argv(scenario: str, digest: str, provenance_path: Path,
                  run: Run, out_path: Path, suite_path: Path,
                  tier: str) -> list[str]:
    """Infrastructure plus a catalog reference; the executor resolves the rest.

    The catalog is the measurement authority, so the driver does not translate
    workload knobs into flags: a second translation would be a second place to
    drift from the digest the manifest attests.
    """
    argv = [run.python, str(BENCH), "--model", str(run.model),
            "--suite", str(suite_path), "--tier", tier,
            "--scenario", scenario,
            "--spec-digest", digest,
            "--provenance", str(provenance_path),
            "--out", str(out_path)]
    if run.server is not None:
        argv += ["--server", str(run.server)]
    return argv


def workload_payload(workload: server_suite.Workload) -> dict:
    """The JSON shape of a resolved workload (tuples become arrays)."""
    payload = dataclasses.asdict(workload)
    payload["cache_budgets"] = list(payload["cache_budgets"])
    payload["cache_entries"] = list(payload["cache_entries"])
    return payload


def write_manifest(path: Path, status: str, suite_info: dict,
                   scenario_digests: dict[str, str], run: Run,
                   tier: str, workload: server_suite.Workload,
                   attempted: list[str], provenance: dict) -> None:
    payload = {
        "schema": MANIFEST_SCHEMA,
        "status": status,
        "stamp": run.stamp,
        "prefix": str(run.prefix),
        "model": str(run.model),
        "server": str(run.server) if run.server is not None else None,
        "suite": suite_info,
        "tier": tier,
        "workload": workload_payload(workload),
        "scenarios": list(attempted),
        "scenario_digests": scenario_digests,
        **provenance,
    }
    errors = bench.schema_errors(payload, MANIFEST_SCHEMA_PATH,
                                 "matrix manifest")
    if errors:
        bench.fail("; ".join(errors[:5]), bench.EXIT_REGRESSION)
    bench.write_json(path, payload)


def _exit_on_signal(signum, frame) -> None:
    raise SystemExit(128 + signum)


def _run(args, suite: server_suite.Suite, tier_name: str, execute,
         collect) -> int:
    tier = suite.tiers[tier_name]
    stamp = args.stamp or bench.utc_stamp()
    run = Run(model=args.model, server=args.server, python=args.python,
              stamp=stamp,
              prefix=args.out_dir / f"server_{args.model.stem}_{stamp}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(str(run.prefix) + ".meta.json")
    scenario_digests = {
        name: server_suite.scenario_digest(suite, tier_name, name)
        for name in tier.scenarios}
    suite_info = {"id": suite.id, "version": suite.version,
                  "schema": suite.schema, "path": str(args.suite),
                  "tier_digest": server_suite.recipe_digest(suite, tier_name),
                  "file_sha256": suite.file_sha256}
    provenance = collect(run)
    provenance_path = Path(str(run.prefix) + ".provenance.json")
    bench.write_json(provenance_path, provenance)

    signal.signal(signal.SIGINT, _exit_on_signal)
    signal.signal(signal.SIGTERM, _exit_on_signal)
    attempted: list[str] = []
    write_manifest(meta_path, "running", suite_info, scenario_digests, run,
                   tier_name, tier.workload, attempted, provenance)
    suite_path = Path(args.suite).resolve()
    try:
        for name in tier.scenarios:
            attempted.append(name)
            out_path = Path(f"{run.prefix}_{name}.json")
            argv = scenario_argv(name, scenario_digests[name],
                                 provenance_path, run, out_path,
                                 suite_path, tier_name)
            execute(argv, check=True)
    except subprocess.CalledProcessError as error:
        write_manifest(meta_path, "failed", suite_info, scenario_digests, run,
                       tier_name, tier.workload, attempted, provenance)
        return error.returncode or 1
    except BaseException:
        write_manifest(meta_path, "failed", suite_info, scenario_digests, run,
                       tier_name, tier.workload, attempted, provenance)
        raise
    write_manifest(meta_path, "complete", suite_info, scenario_digests, run,
                   tier_name, tier.workload, attempted, provenance)
    print(f"readouts: {run.prefix}_*.json ({meta_path})", file=sys.stderr)
    return 0


def main(argv=None, execute=subprocess.run, collect=collect_provenance) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--tier")
    parser.add_argument("--server", type=Path)
    parser.add_argument("--out-dir", type=Path, default=bench.DEFAULT_RESULTS)
    parser.add_argument("--stamp")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--list", action="store_true",
                        help="list the suite's tiers and scenarios and exit")
    args = parser.parse_args(argv)
    try:
        suite = server_suite.load_suite(args.suite)
        if args.list:
            for name, tier in suite.tiers.items():
                marker = " (default)" if name == suite.default_tier else ""
                print(f"{name}{marker}: {', '.join(tier.scenarios)}")
            return 0
        if args.model is None:
            parser.error("--model is required")
        tier_name = args.tier or suite.default_tier
        if tier_name not in suite.tiers:
            bench.fail(f"server suite: unknown tier {tier_name!r} "
                       f"(have {sorted(suite.tiers)})")
        return _run(args, suite, tier_name, execute, collect)
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code


if __name__ == "__main__":
    sys.exit(main())
