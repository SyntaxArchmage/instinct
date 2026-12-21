#!/usr/bin/env python3
"""Run a versioned serving scenario suite and write one readout per scenario.

The catalog (benchmark/suite/server-suite.v1.json, modelled by server_suite.py)
owns every workload knob: tiers name the complete measurement recipe and the
scenario IDs to run; scenarios name their request shape. CLI flags carry
infrastructure only (model, server binary, interpreter, output directory);
nothing about what is measured comes from the environment.

Usage: server_matrix.py --model <gguf> [--tier standard] [--suite FILE]
                        [--server BIN] [--out-dir DIR] [--stamp S] [--list]
                        [--probe-max-batch | --max-batch N] [--readme FILE]
"""

from __future__ import annotations

import argparse
import dataclasses
import signal
import subprocess
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_bench  # noqa: E402
import server_suite  # noqa: E402

DEFAULT_SUITE = bench.ROOT / "benchmark" / "suite" / "server-suite.v1.json"
MANIFEST_SCHEMA_PATH = bench.ROOT / "contract" / "schema" / "server-matrix.v1.json"
MANIFEST_SCHEMA = "server-matrix.v1"
BENCH = Path(__file__).resolve().parent / "server_bench.py"
README_BEGIN = "<!-- serving-batch:begin -->"
README_END = "<!-- serving-batch:end -->"
PROBE_STARTUP_TIMEOUT_S = 180.0
PROBE_REQUEST_TIMEOUT_S = 600.0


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
                   attempted: list[str], provenance: dict,
                   batch_limit: int | None = None,
                   batch_probe: dict | None = None) -> None:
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
    if batch_limit is not None:
        payload["batch_limit"] = batch_limit
    if batch_probe is not None:
        payload["batch_probe"] = batch_probe
    errors = bench.schema_errors(payload, MANIFEST_SCHEMA_PATH,
                                 "matrix manifest")
    if errors:
        bench.fail("; ".join(errors[:5]), bench.EXIT_REGRESSION)
    bench.write_json(path, payload)


def scenario_row(path: Path) -> dict | None:
    """One burst row from a scenario readout; None for a non-burst readout."""
    variant = bench.read_json(path)["variants"][0]
    burst = variant.get("burst")
    if not burst:
        return None
    try:
        return {
            "concurrency": burst["requests"],
            "requests_per_s": burst["requests_per_s"],
            "wall_s": burst["wall_s"]["median"],
            "queue_ms": burst["queue_ms"]["median"],
            "peak_active": burst["peak_active"],
            "decode_tokens_per_s":
                variant["uncached_decode_tokens_per_s"]["median"],
            "prefill_tokens_per_s":
                variant["uncached_prefill_tokens_per_s"]["median"],
            "peak_device_bytes": variant.get("peak_device_bytes"),
            "max_rss_kb": variant.get("max_rss_kb"),
        }
    except (KeyError, TypeError):
        return None


def _format_number(value: float | None, scale: float, spec: str) -> str:
    return "n/a" if value is None else f"{value / scale:{spec}}"


def render_block(rows: list[dict], stamp: str, commit: str, tier: str,
                 limit: int | None = None) -> str:
    """Markdown table body for the marked README block; one row per burst c."""
    header = (f"Auto-generated by `server_matrix.py --readme` · tier "
              f"`{tier}` · stamp `{stamp}` · commit `{commit}`")
    if limit is not None:
        header += f" · batch limit `{limit}`"
    header += " · single run per cell, no repeat statistics."
    lines = [
        header,
        "",
        "| c | burst req/s | burst wall median (s) | queue median (ms) | "
        "peak active | per-stream decode t/s | uncached prefill t/s | "
        "peak VRAM (GiB) | max RSS (MiB) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: r["concurrency"]):
        lines.append(
            f"| {row['concurrency']} | {row['requests_per_s']:.2f} | "
            f"{row['wall_s']:.2f} | {row['queue_ms']:.1f} | "
            f"{row['peak_active']} | {row['decode_tokens_per_s']:.1f} | "
            f"{row['prefill_tokens_per_s']:.1f} | "
            f"{_format_number(row.get('peak_device_bytes'), 1 << 30, '.2f')} | "
            f"{_format_number(row.get('max_rss_kb'), 1024.0, '.0f')} |")
    return "\n".join(lines) + "\n"


def update_readme(readme: Path, run: Run, scenarios: list[str], commit: str,
                  tier: str, limit: int | None = None) -> None:
    rows = [row for name in scenarios
            if (row := scenario_row(Path(f"{run.prefix}_{name}.json")))
            is not None]
    if not rows:
        return
    block = render_block(rows, run.stamp, (commit or "nogit")[:12], tier,
                         limit)
    bench.update_marked_block(readme, README_BEGIN, README_END, block)
    print(f"readme: updated {readme}", file=sys.stderr)


def find_max_batch(widths: list[int], check) -> tuple[int, list[dict]]:
    """Largest candidate width whose check succeeds (monotone widths).

    `check(width)` returns whether that burst width is supported. The binary
    search records every tried candidate so the manifest carries per-rung
    evidence; an all-unsupported catalogue returns 0.
    """
    candidates = sorted(set(widths))
    if not candidates:
        return 0, []
    tested: list[dict] = []
    best = 0
    low, high = 0, len(candidates) - 1
    while low <= high:
        mid = (low + high) // 2
        width = candidates[mid]
        ok = check(width)
        tested.append({"width": width, "ok": bool(ok)})
        if ok:
            best = width
            low = mid + 1
        else:
            high = mid - 1
    return best, tested


def _probe_args(run: Run, workload: server_suite.Workload,
                max_width: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        server=run.server if run.server is not None else bench.DEFAULT_SERVER,
        model=run.model, backend="cuda",
        prefill_chunk=workload.prefill_chunk,
        max_concurrency=max_width,
        max_queued=max(max_width, workload.max_queued),
        startup_timeout_s=PROBE_STARTUP_TIMEOUT_S,
        request_timeout_s=PROBE_REQUEST_TIMEOUT_S,
        max_new_tokens=workload.max_new_tokens, n=1,
        speculative=False, mode="generate", stream=False)


def _probe_requests(probe_args, workload: server_suite.Workload,
                    width: int) -> list[bench.BurstRequest]:
    """One /generate burst of `width` independent short requests."""
    start = (workload.burst_prompt_start
             if workload.burst_prompt_start is not None
             else server_bench.BURST_PROMPT_START)
    return [bench.BurstRequest(
                path="/generate",
                body=server_bench.generate_request(probe_args, tokens),
                client=bench.burst_json_sample, label=str(offset))
            for tokens, _, offset in server_bench.burst_tokens(
                workload.prompt_tokens, width, start)]


def _burst_width_supported(port: int, requests: list[bench.BurstRequest],
                           expected: int) -> bool:
    """Whether a full-width burst answered every request with its budget."""
    try:
        result = bench.run_burst(port, requests, PROBE_REQUEST_TIMEOUT_S)
        server_bench.require_reply_lengths(result.samples, expected, 1,
                                           "probe burst")
    except (bench.BenchError, OSError):
        return False
    if len(result.samples) != len(requests):
        return False
    return all((sample.get("timings") or {}).get("predicted_n") == expected
               for sample in result.samples)


def probe_max_batch(run: Run, workload: server_suite.Workload,
                    widths: list[int], hardware: dict) -> dict:
    """Probe the widest candidate burst the current device+model serves.

    One server is started with `max_concurrency = max(widths)` and a disabled
    prompt cache so requests stay independent. A width is supported when all
    its requests answer their full token budget and the server stays healthy;
    an unsupported width's failure does not poison the next narrower probe.
    The server is restarted only if a failure actually took it down.
    """
    candidates = sorted(set(widths))
    probe_args = _probe_args(run, workload, max(candidates))
    requests = _probe_requests(probe_args, workload, max(candidates))
    port = bench.free_port()
    process = None
    log_path = None
    last_failed = False

    def start() -> None:
        nonlocal process, log_path
        if process is not None:
            bench.stop_server(process)
            process = None
        process, log_path, model = server_bench.start_measured_server(
            probe_args, (0, None), port, hardware)
        server_bench.check_model_contract(probe_args, model)

    def check(width: int) -> bool:
        nonlocal last_failed
        if process is None or process.poll() is not None:
            start()
        elif last_failed:
            try:
                server_bench.read_stats(port)
            except bench.BenchError:
                start()
        ok = _burst_width_supported(port, requests[:width],
                                    workload.max_new_tokens)
        last_failed = not ok
        return ok

    try:
        start()
        max_batch, tested = find_max_batch(candidates, check)
        if max_batch < 1:
            tail = bench.log_tail(log_path) if log_path else ""
            bench.fail("batch probe could not serve any candidate burst"
                       + (f": {tail}" if tail else ""), bench.EXIT_PARTIAL)
        return {"max_batch": max_batch, "tested": tested}
    finally:
        if process is not None:
            bench.stop_server(process)


def _exit_on_signal(signum, frame) -> None:
    raise SystemExit(128 + signum)


def _probe_widths(suite: server_suite.Suite,
                  scenarios: list[str]) -> list[int]:
    """Candidate burst widths a generate-burst probe can answer for."""
    widths = set()
    for name in scenarios:
        scenario = suite.scenarios[name]
        if scenario.burst_concurrency <= 0:
            continue
        if (not isinstance(scenario, server_suite.GenerateScenario)
                or scenario.speculative):
            bench.fail(f"--probe-max-batch needs plain generate burst "
                       f"scenarios; {name!r} is not one")
        widths.add(scenario.burst_concurrency)
    if not widths:
        bench.fail("tier has no burst scenarios to probe")
    return sorted(widths)


def _run(args, suite: server_suite.Suite, tier_name: str, execute,
         collect, probe=probe_max_batch) -> int:
    tier = suite.tiers[tier_name]
    stamp = args.stamp or bench.utc_stamp()
    run = Run(model=args.model, server=args.server, python=args.python,
              stamp=stamp,
              prefix=args.out_dir / f"server_{args.model.stem}_{stamp}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(str(run.prefix) + ".meta.json")
    provenance = collect(run)
    scenarios = list(tier.scenarios)
    batch_probe = None
    batch_limit = args.max_batch
    if args.probe_max_batch:
        widths = _probe_widths(suite, scenarios)
        batch_probe = probe(run, tier.workload, widths,
                            provenance["hardware"])
        print(f"batch probe: max_batch={batch_probe['max_batch']} "
              f"tested={batch_probe['tested']}", file=sys.stderr)
        batch_limit = batch_probe["max_batch"]
    if batch_limit is not None:
        selected = [name for name in scenarios
                    if suite.scenarios[name].burst_concurrency <= batch_limit]
        if not selected:
            bench.fail(f"no scenario in tier {tier_name!r} fits batch limit "
                       f"{batch_limit}")
        scenarios = selected
    scenario_digests = {
        name: server_suite.scenario_digest(suite, tier_name, name)
        for name in scenarios}
    suite_info = {"id": suite.id, "version": suite.version,
                  "schema": suite.schema, "path": str(args.suite),
                  "tier_digest": server_suite.recipe_digest(suite, tier_name),
                  "file_sha256": suite.file_sha256}
    provenance_path = Path(str(run.prefix) + ".provenance.json")
    bench.write_json(provenance_path, provenance)

    signal.signal(signal.SIGINT, _exit_on_signal)
    signal.signal(signal.SIGTERM, _exit_on_signal)
    attempted: list[str] = []

    def persist(status: str) -> None:
        write_manifest(meta_path, status, suite_info, scenario_digests, run,
                       tier_name, tier.workload, attempted, provenance,
                       batch_limit=batch_limit, batch_probe=batch_probe)

    persist("running")
    suite_path = Path(args.suite).resolve()
    try:
        for name in scenarios:
            attempted.append(name)
            out_path = Path(f"{run.prefix}_{name}.json")
            argv = scenario_argv(name, scenario_digests[name],
                                 provenance_path, run, out_path,
                                 suite_path, tier_name)
            execute(argv, check=True)
    except subprocess.CalledProcessError as error:
        persist("failed")
        return error.returncode or 1
    except BaseException:
        persist("failed")
        raise
    persist("complete")
    print(f"readouts: {run.prefix}_*.json ({meta_path})", file=sys.stderr)
    if args.readme is not None:
        update_readme(args.readme, run, attempted,
                      provenance["code"].get("commit"), tier_name, batch_limit)
    return 0


def main(argv=None, execute=subprocess.run, collect=collect_provenance,
         probe=probe_max_batch) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE)
    parser.add_argument("--tier")
    parser.add_argument("--server", type=Path)
    parser.add_argument("--out-dir", type=Path, default=bench.DEFAULT_RESULTS)
    parser.add_argument("--stamp")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--readme", type=Path,
                        help="after a complete run, rewrite the marked "
                             "serving-batch block in this README")
    batch_choice = parser.add_mutually_exclusive_group()
    batch_choice.add_argument("--probe-max-batch", action="store_true",
                              help="probe the largest candidate burst the "
                                   "current device and model serve, then skip "
                                   "burst scenarios above it")
    batch_choice.add_argument("--max-batch", type=int,
                              help="skip burst scenarios wider than this width "
                                   "(no device probe)")
    parser.add_argument("--list", action="store_true",
                        help="list the suite's tiers and scenarios and exit")
    args = parser.parse_args(argv)
    if args.max_batch is not None and args.max_batch < 1:
        parser.error("--max-batch must be positive")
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
        return _run(args, suite, tier_name, execute, collect, probe)
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code


if __name__ == "__main__":
    sys.exit(main())
