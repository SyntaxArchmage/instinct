#!/usr/bin/env python3
"""Paged KV cache readout benchmark (clone exact-hit, cold prefill, decode).

Starts a base and a candidate `instinct-server` alternately. The default
`exact-hit` workload prefills one aligned prompt, then times a second identical
request: that request is an exact `PrefillCache` hit, so its latency is the
state clone plus one decode token. `prefill` times a cold paged prefill and
`decode` times a cold prefill plus a fixed number of decode tokens.

  python3 benchmark/harness/kv_cache_bench.py bench \
    --model <gguf> \
    --base-server /tmp/base/build-cuda-release/inference/instinct-server \
    --candidate-server build-cuda-release/inference/instinct-server \
    --prompt-tokens 4096 --reps 3 \
    --csv benchmark/readout/kv-cache.csv --readme README.md

  # rebuild the README marked block from the committed CSV
  python3 benchmark/harness/kv_cache_bench.py report \
    --csv benchmark/readout/kv-cache.csv --readme README.md
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

BEGIN = "<!-- kv-cache-readout:begin -->"
END = "<!-- kv-cache-readout:end -->"
FIELDS = ["scenario", "metric", "unit", "base_commit", "cand_commit",
          "base", "cand", "delta_pct", "reps", "notes"]
DEFAULT_CSV = Path("benchmark/readout/kv-cache.csv")
DEFAULT_README = Path("README.md")


def server_label(server: Path) -> str:
    info = bench.binary_build_info(server)
    commit = info.get("build_commit")
    if not commit:
        return "unknown"
    return commit[:7] + ("+dirty" if info.get("build_dirty") else "")


def measure_hit(server: Path, model: Path, config: Path, prompt_tokens: int,
                timeout_s: float) -> dict:
    port = bench.free_port()
    command = [
        str(server), "--model", str(model), "--backend", "cuda",
        "--port", str(port),
        "--prefill-cache-tokens", str(max(8192, prompt_tokens)),
        "--prefill-cache-entries", "8",
        "--kv-cache-config", str(config),
    ]
    bench.check_gpu_idle(bench.hardware_info())
    process, _ = bench.start_server(command, port, 300.0, "kv-cache-bench-")
    try:
        tokens = bench.range_prompt_tokens(1000, prompt_tokens)
        body = bench.generate_body(bench.token_csv(tokens), 1, 1, eos=-1,
                                   temperature=0.0).encode()
        url = f"http://127.0.0.1:{port}/generate"
        _, first = bench.http_json(url, timeout_s, body)
        started = time.monotonic()
        _, second = bench.http_json(url, timeout_s, body)
        wall_s = time.monotonic() - started
        timings = second.get("timings") or {}
        if (timings.get("prompt_n") != 0 or
                timings.get("cache_n") != prompt_tokens):
            raise bench.BenchError(
                f"expected an exact cache hit for {prompt_tokens} tokens, got "
                f"timings={timings}")
        if first.get("tokens") != second.get("tokens"):
            raise bench.BenchError("exact cache hit changed the generated token")
        return {"wall_ms": wall_s * 1000.0,
                "prompt_ms": float(timings["prompt_ms"]),
                "tokens": second.get("tokens")}
    finally:
        bench.stop_server(process)


def measure_cold(server: Path, model: Path, config: Path,
                 prompt_tokens: int, max_new_tokens: int, prefill_chunk: int,
                 timeout_s: float) -> dict:
    port = bench.free_port()
    command = [
        str(server), "--model", str(model), "--backend", "cuda",
        "--port", str(port), "--prefill-chunk", str(prefill_chunk),
        "--prefill-cache-tokens", "0",
        *bench.kv_cache_config_command_args(config),
    ]
    bench.check_gpu_idle(bench.hardware_info())
    process, _ = bench.start_server(command, port, 300.0, "kv-cache-bench-")
    try:
        tokens = bench.range_prompt_tokens(1000, prompt_tokens)
        body = bench.parity_generate_body(bench.token_csv(tokens),
                                          max_new_tokens)
        _, payload = bench.http_json(f"http://127.0.0.1:{port}/generate",
                                     timeout_s, body)
        timings = payload.get("timings") or {}
        if (timings.get("prompt_n") != prompt_tokens or
                timings.get("cache_n") != 0 or
                timings.get("predicted_n") != max_new_tokens):
            raise bench.BenchError(
                f"expected a cold prefill and {max_new_tokens} decode tokens, "
                f"got timings={timings}")
        try:
            prompt_ms = float(timings["prompt_ms"])
            predicted_ms = float(timings["predicted_ms"])
        except (KeyError, TypeError, ValueError) as error:
            raise bench.BenchError(
                f"missing cold timing fields in {timings}") from error
        if predicted_ms <= 0.0:
            raise bench.BenchError(
                f"expected positive predicted_ms, got {predicted_ms}")
        return {"prompt_ms": prompt_ms, "predicted_ms": predicted_ms,
                "tokens": payload.get("tokens")}
    finally:
        bench.stop_server(process)


def bench_ab(args, config: Path) -> list[dict]:
    servers = {"base": args.base_server, "candidate": args.candidate_server}
    labels = {name: server_label(path) for name, path in servers.items()}
    rows = {name: [] for name in servers}
    prefill = args.workload == "prefill"
    decode = args.workload == "decode"
    cold = prefill or decode
    for rep in range(args.reps):
        order = ["base", "candidate"] if rep % 2 == 0 else ["candidate", "base"]
        for name in order:
            if cold:
                max_new_tokens = args.max_new_tokens if decode else 1
                measured = measure_cold(
                    servers[name], args.model, config, args.prompt_tokens,
                    max_new_tokens, args.prefill_chunk, args.timeout_s)
                metric = "predicted_ms" if decode else "prompt_ms"
                print(f"{name} rep {rep + 1}/{args.reps}: "
                      f"{metric}={measured[metric]:.3f}", flush=True)
            else:
                measured = measure_hit(servers[name], args.model, config,
                                       args.prompt_tokens, args.timeout_s)
                print(f"{name} rep {rep + 1}/{args.reps}: "
                      f"prompt_ms={measured['prompt_ms']:.3f} "
                      f"wall_ms={measured['wall_ms']:.3f}", flush=True)
            rows[name].append(measured)
    tokens = [v["tokens"] for values in rows.values() for v in values]
    if any(value != tokens[0] for value in tokens):
        raise bench.BenchError("candidate and base produced different tokens")
    if prefill:
        metrics = ("prompt_ms",)
    elif decode:
        metrics = ("predicted_ms",)
    else:
        metrics = ("prompt_ms", "wall_ms")
    medians = {
        name: {metric: statistics.median(v[metric] for v in values)
               for metric in metrics}
        for name, values in rows.items()
    }
    if args.scenario:
        scenario = args.scenario
    elif prefill:
        scenario = (f"paged_prefill-p{args.prompt_tokens}"
                    f"-chunk{args.prefill_chunk}")
    elif decode:
        scenario = (f"paged_decode-p{args.prompt_tokens}"
                    f"-chunk{args.prefill_chunk}-new{args.max_new_tokens}")
    else:
        scenario = f"paged_radix_clone-exact-hit-{args.prompt_tokens}"
    if prefill:
        notes = {"prompt_ms": "median cold prefill; tokens match"}
    elif decode:
        notes = {
            "predicted_ms": (f"median server predicted_ms over "
                             f"{args.max_new_tokens} decode tokens after cold "
                             "prefill; tokens match"),
        }
    else:
        notes = {
            "prompt_ms": "median clone + 1-token decode; tokens match",
            "wall_ms": "median HTTP wall; tokens match",
        }
    out = []
    for metric in metrics:
        base = medians["base"][metric]
        cand = medians["candidate"][metric]
        out.append({
            "scenario": scenario,
            "metric": metric,
            "unit": "ms",
            "base_commit": labels["base"],
            "cand_commit": labels["candidate"],
            "base": f"{base:.3f}",
            "cand": f"{cand:.3f}",
            "delta_pct": f"{(cand - base) / base * 100.0:.1f}",
            "reps": str(args.reps),
            "notes": notes[metric],
        })
    return out


def load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def update_csv(path: Path, new_rows: list[dict]) -> list[dict]:
    scenarios = {row["scenario"] for row in new_rows}
    rows = [row for row in load_rows(path) if row.get("scenario") not in scenarios]
    rows.extend(new_rows)
    write_rows(path, rows)
    return rows


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "Paged KV benchmark on Qwen3.8-27B Q4_0 (H800 GPU 0; medians of "
        "alternating A/B reps; scenario notes in benchmark/readout/kv-cache.csv):",
        "",
        "| scenario | metric | before | after | delta | reps |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        unit = row.get("unit", "ms")
        before = f"{float(row['base']):.3f} {unit} ({row['base_commit']})"
        after = f"{float(row['cand']):.3f} {unit} ({row['cand_commit']})"
        lines.append(
            f"| {row['scenario']} | {row['metric']} | {before} | {after} | "
            f"{float(row['delta_pct']):+.1f}% | {row['reps']} |")
    return "\n".join(lines) + "\n"


def replace_block(text: str, body: str) -> str:
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise ValueError("README must contain exactly one kv-cache-readout block")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{BEGIN}\n{body}{END}{tail}"


def report(csv_path: Path, readme: Path) -> str:
    rows = load_rows(csv_path)
    if not rows:
        raise ValueError(f"no KV cache readout rows in {csv_path}")
    table = markdown_table(rows)
    readme.write_text(replace_block(readme.read_text(), table))
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("bench")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--base-server", type=Path, required=True)
    run.add_argument("--candidate-server", type=Path, required=True)
    run.add_argument("--kv-cache-config", type=Path, default=None,
                     help="kv-cache-config.v1 JSON (default: paged_radix)")
    run.add_argument("--workload", choices=("exact-hit", "prefill", "decode"),
                     default="exact-hit")
    run.add_argument("--prefill-chunk", type=int, default=128)
    run.add_argument("--max-new-tokens", type=int, default=64,
                     help="decode tokens timed by the decode workload")
    run.add_argument("--prompt-tokens", type=int, default=4096)
    run.add_argument("--reps", type=int, default=3)
    run.add_argument("--scenario", default=None)
    run.add_argument("--timeout-s", type=float, default=300.0)
    run.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    run.add_argument("--readme", type=Path, default=None)
    rep = sub.add_parser("report")
    rep.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    rep.add_argument("--readme", type=Path, default=DEFAULT_README)
    args = parser.parse_args(argv)

    if args.command == "report":
        sys.stdout.write(report(args.csv, args.readme))
        return 0
    if args.prompt_tokens <= 0 or args.reps <= 0:
        parser.error("prompt-tokens and reps must be positive")
    if args.prefill_chunk <= 0:
        parser.error("prefill-chunk must be positive")
    if args.max_new_tokens <= 0:
        parser.error("max-new-tokens must be positive")
    for binary in (args.base_server, args.candidate_server):
        if not binary.is_file():
            parser.error(f"server not found: {binary}")
    if not args.model.is_file():
        parser.error(f"model not found: {args.model}")
    if args.kv_cache_config is not None and not args.kv_cache_config.is_file():
        parser.error(f"kv cache config not found: {args.kv_cache_config}")
    config = args.kv_cache_config
    with tempfile.TemporaryDirectory(prefix="kv-cache-bench-") as tmp:
        if config is None:
            config = Path(tmp) / "paged_radix.json"
            config.write_text(json.dumps(
                {"schema": "kv-cache-config.v1", "backend": "paged_radix"}))
        rows = bench_ab(args, config)
    update_csv(args.csv, rows)
    if args.readme is not None:
        report(args.csv, args.readme)
    sys.stdout.write(markdown_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
