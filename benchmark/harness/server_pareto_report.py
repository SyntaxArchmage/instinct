#!/usr/bin/env python3
"""Build serving memory/throughput Pareto tables from readouts.

Reads `server_matrix.py` readouts, `server_compare.py` readouts, and the
baseline burst readouts, normalizes each measured engine/concurrency point to
the same row shape, and marks which points lie on the memory-vs-throughput
Pareto frontier inside each measurement protocol and workload shape.

Usage: server_pareto_report.py <readout.json|directory> ... \\
           [--json OUT] [--markdown OUT]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_bench  # noqa: E402

GIB = 1024 * bench.MIB


def _stat_median(value) -> float | None:
    if isinstance(value, dict):
        return value.get("median")
    return value


def _row(engine: str, protocol: str, source: str, concurrency,
         prompt_tokens, max_new_tokens, requests_per_s,
         decode_tokens_per_s, peak_device_bytes, max_rss_kb,
         model: str | None = None, hardware: tuple | None = None) -> dict:
    return {
        "engine": engine,
        "protocol": protocol,
        "source": source,
        "concurrency": concurrency,
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new_tokens,
        "requests_per_s": requests_per_s,
        "decode_tokens_per_s": decode_tokens_per_s,
        "peak_device_bytes": peak_device_bytes,
        "max_rss_kb": max_rss_kb,
        "model": model,
        "hardware": hardware,
    }


def _identity(payload: dict) -> tuple[str | None, tuple | None]:
    model = payload.get("model") or {}
    model_sha = model.get("sha256") if isinstance(model, dict) else None
    gpus = (payload.get("hardware") or {}).get("gpus") or []
    hardware = tuple(sorted(
        str(gpu.get("uuid") or gpu.get("index")) for gpu in gpus))
    return model_sha, hardware


def matrix_rows(payload: dict, source: str) -> list[dict]:
    rows = []
    for variant in payload.get("variants", []):
        burst = variant.get("burst")
        if not burst:
            continue
        rows.append(_row(
            "instinct", "server_matrix-burst", source, burst["requests"],
            payload.get("prompt_tokens"), payload.get("max_new_tokens"),
            burst.get("requests_per_s"),
            _stat_median(variant.get("uncached_decode_tokens_per_s")),
            variant.get("peak_device_bytes"), variant.get("max_rss_kb"),
            *_identity(payload)))
    return rows


def compare_rows(payload: dict, source: str) -> list[dict]:
    burst = payload.get("burst")
    if not burst:
        return []
    prompts = payload.get("prompt_tokens") or []
    prompt_tokens = prompts[0] if len(prompts) == 1 else None
    rows = []
    for engine in ("instinct", "llama"):
        leg = burst.get(engine)
        if not leg:
            continue
        memory = (payload.get("legs", {}).get(engine) or {}).get("memory", {})
        rows.append(_row(
            engine, "server_compare-burst", source, leg.get("requests"),
            prompt_tokens, payload.get("max_new_tokens"),
            leg.get("requests_per_s"), None,
            memory.get("peak_device_bytes"), memory.get("max_rss_kb"),
            *_identity(payload)))
    return rows


def baseline_rows(payload: dict, source: str) -> list[dict]:
    rows = []
    for point in payload.get("points", []):
        rows.append(_row(
            point.get("engine") or payload.get("engine"),
            payload.get("protocol", "baseline-burst"), source,
            point.get("concurrency"), payload.get("prompt_tokens"),
            payload.get("max_new_tokens"), point.get("requests_per_s"),
            point.get("decode_tokens_per_s"),
            point.get("peak_device_bytes"), point.get("max_rss_kb"),
            *_identity(payload)))
    return rows


def load_rows(path: Path) -> list[dict]:
    payload = bench.read_json(path)
    schema = payload.get("schema") if isinstance(payload, dict) else None
    source = str(path)
    if schema == server_bench.READOUT_SCHEMA:
        return matrix_rows(payload, source)
    if schema == "instinct-server-compare.v1":
        return compare_rows(payload, source)
    if schema == "instinct-server-baseline.v1":
        return baseline_rows(payload, source)
    return []


def mark_pareto(rows: list[dict]) -> list[dict]:
    """Mark rows not dominated on (lower memory, higher requests/s)."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row.get("protocol"), row.get("prompt_tokens"),
               row.get("max_new_tokens"), row.get("model"),
               row.get("hardware"))
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        for row in group:
            memory = row.get("peak_device_bytes")
            rate = row.get("requests_per_s")
            if memory is None or rate is None:
                row["pareto"] = None
                row["dominated_by"] = []
                continue
            dominators = []
            for other in group:
                o_memory = other.get("peak_device_bytes")
                o_rate = other.get("requests_per_s")
                if other is row or o_memory is None or o_rate is None:
                    continue
                if (o_memory <= memory and o_rate >= rate
                        and (o_memory < memory or o_rate > rate)):
                    dominators.append((other.get("engine"),
                                       other.get("concurrency")))
            row["pareto"] = not dominators
            row["dominated_by"] = dominators
    return rows


def render_markdown(rows: list[dict]) -> str:
    lines = [
        "| engine | protocol | c | prompt/new | req/s | "
        "peak VRAM (GiB) | max RSS (MiB) | Pareto |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: (
            str(r.get("protocol")), r.get("prompt_tokens") or 0,
            r.get("max_new_tokens") or 0, str(r.get("engine")),
            r.get("concurrency") or 0)):
        peak = row.get("peak_device_bytes")
        rss = row.get("max_rss_kb")
        rate = row.get("requests_per_s")
        pareto = ("n/a" if row.get("pareto") is None
                  else ("yes" if row.get("pareto") else "no"))
        lines.append(
            f"| {row.get('engine')} | {row.get('protocol')} | "
            f"{row.get('concurrency')} | "
            f"{row.get('prompt_tokens')}/{row.get('max_new_tokens')} | "
            f"{'n/a' if rate is None else format(rate, '.2f')} | "
            f"{'n/a' if peak is None else format(peak / GIB, '.2f')} | "
            f"{'n/a' if rss is None else format(rss / 1024.0, '.0f')} | "
            f"{pareto} |")
    return "\n".join(lines) + "\n"


def collect(paths: list[Path]) -> list[dict]:
    files: set[Path] = set()
    for path in paths:
        if path.is_dir():
            files.update(path.rglob("*.json"))
        else:
            files.add(path)
    rows = []
    for path in sorted(files):
        try:
            rows.extend(load_rows(path))
        except (OSError, ValueError, bench.BenchError):
            continue
    return mark_pareto(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+",
                        help="readout files or directories")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    rows = collect(args.inputs)
    markdown = render_markdown(rows)
    if args.json:
        bench.write_json(args.json, {"schema": "serving-pareto.v1",
                                     "rows": rows})
    if args.markdown:
        args.markdown.write_text(markdown)
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
