#!/usr/bin/env python3
"""Cross-set table over server_matrix.sh artifacts.

One row per (set, scenario, cache variant). Per-tag medians stay joined as
`tag=value` so a cache-state difference remains visible; burst columns come
from the variant that ran the concurrent leg. Read-only: this tool never
measures, it only formats what the matrix already wrote.

Usage: server_matrix_report.py <prefix.meta.json> [<more manifests> ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_bench  # noqa: E402


def tag_metric(variant: dict, key: str) -> str:
    """`tag=median` for every tag that recorded the metric, or `-`."""
    parts = []
    for tag in server_bench.CACHE_TAGS:
        stats = variant.get(f"{tag}_{key}")
        if isinstance(stats, dict) and stats.get("median") is not None:
            parts.append(f"{tag}={stats['median']:.1f}")
    return " ".join(parts) or "-"


def burst_text(burst: dict | None) -> str:
    if not burst:
        return "-"
    parts = [f"{burst['requests']}@{burst['requests_per_s']:.2f}req/s"]
    queue = burst.get("queue_ms") or {}
    if queue.get("median") is not None:
        parts.append(f"q={queue['median']:.1f}ms")
    if burst.get("continuations_per_s") is not None:
        parts.append(f"cont={burst['continuations_per_s']:.1f}/s")
    itl = burst.get("itl_ms") or {}
    if itl.get("median") is not None:
        parts.append(f"itl={itl['median']:.1f}ms")
    if burst.get("peak_active") is not None:
        parts.append(f"active={burst['peak_active']}")
    return " ".join(parts)


def rows_for_set(manifest: Path) -> tuple[dict, list[dict]]:
    meta = bench.read_json(manifest)
    if meta.get("matrix") != "server" or not isinstance(meta.get("prefix"), str):
        raise SystemExit(f"{manifest}: not a server matrix manifest")
    prefix = Path(meta["prefix"]).name
    label = f"{Path(meta.get('model', 'unknown')).stem}@{meta.get('stamp', 'unknown')}"
    # A completed manifest lists every scenario it wrote, so exact paths avoid
    # rescanning the shared OUT_DIR. A running/failed manifest may list a
    # scenario before its file exists (skipped) or, if written by an older
    # script, no list at all -- fall back to the directory.
    names = meta.get("scenarios") or []
    if names:
        entries = [(name, manifest.parent / f"{prefix}_{name}.json")
                   for name in names]
    else:
        entries = [(path.name[len(prefix) + 1:-len(".json")], path)
                   for path in sorted(manifest.parent.glob(prefix + "_*.json"))]
    rows = []
    for scenario, path in entries:
        if not path.is_file():
            # A complete manifest that lost an artifact is no longer complete;
            # running/failed manifests may name a scenario that never ran.
            if meta.get("status") == "complete":
                print(f"warning: {manifest}: missing {path.name}",
                      file=sys.stderr)
            continue
        artifact = bench.read_json(path)
        if artifact.get("schema") != server_bench.READOUT_SCHEMA:
            raise SystemExit(
                f"{path}: unsupported schema {artifact.get('schema')}")
        mode = artifact.get("mode")
        rate = server_bench.RATE_METRICS.get(mode)
        if rate is None:
            raise SystemExit(f"{path}: unknown mode {mode!r}")
        code = artifact.get("code") or {}
        commit = (code.get("commit") or "unknown")[:8]
        if code.get("dirty"):
            commit += "+"
        for index, variant in enumerate(artifact.get("variants") or []):
            rows.append({
                "set": label,
                "commit": commit,
                "status": meta.get("status"),
                "scenario": scenario,
                "cache": variant.get("cache_tokens"),
                "hit_rate": variant.get("hit_rate"),
                # The label keeps tokens/s and forward-rows/s from reading as
                # the same unit across scenarios.
                "rate": f"{rate[1]}: {tag_metric(variant, rate[0])}",
                "prefill": tag_metric(variant, "prefill_tokens_per_s"),
                "ttft": tag_metric(variant, "ttft_ms"),
                "itl": tag_metric(variant, "itl_ms"),
                # The burst runs once per scenario, on the first variant; its
                # prompts are cold, so that variant's cache config does not
                # describe it.
                "burst": burst_text(variant.get("burst") if index == 0 else None),
            })
    return meta, rows


def format_rows(rows: list[dict]) -> str:
    columns = (("set", "set"), ("commit", "commit"), ("status", "status"),
               ("scenario", "scenario"), ("cache", "cache"),
               ("hit_rate", "hit_rate"), ("rate", "rate"),
               ("prefill", "prefill t/s"), ("ttft", "ttft ms"),
               ("itl", "itl ms"), ("burst", "burst"))
    rendered = [[("-" if row[key] is None else str(row[key]))
                 for key, _ in columns] for row in rows]
    widths = [max([len(head)] + [len(line[i]) for line in rendered])
              for i, (_, head) in enumerate(columns)]
    line = "  ".join(head.ljust(width)
                     for (_, head), width in zip(columns, widths))
    out = [line, "  ".join("-" * width for width in widths)]
    out += ["  ".join(cell.ljust(width)
                      for cell, width in zip(values, widths))
            for values in rendered]
    return "\n".join(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path,
                        help="<prefix>.meta.json files written by server_matrix.sh")
    args = parser.parse_args(argv)
    rows = []
    shapes = set()
    try:
        for manifest in args.manifests:
            meta, set_rows = rows_for_set(manifest)
            rows.extend(set_rows)
            shapes.add((meta.get("prompt_tokens"), meta.get("max_new_tokens"),
                        meta.get("requests"), meta.get("concurrency"),
                        meta.get("max_concurrency"),
                        str(meta.get("cache_budgets"))))
            if meta.get("status") != "complete":
                print(f"warning: {manifest}: status={meta.get('status')}",
                      file=sys.stderr)
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code
    if len(shapes) > 1:
        print("warning: sets were measured with different workload shapes; "
              "rows are not directly comparable", file=sys.stderr)
    print(format_rows(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
