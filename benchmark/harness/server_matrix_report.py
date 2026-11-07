#!/usr/bin/env python3
"""Cross-set table over server_matrix.py artifacts.

One row per (set, scenario, class, cache variant). A workload artifact's class
is its mode; a burst artifact contributes one row per declared traffic class.
Per-tag medians stay joined as `tag=value` so a cache-state difference remains
visible; burst columns come from the variant that ran the concurrent leg.
Read-only: this tool never measures, it only formats what the matrix already
wrote.

Usage: server_matrix_report.py <prefix.meta.json> [<more manifests> ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_bench  # noqa: E402

MANIFEST_SCHEMA_PATH = (bench.ROOT / "contract" / "schema" /
                        "server-matrix.v1.json")
LEGACY_SHAPE_KEYS = ("prompt_tokens", "max_new_tokens", "requests",
                     "concurrency", "max_concurrency", "cache_budgets")


def tag_metric(variant: dict, key: str) -> str:
    """`tag=median` for every tag that recorded the metric, or `-`."""
    parts = []
    for tag in server_bench.CACHE_TAGS:
        stats = variant.get(f"{tag}_{key}")
        if isinstance(stats, dict) and stats.get("median") is not None:
            parts.append(f"{tag}={stats['median']:.1f}")
    return " ".join(parts) or "-"


def single_metric(stats: dict | None, scale: float = 1.0) -> str:
    """One untagged median (a mixed-class row), or `-`."""
    if not isinstance(stats, dict) or stats.get("median") is None:
        return "-"
    return f"{stats['median'] * scale:.1f}"


def burst_extras(source: dict) -> list[str]:
    """The queue/continuation parts shared by variant and class burst rows."""
    parts = []
    queue = source.get("queue_ms") or {}
    if queue.get("median") is not None:
        parts.append(f"q={queue['median']:.1f}ms")
    if source.get("continuations_per_s") is not None:
        parts.append(f"cont={source['continuations_per_s']:.1f}/s")
    return parts


def class_burst_text(entry: dict, overall: dict) -> str:
    """A class row's share of the burst; descriptor-driven, not name-driven."""
    parts = [f"n={entry.get('n')}", *burst_extras(entry)]
    if overall.get("peak_active") is not None:
        parts.append(f"active={overall['peak_active']}")
    return " ".join(parts)


def burst_text(burst: dict | None) -> str:
    if not burst:
        return "-"
    parts = [f"{burst['requests']}@{burst['requests_per_s']:.2f}req/s",
             *burst_extras(burst)]
    itl = burst.get("itl_ms") or {}
    if itl.get("median") is not None:
        parts.append(f"itl={itl['median']:.1f}ms")
    if burst.get("peak_active") is not None:
        parts.append(f"active={burst['peak_active']}")
    return " ".join(parts)


def rows_for_set(manifest: Path) -> tuple[dict, list[dict]]:
    meta = bench.read_json(manifest)
    if meta.get("schema") is not None:
        errors = bench.schema_errors(meta, MANIFEST_SCHEMA_PATH,
                                     "matrix manifest")
        if errors:
            bench.fail(f"{manifest}: " + "; ".join(errors[:5]),
                       bench.EXIT_PARTIAL)
    elif meta.get("matrix") != "server":
        raise SystemExit(f"{manifest}: not a server matrix manifest")
    prefix = Path(meta["prefix"]).name
    label = f"{Path(meta.get('model', 'unknown')).stem}@{meta.get('stamp', 'unknown')}"
    suite = meta.get("suite") or {}
    digest = str(suite.get("tier_digest") or "?")[:8]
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
        expected = (meta.get("scenario_digests") or {}).get(scenario)
        actual = artifact.get("spec_digest")
        if expected is not None and actual is not None and expected != actual:
            print(f"warning: {path}: spec digest {actual[:8]} does not match "
                  f"the manifest's {expected[:8]}", file=sys.stderr)
        mode = artifact.get("mode")
        code = artifact.get("code") or {}
        commit = (code.get("commit") or "unknown")[:8]
        if code.get("dirty"):
            commit += "+"
        if mode == "mixed":
            burst = artifact.get("burst") or {}
            classes = burst.get("classes") or []
            if not classes:
                raise SystemExit(f"{path}: burst artifact has no classes")
            overall = burst.get("overall") or {}
            for entry in classes:
                rows.append({
                    "set": label,
                    "tier": meta.get("tier"),
                    "digest": digest,
                    "commit": commit,
                    "status": meta.get("status"),
                    "scenario": scenario,
                    "class": entry.get("name"),
                    "cache": artifact.get("cache_tokens"),
                    "hit_rate": None,
                    "rate": f"{entry.get('rate_label')}: "
                            f"{single_metric(entry.get(entry.get('rate_key')))}",
                    "prefill":
                        single_metric(entry.get("prefill_tokens_per_s")),
                    # Per-class TTFT is stored in seconds.
                    "ttft": single_metric(entry.get("ttft_s"), 1000.0),
                    "itl": single_metric(entry.get("itl_ms")),
                    "burst": class_burst_text(entry, overall),
                })
            continue
        metric = artifact.get("metric") or {}
        rate_key = metric.get("rate_key")
        rate_label = metric.get("rate_label")
        if rate_key is None:
            spec = server_bench.MODE_SPECS.get(mode)
            if spec is None:
                raise SystemExit(f"{path}: unknown mode {mode!r}")
            rate_key, rate_label = spec.rate_key, spec.rate_label
        for index, variant in enumerate(artifact.get("variants") or []):
            rows.append({
                "set": label,
                "tier": meta.get("tier"),
                "digest": digest,
                "commit": commit,
                "status": meta.get("status"),
                "scenario": scenario,
                "class": mode,
                "cache": variant.get("cache_tokens"),
                "hit_rate": variant.get("hit_rate"),
                # The label keeps tokens/s and forward-rows/s from reading as
                # the same unit across scenarios.
                "rate": f"{rate_label}: {tag_metric(variant, rate_key)}",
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
    columns = (("set", "set"), ("tier", "tier"), ("digest", "digest"),
               ("commit", "commit"), ("status", "status"),
               ("scenario", "scenario"), ("class", "class"),
               ("cache", "cache"),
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


def comparability_key(meta: dict) -> tuple[str, str]:
    """One identity per set: the same digest means the same measured recipe.

    A catalog digest covers workload and resolved scenarios. Older manifests
    have no digest; they fall back to their workload (or flat knobs) so legacy
    sets still compare instead of silently merging.
    """
    suite = meta.get("suite") or {}
    if suite.get("tier_digest"):
        return ("suite", str(suite["tier_digest"]))
    if meta.get("workload"):
        return ("workload", bench.sha256_bytes(
            bench.canonical_json(meta["workload"])))
    legacy = {key: meta.get(key) for key in LEGACY_SHAPE_KEYS}
    return ("legacy", bench.sha256_bytes(bench.canonical_json(legacy)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path,
                        help="<prefix>.meta.json files written by server_matrix.py")
    args = parser.parse_args(argv)
    rows = []
    identities = set()
    try:
        for manifest in args.manifests:
            meta, set_rows = rows_for_set(manifest)
            rows.extend(set_rows)
            identities.add(comparability_key(meta))
            if meta.get("status") != "complete":
                print(f"warning: {manifest}: status={meta.get('status')}",
                      file=sys.stderr)
    except bench.BenchError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code
    if len(identities) > 1:
        print("warning: sets were measured with different recipes; "
              "rows are not directly comparable", file=sys.stderr)
    print(format_rows(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
