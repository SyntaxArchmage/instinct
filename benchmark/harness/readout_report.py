#!/usr/bin/env python3
"""Turn background readout runs into a CSV and a README table.

`background_readout.sh` leaves one directory per scenario, each holding
`summary-<mode>-<rep>.json` files. `report` flattens every run into one CSV row
and rewrites the marked block in the README with a comparison against the
default serving path (foreground):

  python3 benchmark/harness/readout_report.py report \\
    --root var/readout/bg-matrix-s1 \\
    --csv benchmark/readout/background.csv \\
    --readme README.md

The README block is delimited by `<!-- background-readout:begin -->` and
`<!-- background-readout:end -->`; text outside it is left alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

BEGIN = "<!-- background-readout:begin -->"
END = "<!-- background-readout:end -->"
DEFAULT_MODE = "foreground"
FOCUS_MODE = "background"
FIELDS = ["scenario", "mode", "rep", "requests", "output_tokens",
          "tokens_per_s", "makespan_s", "completion_p50_s", "completion_p99_s"]


def parse_summary_name(name: str) -> tuple[str, int]:
    """`summary-background-2.json` -> ('background', 2)."""
    stem = Path(name).stem.removeprefix("summary-")
    mode, rep = stem.rsplit("-", 1)
    return mode, int(rep)


def collect_rows(root: Path) -> list[dict]:
    rows = []
    for scenario_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for path in sorted(scenario_dir.glob("summary-*.json")):
            mode, rep = parse_summary_name(path.name)
            summary = json.loads(path.read_text())
            rows.append({
                "scenario": scenario_dir.name,
                "mode": mode,
                "rep": rep,
                "requests": summary["requests"],
                "output_tokens": summary["output_tokens"],
                "tokens_per_s": round(summary["tokens_per_s"], 4),
                "makespan_s": round(summary["makespan_s"], 4),
                "completion_p50_s": round(summary["completion_p50_s"], 4),
                "completion_p99_s": round(summary["completion_p99_s"], 4),
            })
    if not rows:
        raise ValueError(f"no summary-*.json files under {root}")
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _delta_pct(new: float, base: float) -> float:
    return (new - base) / base * 100.0


def _pick(rows: list[dict], scenario: str, mode: str) -> list[dict]:
    return [row for row in rows if row["scenario"] == scenario and row["mode"] == mode]


def comparison_table(rows: list[dict]) -> str:
    """Markdown table: per scenario, the default (foreground) against the
    background focus, on the focus metrics. A row is `overlap` when the
    background's tokens/s range overlaps the default's: that is noise, not a win."""
    scenarios = sorted({row["scenario"] for row in rows})
    lines = [
        "| scenario | default tokens/s | background tokens/s | delta | "
        "range overlap | default makespan | background makespan | "
        "default p99 | background p99 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for scenario in scenarios:
        base = _pick(rows, scenario, DEFAULT_MODE)
        focus = _pick(rows, scenario, FOCUS_MODE)
        if not base or not focus:
            lines.append(f"| {scenario} | pending | pending | - | - | - | - | - | - |")
            continue
        base_tps = [row["tokens_per_s"] for row in base]
        focus_tps = [row["tokens_per_s"] for row in focus]
        if len(base_tps) < 2 or len(focus_tps) < 2:
            verdict = "n/a (1 run)"
        else:
            overlap = min(focus_tps) <= max(base_tps) and min(base_tps) <= max(focus_tps)
            verdict = "yes" if overlap else "no"
        lines.append(
            f"| {scenario} "
            f"| {_mean(base_tps):.2f} "
            f"| {_mean(focus_tps):.2f} "
            f"| {_delta_pct(_mean(focus_tps), _mean(base_tps)):+.1f}% "
            f"| {verdict} "
            f"| {_mean([r['makespan_s'] for r in base]):.2f} s "
            f"| {_mean([r['makespan_s'] for r in focus]):.2f} s "
            f"| {_mean([r['completion_p99_s'] for r in base]):.2f} s "
            f"| {_mean([r['completion_p99_s'] for r in focus]):.2f} s |")
    return "\n".join(lines) + "\n"


def replace_block(text: str, body: str) -> str:
    """Replace what lies between the markers with `body`; both markers must exist."""
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise ValueError("README must contain exactly one background-readout block")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{BEGIN}\n{body}{END}{tail}"


def report(root: Path, csv_path: Path, readme: Path) -> str:
    rows = collect_rows(root)
    write_csv(rows, csv_path)
    table = comparison_table(rows)
    readme.write_text(replace_block(readme.read_text(), table))
    return table


def _improved(base: list[float], cand: list[float]) -> bool:
    """Every candidate run is above every baseline run: a range that does not overlap."""
    return min(cand) > max(base)


def _regressed(base: list[float], cand: list[float]) -> bool:
    return max(cand) < min(base)


def classify_gain(default_base: list[float], default_cand: list[float],
                  focus_base: list[float], focus_cand: list[float]) -> str:
    """Where a change belongs, from tokens/s runs on both serving paths.

    - inconclusive: a side has fewer than two runs, so no range exists.
    - discard: the focus (background) path does not improve beyond noise.
    - specialized: the focus path improves and the default path regresses, so
      the change is gated behind the background mode.
    - common: the focus path improves and the default path does not regress,
      so the change belongs on the shared path.
    """
    if min(len(default_base), len(default_cand),
           len(focus_base), len(focus_cand)) < 2:
        return "inconclusive"
    if not _improved(focus_base, focus_cand):
        return "discard"
    if _regressed(default_base, default_cand):
        return "specialized"
    return "common"


def _parse_runs(text: str) -> list[float]:
    return [float(part) for part in text.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report")
    rep.add_argument("--root", type=Path, required=True)
    rep.add_argument("--csv", type=Path, required=True)
    rep.add_argument("--readme", type=Path, required=True)
    cls = sub.add_parser("classify")
    cls.add_argument("--default-base", required=True, help="tokens/s runs, comma-separated")
    cls.add_argument("--default-cand", required=True)
    cls.add_argument("--focus-base", required=True)
    cls.add_argument("--focus-cand", required=True)
    args = parser.parse_args(argv)
    if args.command == "classify":
        print(classify_gain(_parse_runs(args.default_base), _parse_runs(args.default_cand),
                            _parse_runs(args.focus_base), _parse_runs(args.focus_cand)))
        return 0
    sys.stdout.write(report(args.root, args.csv, args.readme))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
