#!/usr/bin/env python3
"""Unit tests for the background readout report: CSV rows, the comparison
table against the default serving path, and the README block replacement."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import readout_report as rr  # noqa: E402


def write_summary(root: Path, scenario: str, mode: str, rep: int, tps: float,
                  makespan: float, p50: float, p99: float) -> None:
    directory = root / scenario
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"summary-{mode}-{rep}.json").write_text(json.dumps({
        "requests": 16, "output_tokens": 4058, "tokens_per_s": tps,
        "makespan_s": makespan, "completion_p50_s": p50,
        "completion_p99_s": p99}))


class ParseTest(unittest.TestCase):
    def test_mode_and_rep_come_from_the_name(self):
        self.assertEqual(rr.parse_summary_name("summary-foreground-2.json"),
                         ("foreground", 2))
        self.assertEqual(rr.parse_summary_name("summary-background-1.json"),
                         ("background", 1))


class CollectTest(unittest.TestCase):
    def test_one_row_per_run_with_the_focus_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_summary(root, "bg-n16-burst", "foreground", 1, 77.0, 52.0, 34.0, 52.0)
            write_summary(root, "bg-n16-burst", "background", 1, 79.0, 51.0, 33.0, 51.0)
            rows = rr.collect_rows(root)
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["scenario"] for row in rows}, {"bg-n16-burst"})
        self.assertEqual(set(rows[0]), set(rr.FIELDS))

    def test_empty_root_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                rr.collect_rows(Path(directory))


class CsvTest(unittest.TestCase):
    def test_csv_has_the_header_and_each_row(self):
        rows = [{field: 1 for field in rr.FIELDS}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out" / "background.csv"
            rr.write_csv(rows, path)
            lines = path.read_text().strip().split("\n")
        self.assertEqual(lines[0], ",".join(rr.FIELDS))
        self.assertEqual(len(lines), 2)


class TableTest(unittest.TestCase):
    def rows(self):
        return [
            {"scenario": "bg-n16-burst", "mode": "foreground", "rep": 1,
             "tokens_per_s": 77.0, "makespan_s": 52.0, "completion_p99_s": 52.0,
             "completion_p50_s": 34.0, "requests": 16, "output_tokens": 4058},
            {"scenario": "bg-n16-burst", "mode": "background", "rep": 1,
             "tokens_per_s": 79.0, "makespan_s": 51.0, "completion_p99_s": 51.0,
             "completion_p50_s": 33.0, "requests": 16, "output_tokens": 4058},
        ]

    def test_background_delta_against_default(self):
        table = rr.comparison_table(self.rows())
        self.assertIn("| bg-n16-burst |", table)
        self.assertIn("+2.6%", table)  # (79 - 77) / 77
        # One run per mode: the ranges are points, so overlap is not decidable.
        self.assertIn("| n/a (1 run) |", table)

    def test_single_runs_do_not_claim_overlap_either_way(self):
        table = rr.comparison_table(self.rows())
        self.assertNotIn("| yes |", table)
        self.assertNotIn("| no |", table)

    def test_overlapping_ranges_are_marked(self):
        rows = self.rows()
        # Both modes need two runs for a range. Default [77.0, 77.5] and
        # background [76.5, 78.0] overlap.
        rows[1]["tokens_per_s"] = 76.5
        rows.append({**rows[1], "rep": 2, "tokens_per_s": 78.0})
        rows.append({**rows[0], "rep": 2, "tokens_per_s": 77.5})
        table = rr.comparison_table(rows)
        self.assertIn("| yes |", table)

    def test_scenario_without_background_is_pending(self):
        rows = self.rows()[:1]
        self.assertIn("pending", rr.comparison_table(rows))


class ReadmeBlockTest(unittest.TestCase):
    def test_only_the_marked_block_is_replaced(self):
        text = f"before\n{rr.BEGIN}\nold\n{rr.END}\nafter\n"
        updated = rr.replace_block(text, "new\n")
        self.assertEqual(updated, f"before\n{rr.BEGIN}\nnew\n{rr.END}\nafter\n")

    def test_missing_markers_are_an_error(self):
        with self.assertRaises(ValueError):
            rr.replace_block("no markers here\n", "x\n")


class ReportTest(unittest.TestCase):
    def test_report_writes_csv_and_readme_block(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "readout"
            write_summary(root, "bg-n16-burst", "foreground", 1, 77.0, 52.0, 34.0, 52.0)
            write_summary(root, "bg-n16-burst", "background", 1, 79.0, 51.0, 33.0, 51.0)
            readme = Path(directory) / "README.md"
            readme.write_text(f"intro\n{rr.BEGIN}\n{rr.END}\noutro\n")
            csv_path = Path(directory) / "benchmark" / "readout" / "background.csv"
            table = rr.report(root, csv_path, readme)
            text = readme.read_text()
            self.assertTrue(csv_path.exists())
        self.assertIn("bg-n16-burst", table)
        self.assertIn(rr.BEGIN + "\n" + table + rr.END, text)
        self.assertTrue(text.startswith("intro\n"))
        self.assertTrue(text.endswith("outro\n"))


class ClassifyGainTest(unittest.TestCase):
    """Where a change belongs: the shared path, the background branch, or nowhere."""

    def test_single_runs_are_inconclusive(self):
        self.assertEqual(rr.classify_gain([77.0], [79.0, 79.2],
                                          [78.0, 78.2], [80.0, 80.4]), "inconclusive")

    def test_no_focus_improvement_is_discarded(self):
        # Focus ranges overlap: noise, not a gain.
        self.assertEqual(rr.classify_gain([77.0, 77.5], [77.2, 77.6],
                                          [79.0, 79.5], [79.2, 79.8]), "discard")

    def test_focus_gain_with_neutral_default_is_common(self):
        self.assertEqual(rr.classify_gain([77.0, 77.5], [77.2, 77.6],
                                          [79.0, 79.5], [80.5, 81.0]), "common")

    def test_focus_gain_with_default_regression_is_specialized(self):
        # Default candidate max (75.0) is below default baseline min (77.0).
        self.assertEqual(rr.classify_gain([77.0, 77.5], [74.8, 75.0],
                                          [79.0, 79.5], [80.5, 81.0]), "specialized")

    def test_cli_prints_the_class(self):
        import io
        from contextlib import redirect_stdout
        out = io.StringIO()
        with redirect_stdout(out):
            rr.main(["classify", "--default-base", "77.0,77.5",
                     "--default-cand", "77.2,77.6", "--focus-base", "79.0,79.5",
                     "--focus-cand", "80.5,81.0"])
        self.assertEqual(out.getvalue().strip(), "common")


if __name__ == "__main__":
    unittest.main()
