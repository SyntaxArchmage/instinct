#!/usr/bin/env python3
"""Unit tests for the background trace: generation, serialization, the
nearest-rank percentile, and the background summary. No server or GPU."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import background_trace as bt  # noqa: E402


class GenerateTraceTest(unittest.TestCase):
    def test_same_seed_gives_the_same_trace(self):
        first = bt.trace_to_json(bt.generate_trace(64, 7, "poisson", 2.0))
        second = bt.trace_to_json(bt.generate_trace(64, 7, "poisson", 2.0))
        self.assertEqual(first, second)

    def test_different_seed_changes_the_trace(self):
        first = bt.trace_to_json(bt.generate_trace(64, 1))
        second = bt.trace_to_json(bt.generate_trace(64, 2))
        self.assertNotEqual(first, second)

    def test_burst_arrives_all_at_zero(self):
        trace = bt.generate_trace(32, 3, "burst")
        self.assertTrue(all(item.arrival_s == 0.0 for item in trace))

    def test_poisson_arrivals_are_increasing_and_positive(self):
        trace = bt.generate_trace(200, 4, "poisson", 5.0)
        arrivals = [item.arrival_s for item in trace]
        self.assertGreater(arrivals[0], 0.0)
        self.assertEqual(arrivals, sorted(arrivals))
        self.assertTrue(all(a < b for a, b in zip(arrivals, arrivals[1:])))

    def test_lengths_stay_within_bounds(self):
        for item in bt.generate_trace(500, 5):
            self.assertGreaterEqual(item.prompt_tokens, 1)
            self.assertLessEqual(item.prompt_tokens, bt.MAX_PROMPT_TOKENS)
            self.assertGreaterEqual(item.output_tokens, 1)
            self.assertLessEqual(item.output_tokens, bt.MAX_OUTPUT_TOKENS)

    def test_class_mix_follows_the_weights(self):
        trace = bt.generate_trace(3000, 6)
        for name, weight, *_ in bt.CLASSES:
            share = sum(item.request_class == name for item in trace) / len(trace)
            self.assertAlmostEqual(share, weight, delta=0.05, msg=name)

    def test_bad_arguments_are_rejected(self):
        with self.assertRaises(ValueError):
            bt.generate_trace(0, 1)
        with self.assertRaises(ValueError):
            bt.generate_trace(4, 1, "uniform")
        with self.assertRaises(ValueError):
            bt.generate_trace(4, 1, "poisson", 0.0)


class SerializationTest(unittest.TestCase):
    def test_trace_round_trips_through_json(self):
        trace = bt.generate_trace(40, 8, "poisson", 3.0)
        restored = bt.trace_from_json(bt.trace_to_json(trace))
        self.assertEqual(restored, trace)
        json.loads(bt.trace_to_json(trace))  # is valid JSON


class PercentileTest(unittest.TestCase):
    def test_nearest_rank(self):
        values = [5.0, 1.0, 4.0, 2.0, 3.0]
        self.assertEqual(bt.percentile(values, 0.50), 3.0)
        self.assertEqual(bt.percentile(values, 0.99), 5.0)
        self.assertEqual(bt.percentile(values, 0.01), 1.0)

    def test_empty_input_is_an_error(self):
        with self.assertRaises(ValueError):
            bt.percentile([], 0.5)


class SummarizeTest(unittest.TestCase):
    def test_background_metrics_from_rows(self):
        rows = [
            {"start_s": 0.0, "end_s": 2.0, "output_tokens": 100},
            {"start_s": 0.0, "end_s": 4.0, "output_tokens": 300},
            {"start_s": 0.0, "end_s": 8.0, "output_tokens": 600},
        ]
        summary = bt.summarize(rows)
        self.assertEqual(summary["requests"], 3)
        self.assertEqual(summary["output_tokens"], 1000)
        self.assertEqual(summary["makespan_s"], 8.0)
        self.assertEqual(summary["tokens_per_s"], 125.0)
        self.assertEqual(summary["completion_p50_s"], 4.0)
        self.assertEqual(summary["completion_p99_s"], 8.0)

    def test_empty_rows_are_an_error(self):
        with self.assertRaises(ValueError):
            bt.summarize([])


class PromptIdentityTest(unittest.TestCase):
    def test_requests_do_not_share_a_prefix(self):
        first = bt.prompt_csv(0, 16).split(",")[0]
        second = bt.prompt_csv(1, 16).split(",")[0]
        self.assertNotEqual(first, second)


class CompareTest(unittest.TestCase):
    def test_mode_is_everything_before_the_repetition(self):
        self.assertEqual(bt.mode_of("summary-foreground-2.json"), "foreground")
        self.assertEqual(bt.mode_of("summary-background-1.json"), "background")
        self.assertEqual(bt.mode_of("summary-background-c4096-3.json"),
                         "background-c4096")

    def test_compare_aggregates_each_mode(self):
        runs = {
            "background": [
                {"tokens_per_s": 79.0, "makespan_s": 51.0, "completion_p50_s": 33.0},
                {"tokens_per_s": 80.0, "makespan_s": 50.0, "completion_p50_s": 31.0},
            ],
        }
        (row,) = bt.compare(runs)
        self.assertEqual(row["mode"], "background")
        self.assertEqual(row["runs"], 2)
        self.assertAlmostEqual(row["tokens_per_s_mean"], 79.5)
        self.assertEqual(row["tokens_per_s_min"], 79.0)
        self.assertEqual(row["tokens_per_s_max"], 80.0)
        self.assertAlmostEqual(row["makespan_s_mean"], 50.5)
        self.assertAlmostEqual(row["completion_p50_s_mean"], 32.0)

    def test_empty_mode_is_an_error(self):
        with self.assertRaises(ValueError):
            bt.compare({"foreground": []})

    def test_table_has_a_header_and_one_line_per_mode(self):
        rows = bt.compare({
            "foreground": [{"tokens_per_s": 77.0, "makespan_s": 52.0,
                            "completion_p50_s": 34.0}],
            "background": [{"tokens_per_s": 79.0, "makespan_s": 51.0,
                            "completion_p50_s": 33.0}],
        })
        lines = bt.format_table(rows).strip().split("\n")
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("mode"))
        self.assertTrue(lines[1].startswith("foreground"))
        self.assertTrue(lines[2].startswith("background"))

    def test_loads_summaries_grouped_by_mode(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, tps in (("summary-foreground-1.json", 77.0),
                              ("summary-foreground-2.json", 78.0),
                              ("summary-background-1.json", 79.0)):
                (root / name).write_text(json.dumps({
                    "tokens_per_s": tps, "makespan_s": 52.0,
                    "completion_p50_s": 34.0}))
            runs = bt.load_runs_by_mode(root)
        self.assertEqual({mode: len(items) for mode, items in runs.items()},
                         {"foreground": 2, "background": 1})

    def test_empty_directory_is_an_error(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                bt.load_runs_by_mode(Path(directory))


if __name__ == "__main__":
    unittest.main()
