#!/usr/bin/env python3
"""Unit tests for the paged KV cache readout harness."""

from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import kv_cache_bench  # noqa: E402

BASE = Path("base/instinct-server")
CANDIDATE = Path("candidate/instinct-server")


def bench_args(**overrides):
    values = {
        "workload": "decode",
        "model": Path("model.gguf"),
        "base_server": BASE,
        "candidate_server": CANDIDATE,
        "prompt_tokens": 512,
        "max_new_tokens": 8,
        "suffix_tokens": 32,
        "hit_samples": 3,
        "prefill_chunk": 128,
        "reps": 3,
        "timeout_s": 300.0,
        "scenario": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def run_bench_ab(args, measure_name, fake_measure):
    labels = {BASE: "base1234", CANDIDATE: "cand5678"}
    with mock.patch.object(kv_cache_bench, measure_name,
                           side_effect=fake_measure) as measure, \
            mock.patch.object(kv_cache_bench, "server_label",
                              side_effect=lambda path: labels[path]), \
            contextlib.redirect_stdout(io.StringIO()):
        rows = kv_cache_bench.bench_ab(args, Path("paged.json"))
    return rows, measure


@contextlib.contextmanager
def stub_server(responses):
    """Stubs the server lifecycle and the HTTP replies of one measurement."""
    with mock.patch.object(bench, "free_port", return_value=1234), \
            mock.patch.object(bench, "hardware_info", return_value={}), \
            mock.patch.object(bench, "check_gpu_idle"), \
            mock.patch.object(bench, "start_server",
                              return_value=(object(), "log")) as start, \
            mock.patch.object(bench, "stop_server"), \
            mock.patch.object(bench, "http_json",
                              side_effect=responses) as http:
        yield start, http


class DecodeWorkloadTest(unittest.TestCase):
    def test_bench_ab_records_decode_predicted_ms(self):
        def fake_measure(server, *unused):
            predicted = 100.0 if server == BASE else 90.0
            return {"prompt_ms": 1.0, "predicted_ms": predicted,
                    "tokens": [11, 12]}

        rows, measure = run_bench_ab(bench_args(), "measure_cold",
                                     fake_measure)
        self.assertEqual([call.args[0] for call in measure.call_args_list],
                         [BASE, CANDIDATE, CANDIDATE, BASE, BASE, CANDIDATE])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["scenario"], "paged_decode-p512-chunk128-new8")
        self.assertEqual(row["metric"], "predicted_ms")
        self.assertEqual(row["unit"], "ms")
        self.assertEqual(row["base_commit"], "base1234")
        self.assertEqual(row["cand_commit"], "cand5678")
        self.assertEqual(row["base"], "100.000")
        self.assertEqual(row["cand"], "90.000")
        self.assertEqual(row["delta_pct"], "-10.0")
        self.assertEqual(row["reps"], "3")
        self.assertIn("server predicted_ms over 8 decode tokens", row["notes"])

    def test_decode_token_mismatch_fails(self):
        tokens = {BASE: [1, 2], CANDIDATE: [1, 3]}

        def fake_measure(server, *unused):
            return {"prompt_ms": 1.0, "predicted_ms": 10.0,
                    "tokens": tokens[server]}

        with self.assertRaises(bench.BenchError):
            run_bench_ab(bench_args(), "measure_cold", fake_measure)

    def test_measure_cold_validates_timings(self):
        payload = {"tokens": [1, 2],
                   "timings": {"prompt_n": 512, "cache_n": 0,
                               "predicted_n": 8, "prompt_ms": 3.5,
                               "predicted_ms": 42.5}}
        with stub_server([(200, payload)]):
            measured = kv_cache_bench.measure_cold(
                Path("server"), Path("model.gguf"), Path("paged.json"), 512,
                8, 128, 300.0)
        self.assertEqual(measured, {"prompt_ms": 3.5, "predicted_ms": 42.5,
                                    "tokens": [1, 2]})

    def test_measure_cold_rejects_bad_timings(self):
        base_timings = {"prompt_n": 512, "cache_n": 0, "predicted_n": 8,
                        "prompt_ms": 3.5, "predicted_ms": 42.5}
        bad_cases = [
            {**base_timings, "predicted_n": 7},
            {**base_timings, "cache_n": 1},
            {k: v for k, v in base_timings.items() if k != "predicted_ms"},
            {**base_timings, "predicted_ms": 0.0},
        ]
        for timings in bad_cases:
            with self.subTest(timings=timings), \
                    stub_server([(200, {"tokens": [1, 2],
                                        "timings": timings})]):
                with self.assertRaises(bench.BenchError):
                    kv_cache_bench.measure_cold(
                        Path("server"), Path("model.gguf"),
                        Path("paged.json"), 512, 8, 128, 300.0)


class SuffixHitWorkloadTest(unittest.TestCase):
    def test_bench_ab_records_suffix_hit_prompt_ms(self):
        def fake_measure(server, *unused):
            prompt = 80.0 if server == BASE else 40.0
            return {"prompt_ms": prompt, "tokens": [7, 8, 9]}

        rows, measure = run_bench_ab(bench_args(workload="suffix-hit"),
                                     "measure_suffix_hit", fake_measure)
        self.assertEqual(measure.call_args.args[3:7], (512, 32, 3, 128))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["scenario"],
                         "paged_suffix_hit-p512-suffix32-chunk128")
        self.assertEqual(row["metric"], "prompt_ms")
        self.assertEqual(row["delta_pct"], "-50.0")
        self.assertIn("32-token suffix after a 512-token prefix hit",
                      row["notes"])
        self.assertIn("median of 3 distinct suffixes", row["notes"])

    def test_measure_suffix_hit_takes_median_of_hits(self):
        hit = {"cache_n": 16, "prompt_n": 4}
        responses = [
            (200, {"tokens": [1], "timings": {"cache_n": 0, "prompt_n": 16}}),
            (200, {"tokens": [2], "timings": {**hit, "prompt_ms": 5.0}}),
            (200, {"tokens": [3], "timings": {**hit, "prompt_ms": 3.0}}),
        ]
        with stub_server(responses) as (start, http):
            measured = kv_cache_bench.measure_suffix_hit(
                Path("server"), Path("model.gguf"), Path("paged.json"), 16, 4,
                2, 128, 300.0)
        self.assertEqual(measured, {"prompt_ms": 4.0, "tokens": [2, 3]})
        self.assertEqual(http.call_count, 3)
        command = start.call_args.args[0]
        self.assertEqual(
            command[command.index("--prefill-cache-entries") + 1], "3")

    def test_measure_suffix_hit_rejects_missed_prefix(self):
        responses = [
            (200, {"tokens": [1], "timings": {}}),
            (200, {"tokens": [2], "timings": {"cache_n": 0, "prompt_n": 20,
                                              "prompt_ms": 5.0}}),
        ]
        with stub_server(responses), self.assertRaises(bench.BenchError):
            kv_cache_bench.measure_suffix_hit(
                Path("server"), Path("model.gguf"), Path("paged.json"), 16, 4,
                2, 128, 300.0)

    def test_suffix_cache_holds_prefix_and_every_hit(self):
        self.assertEqual(kv_cache_bench.suffix_cache_args(16, 4, 2),
                         ["--prefill-cache-tokens", "8192",
                          "--prefill-cache-entries", "3"])
        self.assertEqual(kv_cache_bench.suffix_cache_args(4096, 32, 3),
                         ["--prefill-cache-tokens", "16512",
                          "--prefill-cache-entries", "4"])

    def test_cli_rejects_non_positive_hit_samples(self):
        argv = ["bench", "--model", "m.gguf", "--base-server", "b",
                "--candidate-server", "c", "--workload", "suffix-hit",
                "--hit-samples", "0"]
        with contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            kv_cache_bench.main(argv)


if __name__ == "__main__":
    unittest.main()
