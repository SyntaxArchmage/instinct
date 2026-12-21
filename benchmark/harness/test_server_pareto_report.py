"""Unit tests for the serving Pareto report."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_pareto_report  # noqa: E402


def _row(engine="a", rate=4.0, peak=100, concurrency=2, protocol="p",
         **extra):
    row = {"engine": engine, "protocol": protocol, "prompt_tokens": 32,
           "max_new_tokens": 32, "concurrency": concurrency,
           "requests_per_s": rate, "peak_device_bytes": peak}
    row.update(extra)
    return row


class ProducerRowTest(unittest.TestCase):
    def test_baseline_row_uses_payload_engine_and_identity(self):
        payload = {
            "engine": "vllm", "protocol": "server_compare-burst",
            "prompt_tokens": 32, "max_new_tokens": 32,
            "model": {"path": "m", "sha256": "a" * 64},
            "hardware": {"gpus": [{"uuid": "gpu-0"}]},
            "points": [{"concurrency": 2, "requests_per_s": 4.0,
                        "decode_tokens_per_s": 128.0,
                        "peak_device_bytes": 100, "max_rss_kb": 10}],
        }
        rows = server_pareto_report.baseline_rows(payload, "src")
        self.assertEqual(rows[0]["engine"], "vllm")
        self.assertEqual(rows[0]["model"], "a" * 64)
        self.assertEqual(rows[0]["hardware"], ("gpu-0",))

    def test_compare_rows_carry_memory_and_identity(self):
        payload = {
            "prompt_tokens": [32], "max_new_tokens": 32,
            "model": {"path": "m", "sha256": "b" * 64},
            "hardware": {"gpus": [{"uuid": "gpu-0"}]},
            "legs": {"instinct": {"memory": {
                "peak_device_bytes": 120, "max_rss_kb": 20}},
                "llama": {"memory": {
                    "peak_device_bytes": 100, "max_rss_kb": 10}}},
            "burst": {
                "instinct": {"requests": 2, "requests_per_s": 5.0},
                "llama": {"requests": 2, "requests_per_s": 3.0},
            },
        }
        rows = server_pareto_report.compare_rows(payload, "src")
        by_engine = {row["engine"]: row for row in rows}
        self.assertEqual(by_engine["instinct"]["peak_device_bytes"], 120)
        self.assertEqual(by_engine["llama"]["max_rss_kb"], 10)
        self.assertEqual(by_engine["llama"]["model"], "b" * 64)


class ParetoTest(unittest.TestCase):
    def test_dominated_points_are_dropped_from_the_frontier(self):
        rows = [
            {"engine": "a", "protocol": "p", "prompt_tokens": 32,
             "max_new_tokens": 32, "concurrency": 2,
             "requests_per_s": 4.0, "peak_device_bytes": 100},
            {"engine": "b", "protocol": "p", "prompt_tokens": 32,
             "max_new_tokens": 32, "concurrency": 2,
             "requests_per_s": 5.0, "peak_device_bytes": 100},
            {"engine": "c", "protocol": "p", "prompt_tokens": 32,
             "max_new_tokens": 32, "concurrency": 4,
             "requests_per_s": 5.0, "peak_device_bytes": 120},
        ]
        server_pareto_report.mark_pareto(rows)
        self.assertFalse(rows[0]["pareto"])
        self.assertEqual(rows[0]["dominated_by"], [("b", 2)])
        self.assertTrue(rows[1]["pareto"])
        # c spends more memory for the same throughput as b: dominated.
        self.assertFalse(rows[2]["pareto"])
        self.assertEqual(rows[2]["dominated_by"], [("b", 2)])

    def test_protocols_and_workloads_are_separate_groups(self):
        rows = [
            {"engine": "a", "protocol": "p", "prompt_tokens": 32,
             "max_new_tokens": 32, "concurrency": 2,
             "requests_per_s": 4.0, "peak_device_bytes": 100},
            {"engine": "b", "protocol": "q", "prompt_tokens": 32,
             "max_new_tokens": 32, "concurrency": 2,
             "requests_per_s": 9.0, "peak_device_bytes": 90},
        ]
        server_pareto_report.mark_pareto(rows)
        self.assertTrue(all(row["pareto"] for row in rows))


if __name__ == "__main__":
    unittest.main()
