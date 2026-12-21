"""Unit tests for the serving-batch README block written by server_matrix."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_matrix  # noqa: E402


def _summary(value: float, n: int = 2) -> dict:
    return {"median": value, "mad": 0.0, "n": n}


def _readout(requests: int, req_s: float) -> dict:
    burst = {
        "requests": requests,
        "requests_per_s": req_s,
        "wall_s": _summary(0.5, requests),
        "queue_ms": _summary(12.5, requests),
        "peak_active": requests,
    }
    return {"variants": [{
        "burst": burst,
        "uncached_decode_tokens_per_s": _summary(95.0),
        "uncached_prefill_tokens_per_s": _summary(1120.0),
        "peak_device_bytes": 17 * (1 << 30),
        "max_rss_kb": 2 * 1024 * 1024,
    }]}


class ScenarioRowTest(unittest.TestCase):
    def test_reads_burst_and_summary_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "burst-4.json"
            path.write_text(json.dumps(_readout(4, 6.74)))
            row = server_matrix.scenario_row(path)
        self.assertEqual(row["concurrency"], 4)
        self.assertAlmostEqual(row["requests_per_s"], 6.74)
        self.assertAlmostEqual(row["decode_tokens_per_s"], 95.0)
        self.assertAlmostEqual(row["prefill_tokens_per_s"], 1120.0)
        self.assertEqual(row["peak_active"], 4)
        self.assertEqual(row["peak_device_bytes"], 17 * (1 << 30))
        self.assertEqual(row["max_rss_kb"], 2 * 1024 * 1024)

    def test_non_burst_or_incomplete_readout_is_skipped(self):
        for variant in ({"wall_s": _summary(0.1)},
                        {"burst": {}, "uncached_decode_tokens_per_s":
                         _summary(1.0)}):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "readout.json"
                path.write_text(json.dumps({"variants": [variant]}))
                self.assertIsNone(server_matrix.scenario_row(path))


class UpdateReadmeTest(unittest.TestCase):
    def test_block_is_sorted_and_carries_tier_and_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            readme = directory / "README.md"
            readme.write_text(
                f"before\n{server_matrix.README_BEGIN}\nold\n"
                f"{server_matrix.README_END}\nafter\n")
            prefix = directory / "server_model_s"
            for name, width, req_s in (("burst-2", 2, 4.21),
                                       ("burst-8", 8, 8.29)):
                (directory / f"server_model_s_{name}.json").write_text(
                    json.dumps(_readout(width, req_s)))
            run = server_matrix.Run(
                model=directory / "model.gguf", server=None,
                python="python3", stamp="s", prefix=prefix)
            server_matrix.update_readme(
                readme, run, ["burst-8", "burst-2"], "a" * 40, "batch", 16)
            text = readme.read_text()
        self.assertTrue(text.startswith("before\n"))
        self.assertTrue(text.endswith("\nafter\n"))
        self.assertNotIn("old", text)
        self.assertIn("tier `batch`", text)
        self.assertIn("batch limit `16`", text)
        rows = [line for line in text.splitlines()
                if line.startswith("| 2 |") or line.startswith("| 8 |")]
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0].startswith("| 2 |"))
        self.assertTrue(rows[1].startswith("| 8 |"))


if __name__ == "__main__":
    unittest.main()
