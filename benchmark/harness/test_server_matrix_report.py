import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_matrix_report  # noqa: E402


def stats(value):
    return bench.median_mad([value])


class MatrixReportTest(unittest.TestCase):
    def write_set(self, directory, status="complete"):
        stamp = "stamp"
        prefix = Path(directory) / f"server_model_{stamp}"
        (Path(directory) / f"server_model_{stamp}.meta.json").write_text(
            json.dumps({"matrix": "server", "status": status, "stamp": stamp,
                        "model": "/models/qwen.gguf", "prefix": str(prefix),
                        "tier": "smoke",
                        "suite": {"id": "serving-matrix", "version": 1,
                                  "tier_digest": "a" * 64,
                                  "file_sha256": "b" * 64},
                        "scenarios": ["generate-stream", "score"]}))
        stream = {
            "schema": "instinct-server-readout.v3", "mode": "generate",
            "stream": True, "code": {"commit": "abcdef1234", "dirty": False},
            "variants": [{
                "cache_tokens": 0, "hit_rate": None,
                "uncached_decode_tokens_per_s": stats(85.0),
                "uncached_prefill_tokens_per_s": stats(268.0),
                "uncached_ttft_ms": stats(76.0),
                "uncached_itl_ms": stats(15.5),
                "burst": {"requests": 2, "requests_per_s": 3.3,
                          "queue_ms": stats(1.0), "itl_ms": stats(15.5),
                          "peak_active": 2},
            }],
        }
        (Path(directory) / f"server_model_{stamp}_generate-stream.json"
         ).write_text(json.dumps(stream))
        score = {
            "schema": "instinct-server-readout.v3", "mode": "score",
            "code": {"commit": "abcdef1234", "dirty": False},
            "variants": [{
                "cache_tokens": 4096, "hit_rate": 0.5,
                "hit_scored_forward_tokens_per_s": stats(125.0),
                "miss_prefill_tokens_per_s": stats(360.0),
                "burst": {"requests": 2, "requests_per_s": 3.2,
                          "queue_ms": stats(150.0),
                          "continuations_per_s": 6.5,
                          "peak_active": 1},
            }],
        }
        (Path(directory) / f"server_model_{stamp}_score.json"
         ).write_text(json.dumps(score))
        return Path(directory) / f"server_model_{stamp}.meta.json"

    def test_rows_carry_tags_and_burst(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = self.write_set(directory)
            meta, rows = server_matrix_report.rows_for_set(manifest)
        self.assertEqual(meta["status"], "complete")
        self.assertEqual([row["scenario"] for row in rows],
                         ["generate-stream", "score"])
        self.assertEqual(rows[0]["set"], "qwen@stamp")
        self.assertEqual(rows[0]["tier"], "smoke")
        self.assertEqual(rows[0]["digest"], "aaaaaaaa")
        self.assertEqual(rows[0]["commit"], "abcdef12")
        stream = rows[0]
        self.assertEqual(stream["rate"], "decode: uncached=85.0")
        self.assertEqual(stream["ttft"], "uncached=76.0")
        self.assertIn("itl=15.5ms", stream["burst"])
        score = rows[1]
        self.assertEqual(score["cache"], 4096)
        self.assertEqual(score["rate"], "scored-fwd: hit=125.0")
        self.assertIn("cont=6.5/s", score["burst"])

    def test_a_stray_artifact_is_ignored(self):
        # The manifest names the set's scenarios; another file in the shared
        # OUT_DIR must not join the table.
        with tempfile.TemporaryDirectory() as directory:
            manifest = self.write_set(directory)
            (Path(directory) / "server_model_stamp_bogus.json").write_text(
                json.dumps({"schema": "other"}))
            _, rows = server_matrix_report.rows_for_set(manifest)
        self.assertEqual(len(rows), 2)

    def test_a_listed_artifact_with_a_bad_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = self.write_set(directory)
            meta = json.loads(manifest.read_text())
            meta["scenarios"].append("bogus")
            manifest.write_text(json.dumps(meta))
            (Path(directory) / "server_model_stamp_bogus.json").write_text(
                json.dumps({"schema": "other"}))
            with self.assertRaises(SystemExit):
                server_matrix_report.rows_for_set(manifest)

    def test_format_has_one_line_per_row(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = self.write_set(directory)
            _, rows = server_matrix_report.rows_for_set(manifest)
        text = server_matrix_report.format_rows(rows)
        lines = text.splitlines()
        self.assertEqual(len(lines), 2 + len(rows))
        self.assertIn("scenario", lines[0])
        self.assertIn("uncached=85.0", text)

    def test_an_empty_table_still_formats(self):
        text = server_matrix_report.format_rows([])
        self.assertEqual(len(text.splitlines()), 2)

    def test_a_non_matrix_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.meta.json"
            path.write_text(json.dumps({"matrix": "other"}))
            with self.assertRaises(SystemExit):
                server_matrix_report.rows_for_set(path)

    def test_a_malformed_matrix_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.meta.json"
            path.write_text(json.dumps({"schema": "server-matrix.v1",
                                        "status": "complete"}))
            with self.assertRaises(bench.BenchError):
                server_matrix_report.rows_for_set(path)

    def test_unreadable_json_is_a_bench_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.meta.json"
            path.write_text("{")
            with self.assertRaises(bench.BenchError):
                server_matrix_report.rows_for_set(path)


if __name__ == "__main__":
    unittest.main()
