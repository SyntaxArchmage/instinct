#!/usr/bin/env python3
"""Stdlib tests for the RSI eval-result store."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_run  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark" / "harness"))
import bench  # noqa: E402


def write(path: Path, value) -> str:
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    return path.read_text(encoding="utf-8")


def make_run(tmp: Path, *, run_id="run-1") -> tuple[Path, Path, Path]:
    manifest = tmp / "manifest.json"
    manifest.write_text('{"schema_version":"run-manifest.v1"}\n', encoding="utf-8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    run = tmp / "run.json"
    write(run, {
        "schema": "readout-run.v1",
        "run_id": run_id,
        "created_at": "2026-10-30T00:00:00Z",
        "manifest_sha256": digest,
        "producer": {"name": "bench.py", "version": "1"},
        "status": "ok",
        "code": {"commit": "a" * 40, "dirty": False, "diff_sha256": None},
        "suite": {"id": "suite", "version": 1, "tier": "standard",
                  "sha256": "b" * 64, "file_sha256": "9" * 64,
                  "parity_sha256": "8" * 64},
        "model": {"path": "model.gguf", "sha256": "c" * 64, "bytes": 1},
        "backend": "cuda",
        "measurement": {"kind": "cold-process", "reps": 3, "warmup": 0,
                        "prefill_chunk": 128},
        "build": {"cli_path": "cli", "cli_sha256": "e" * 64,
                  "build_commit": "a" * 40, "build_dirty": False,
                  "cmake_build_type": "Release", "cuda_arch": "90",
                  "compiler": "c++"},
        "hardware": {"cpu": "cpu", "os": "linux",
                     "cuda_visible_devices": "1", "gpus": []},
        "purpose": "measure",
        "gpu_preflight": {"status": "clear", "processes": []},
        "case_ids": ["ctx-1024"],
        "cases_expected": ["ctx-1024"],
        "cases": {},
        "errors": [],
    })
    gate = tmp / "gate.json"
    write(gate, {
        "schema": "readout-gate.v1",
        "run_id": run_id,
        "baseline_id": "baseline-1",
        "status": "pass",
        "score": 1.03,
        "promotable": True,
        "parity": "ok",
        "regressions": [],
        "missing_required": [],
        "checks": [],
    })
    parity = tmp / "parity.json"
    write(parity, {
        "schema": "readout-parity.v1",
        "created_at": "2026-10-30T00:00:00Z",
        "status": "ok",
        "suite": {"id": "suite", "version": 1, "file_sha256": "9" * 64,
                  "parity_sha256": "8" * 64},
        "model_sha256": "c" * 64,
        "backend": "cuda",
        "code": {"commit": "a" * 40, "dirty": False, "diff_sha256": None},
        "build": {"cli_path": "cli", "cli_sha256": "e" * 64,
                  "build_commit": "a" * 40, "build_dirty": False,
                  "cmake_build_type": "Release", "cuda_arch": "90",
                  "compiler": "c++"},
        "bench_build": "build",
        "entries": [],
    })
    return run, gate, parity


def make_baseline() -> dict:
    return {
        "schema": "readout-baseline.v1",
        "baseline_id": "baseline-1",
        "created_at": "2026-10-30T00:00:00Z",
        "updated_at": "2026-10-30T00:00:00Z",
        "producer": {"name": "bench.py", "version": "1"},
        "suite": {"id": "suite", "version": 1},
        "model_sha256": "c" * 64,
        "backend": "cuda",
        "measurement": {"kind": "cold-process", "reps": 3, "warmup": 0,
                        "prefill_chunk": 128},
        "build": {"cli_path": "cli", "cli_sha256": "e" * 64,
                  "build_commit": "a" * 40, "build_dirty": False,
                  "cmake_build_type": "Release", "cuda_arch": "90",
                  "compiler": "c++"},
        "hardware": {"cpu": "cpu", "os": "linux",
                     "cuda_visible_devices": "1", "gpus": []},
        "tiers": {},
    }


class RecordTest(unittest.TestCase):
    def test_promote_and_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, parity = make_run(tmp)
            out = record_run.record(run, gate, parity, None, tmp / "runs")
            result = json.loads(out.read_text())
            self.assertEqual(result["decision"]["value"], "promote")
            self.assertEqual(result["gate"]["promotable"], True)
            self.assertEqual(result["baseline_id"], "baseline-1")
            self.assertTrue((out.parent / "manifest.json").is_file())
            self.assertTrue((out.parent / "run.json").is_file())
            self.assertTrue((out.parent / "gate.json").is_file())
            self.assertTrue((out.parent / "parity.json").is_file())
            self.assertIsNotNone(result["artifacts"]["parity_sha256"])
            schema = bench.read_json(
                bench.ROOT / "contract" / "schema" / "eval-result.v1.json")
            errors = []
            bench._validate(result, schema, "eval-result", errors)
            self.assertEqual(errors, [])

    def test_pass_without_parity_holds(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, _ = make_run(tmp)
            value = json.loads(gate.read_text())
            value.update({"promotable": False, "parity": "missing"})
            write(gate, value)
            out = record_run.record(run, gate, None, None, tmp / "runs")
            result = json.loads(out.read_text())
            self.assertEqual(result["decision"]["value"], "hold")
            self.assertIn("parity: missing", result["decision"]["reasons"])

    def test_regression_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, parity = make_run(tmp)
            value = json.loads(gate.read_text())
            value.update({"status": "regressed", "promotable": False,
                          "regressions": ["ctx-1024/decode_tokens_per_s"]})
            write(gate, value)
            out = record_run.record(run, gate, parity, None, tmp / "runs")
            result = json.loads(out.read_text())
            self.assertEqual(result["decision"]["value"], "reject")
            self.assertIn("regression: ctx-1024/decode_tokens_per_s",
                          result["decision"]["reasons"])

    def test_run_gate_mismatch_is_stale(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, _ = make_run(tmp)
            value = json.loads(gate.read_text())
            value["run_id"] = "other"
            write(gate, value)
            with self.assertRaises(record_run.RecordError) as caught:
                record_run.record(run, gate, None, None, tmp / "runs")
            self.assertEqual(caught.exception.code, record_run.EXIT_STALE)

    def test_manifest_hash_mismatch_is_stale(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, _ = make_run(tmp)
            (tmp / "manifest.json").write_text("changed\n", encoding="utf-8")
            with self.assertRaises(record_run.RecordError) as caught:
                record_run.record(run, gate, None, None, tmp / "runs")
            self.assertEqual(caught.exception.code, record_run.EXIT_STALE)


    def test_dirty_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, parity = make_run(tmp)
            value = json.loads(run.read_text())
            value["code"]["dirty"] = True
            write(run, value)
            with self.assertRaises(record_run.RecordError) as caught:
                record_run.record(run, gate, parity, None, tmp / "runs")
            self.assertEqual(caught.exception.code, record_run.EXIT_STALE)

    def test_parity_artifact_required_when_gate_ok(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, _ = make_run(tmp)
            with self.assertRaises(record_run.RecordError) as caught:
                record_run.record(run, gate, None, None, tmp / "runs")
            self.assertEqual(caught.exception.code, record_run.EXIT_STALE)

    def test_parity_hash_mismatch_is_stale(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, parity = make_run(tmp)
            value = json.loads(gate.read_text())
            value["parity_artifact_sha256"] = "0" * 64
            write(gate, value)
            with self.assertRaises(record_run.RecordError) as caught:
                record_run.record(run, gate, parity, None, tmp / "runs")
            self.assertEqual(caught.exception.code, record_run.EXIT_STALE)

    def test_embedded_server_artifact_is_typed(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, parity = make_run(tmp)
            value = json.loads(parity.read_text())
            value["entries"] = [{"id": "server-64", "kind": "server",
                                 "status": "pass", "log": "log",
                                 "artifact": {"schema": "instinct-server-parity.v18",
                                              "status": "pass"}}]
            write(parity, value)
            with self.assertRaises(record_run.RecordError) as caught:
                record_run.record(run, gate, parity, None, tmp / "runs")
            self.assertEqual(caught.exception.code, record_run.EXIT_STALE)
            self.assertIn("instinct-server-parity",
                          str(caught.exception))

    def test_embedded_artifact_status_must_match_the_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, parity = make_run(tmp)
            value = json.loads(parity.read_text())
            value["entries"] = [{"id": "server-64", "kind": "server",
                                 "status": "fail", "log": "log",
                                 "artifact": {"status": "pass"}}]
            write(parity, value)
            # A minimal artifact passes the shape check only with the contract
            # satisfied, so the status agreement is what this asserts.
            with self.assertRaises(record_run.RecordError) as caught:
                record_run.record(run, gate, parity, None, tmp / "runs")
            self.assertEqual(caught.exception.code, record_run.EXIT_STALE)

    def test_overwrite_requires_force_and_baseline_is_stored(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            run, gate, parity = make_run(tmp)
            baseline = tmp / "baseline.json"
            write(baseline, make_baseline())
            root = tmp / "runs"
            out = record_run.record(run, gate, parity, baseline, root)
            self.assertIsNotNone(json.loads(out.read_text())["artifacts"][
                "baseline_sha256"])
            self.assertTrue((out.parent / "baseline.json").is_file())
            with self.assertRaises(record_run.RecordError):
                record_run.record(run, gate, parity, baseline, root)
            record_run.record(run, gate, parity, baseline, root, force=True)


if __name__ == "__main__":
    unittest.main()
