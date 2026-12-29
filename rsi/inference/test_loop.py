#!/usr/bin/env python3
"""Stdlib tests for the RSI loop driver."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark" / "harness"))
import bench  # noqa: E402


def make_args(tmp: Path) -> list[str]:
    model = tmp / "model.gguf"
    model.write_bytes(b"gguf")
    engine = tmp / "engine"
    cli = engine / "inference" / "instinct-cli"
    cli.parent.mkdir(parents=True)
    cli.write_bytes(b"cli")
    baseline = tmp / "baseline.json"
    baseline.write_text("{}\n", encoding="utf-8")
    suite = tmp / "suite.json"
    suite.write_text("{}\n", encoding="utf-8")
    return [
        "--model", str(model),
        "--engine-build", str(engine),
        "--suite", str(suite),
        "--baseline", str(baseline),
        "--out", str(tmp / "results"),
    ]


def fake_steps(calls, parity_code=0, run_code=0, record_code=0,
               write_parity=True, write_gate=True, write_handoff=True):
    def fake(command, timeout=None):
        calls.append(command)
        script = Path(command[1]).name
        if script == "bench.py" and command[2] == "parity":
            path = Path(command[command.index("--out") + 1])
            if write_parity:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}\n", encoding="utf-8")
            return SimpleNamespace(returncode=parity_code)
        if script == "bench.py" and command[2] == "run":
            results = Path(command[command.index("--out") + 1])
            handoff = Path(command[command.index("--handoff-out") + 1])
            run_dir = results / f"run-{len(list(results.glob('run-*'))) + 1}"
            if write_gate:
                run_dir.mkdir(parents=True)
                (run_dir / "run.json").write_text("{}\n", encoding="utf-8")
                (run_dir / "gate.json").write_text("{}\n", encoding="utf-8")
            if write_handoff:
                # The real harness owns this shape; validate it so fixture drift
                # from instinct-handoff.v1 fails here, not in a live loop.
                payload = {
                    "schema": "instinct-handoff.v1",
                    # The real id is <stamp>-<commit12>-<hex6>; the schema
                    # requires its length, not its content.
                    "run_id": run_dir.name.ljust(16, "0"),
                    "run_path": str(run_dir / "run.json"),
                    "gate_path": (str(run_dir / "gate.json")
                                  if write_gate else None),
                    "gate_status": "pass" if write_gate else None,
                }
                bench.validate_handoff(payload)
                handoff.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            return SimpleNamespace(returncode=run_code)
        return SimpleNamespace(returncode=record_code)

    return fake


class LoopTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.results = self.tmp / "results"
        self.args = make_args(self.tmp)
        clean = mock.patch.object(loop, "working_tree_clean",
                                  return_value=True)
        clean.start()
        self.addCleanup(clean.stop)

    def run_case(self, extra=(), **fake_kwargs):
        calls = []
        with mock.patch.object(loop.subprocess, "run",
                               side_effect=fake_steps(calls, **fake_kwargs)):
            code = loop.main(self.args + list(extra))
        return code, calls

    def test_full_loop_runs_all_steps(self):
        code, calls = self.run_case()
        self.assertEqual(code, 0)
        self.assertEqual([Path(call[1]).name for call in calls],
                         ["bench.py", "bench.py", "record_run.py"])
        self.assertEqual(calls[0][2], "parity")
        self.assertEqual(calls[1][2], "run")
        self.assertTrue(str(calls[0][calls[0].index("--out") + 1]).startswith(
            str(self.results / "parity-")))
        self.assertNotIn("--bench-build", calls[0])
        record = calls[2]
        self.assertIn(str(self.results / "run-1" / "run.json"), record)
        self.assertIn(str(self.results / "run-1" / "gate.json"), record)

    def test_bench_build_is_forwarded_when_given(self):
        code, calls = self.run_case(["--bench-build", str(self.tmp / "bench")])
        self.assertEqual(code, 0)
        self.assertIn("--bench-build", calls[0])
        self.assertIn(str(self.tmp / "bench"), calls[0])

    def test_parity_failure_without_artifact_stops(self):
        code, calls = self.run_case(parity_code=1, write_parity=False)
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 1)

    def test_parity_failure_with_artifact_is_stored(self):
        code, calls = self.run_case(parity_code=1, run_code=1)
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 3)
        self.assertIn("--parity", calls[2])

    def test_gate_failure_still_records(self):
        code, calls = self.run_case(run_code=1)
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 3)

    def test_missing_handoff_stops_without_recording(self):
        calls = []
        with mock.patch.object(loop.subprocess, "run",
                               side_effect=fake_steps(calls,
                                                      write_handoff=False)):
            code = loop.main(self.args)
        self.assertEqual(code, 1)
        self.assertEqual([Path(call[1]).name for call in calls],
                         ["bench.py", "bench.py"])

    def test_missing_gate_does_not_record(self):
        code, calls = self.run_case(run_code=4, write_gate=False)
        self.assertEqual(code, 4)
        self.assertEqual(len(calls), 2)

    def test_store_failure_keeps_gate_verdict(self):
        code, _ = self.run_case(run_code=1, record_code=4)
        self.assertEqual(code, 1)
        code, _ = self.run_case(run_code=0, record_code=4)
        self.assertEqual(code, 4)

    def test_skip_parity(self):
        code, calls = self.run_case(["--skip-parity"])
        self.assertEqual(code, 0)
        self.assertEqual([call[2] if Path(call[1]).name == "bench.py"
                          else "record" for call in calls],
                         ["run", "record"])
        self.assertNotIn("--parity", calls[-1])

    def test_existing_parity_is_reused(self):
        parity = self.tmp / "parity.json"
        parity.write_text("{}\n", encoding="utf-8")
        code, calls = self.run_case(["--parity", str(parity)])
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)
        self.assertIn(str(parity), calls[-1])

    def test_baseline_is_required(self):
        with mock.patch.object(loop.subprocess, "run",
                               side_effect=AssertionError("must not run")):
            with self.assertRaises(SystemExit) as caught:
                loop.main([a for a in self.args
                           if a not in ("--baseline", str(self.tmp / "baseline.json"))])
        self.assertEqual(caught.exception.code, 2)

    def test_suite_is_required(self):
        with mock.patch.object(loop.subprocess, "run",
                               side_effect=AssertionError("must not run")):
            with self.assertRaises(SystemExit) as caught:
                loop.main([a for a in self.args
                           if a not in ("--suite", str(self.tmp / "suite.json"))])
        self.assertEqual(caught.exception.code, 2)

    def test_suite_is_forwarded_to_parity_and_run_only(self):
        code, calls = self.run_case()
        self.assertEqual(code, 0)
        self.assertIn("--suite", calls[0])
        self.assertIn(str(self.tmp / "suite.json"), calls[0])
        self.assertIn("--suite", calls[1])
        self.assertIn(str(self.tmp / "suite.json"), calls[1])
        self.assertNotIn("--suite", calls[2])

    def test_dirty_tree_stops_before_parity(self):
        with mock.patch.object(loop, "working_tree_clean",
                               return_value=False):
            code, calls = self.run_case()
        self.assertEqual(code, 4)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
