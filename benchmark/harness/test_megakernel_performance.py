#!/usr/bin/env python3
"""CPU-only checks of size coverage, unsupported modes and failed-cell evidence."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import megakernel_performance as perf


class SizeSweepTests(unittest.TestCase):
    def run_sweep(self, *, short=False, failed_batch=None, boundary=True):
        runtime = perf.ROOT / "var/research/model-megakernel/size-harness-tests"
        runtime.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=runtime) as directory:
            root = Path(directory)
            model = root / "model.gguf"
            model.write_bytes(b"fixture")
            case = json.loads(perf.CASE.read_text())
            case["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
            case_path = root / "case.json"
            case_path.write_text(json.dumps(case))
            binary = root / "build/inference/test_cuda_megakernel"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"fixture binary")
            argv = ["runner", "--engine-build", str(root / "build"), "--model", str(model),
                    "--extended-sizes", "--batches", "1,32,64", "--stamp", "test"]
            if short:
                argv += ["--warmup", "1", "--steps", "2", "--repeats", "1"]
            called = []

            def query(command, **kwargs):
                if command[0] == "nvidia-smi":
                    return case["device"]["name"] + ", GPU-test, 14, 0\n"
                return "" if "ls-files" in command else "fixture-commit\n"

            def execute(command, *, env, stdout, **kwargs):
                batch = int(env["INSTINCT_MEGAKERNEL_PERF_BATCH"])
                called.append(batch)
                if batch == failed_batch:
                    stdout.write("FAILED: model logits mismatch\n")
                    return SimpleNamespace(returncode=1)
                if boundary:
                    stdout.write("perf_support,conventional,16\n")
                    if batch > 16:
                        stdout.write(f"perf_unsupported,conventional,{batch},128,16\n")
                modes = perf.MODES if batch <= 16 else perf.MODES[1:]
                for mode in modes:
                    for rep in range(int(env["INSTINCT_MEGAKERNEL_PERF_REPEATS"])):
                        for step in range(int(env["INSTINCT_MEGAKERNEL_PERF_STEPS"])):
                            stdout.write(f"perf,{mode},{batch},128,{rep},{step},100,0,{batch}\n")
                return SimpleNamespace(returncode=0)

            with mock.patch.object(perf, "ROOT", root), mock.patch.object(perf, "CASE", case_path), \
                    mock.patch("sys.argv", argv), mock.patch.object(perf.subprocess, "check_output", side_effect=query), \
                    mock.patch.object(perf.subprocess, "run", side_effect=execute), contextlib.redirect_stdout(io.StringIO()):
                code = perf.main()
            report = json.loads((root / "benchmark/results/model-megakernel-perf/test/results.json").read_text())
            return code, report, called

    def test_failure_does_not_hide_later_large_cell(self):
        code, report, called = self.run_sweep(failed_batch=32)
        self.assertEqual(called, [1, 32, 64])
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "partial")
        self.assertFalse(report["gate_eligible"])
        self.assertEqual([c["status"] for c in report["cells"]], ["passed", "failed", "passed"])
        self.assertFalse(report["cells"][1]["correctness_passed"])
        self.assertNotIn("modes", report["cells"][1])
        large = report["cells"][2]
        self.assertTrue(large["gate_eligible"])
        self.assertEqual(large["conventional"]["status"], "unsupported")
        self.assertEqual([m["mode"] for m in large["modes"]], list(perf.MODES[1:]))
        self.assertEqual(large["modes"][0]["tokens_per_second"], 640)

    def test_short_smoke_is_not_a_steady_state_gate(self):
        code, report, _ = self.run_sweep(short=True)
        self.assertEqual(code, 0)
        self.assertFalse(report["gate_eligible"])
        self.assertTrue(all(not c["gate_eligible"] for c in report["cells"]))

    def test_missing_support_boundary_is_rejected(self):
        code, report, called = self.run_sweep(boundary=False)
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(called, [1])
        self.assertIn("missing explicit conventional support boundary", report["error"])


if __name__ == "__main__":
    unittest.main()
