import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_matrix  # noqa: E402
import server_suite  # noqa: E402


def suite_dict():
    return {
        "schema": "server-suite.v1",
        "id": "test-serving",
        "version": 1,
        "default_tier": "smoke",
        "scenarios": {
            "speculative": {"mode": "generate", "stream": False, "n": 1,
                            "speculative": True, "burst_concurrency": 0},
            "generate-json": {"mode": "generate", "stream": False, "n": 1,
                              "speculative": False, "burst_concurrency": 2},
            "generate-stream": {"mode": "generate", "stream": True, "n": 1,
                                "speculative": False, "burst_concurrency": 2},
            "group": {"mode": "generate", "stream": False, "n": 2,
                      "speculative": False, "burst_concurrency": 2},
            "score": {"mode": "score", "continuations": 2,
                      "continuation_tokens": 16, "burst_concurrency": 2},
        },
        "tiers": {
            "smoke": {
                "workload": {"prompt_tokens": 64, "max_new_tokens": 4,
                             "requests": 2, "cache_budgets": [0],
                             "cache_entries": [8], "max_concurrency": 2,
                             "max_queued": 16, "prefill_chunk": 4,
                             "pattern": "alternate"},
                "scenarios": ["speculative", "generate-json", "score"],
            },
        },
    }


class SuiteFile:
    def __init__(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "server-suite.v1.json"

    def write(self, payload):
        self.path.write_text(json.dumps(payload))
        return self.path

    def cleanup(self):
        self.directory.cleanup()


class SuiteValidationTest(unittest.TestCase):
    def setUp(self):
        self.suite = SuiteFile()
        self.addCleanup(self.suite.cleanup)

    def load(self, mutate):
        payload = suite_dict()
        mutate(payload)
        return server_suite.load_suite(self.suite.write(payload))

    def test_the_fixture_and_shipped_suite_load(self):
        server_suite.load_suite(self.suite.write(suite_dict()))
        shipped = server_suite.load_suite(server_matrix.DEFAULT_SUITE)
        self.assertEqual(shipped.id, "serving-matrix")
        self.assertEqual(shipped.default_tier, "smoke")

    def test_unknown_scenario_key_is_rejected_by_the_schema(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["scenarios"]["generate-json"].update(
                {"temperature": 1}))

    def test_empty_tiers_are_rejected_by_the_schema(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s.update({"tiers": {}}))

    def test_a_tier_cannot_repeat_a_scenario(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["tiers"]["smoke"]["scenarios"].append(
                "score"))

    def test_duplicate_keys_are_rejected(self):
        payload = json.dumps(suite_dict())
        self.suite.path.write_text(
            payload.replace('"id": "test-serving"',
                            '"id": "test-serving", "id": "twice"'))
        with self.assertRaises(Exception):
            server_suite.load_suite(self.suite.path)

    def test_generate_needs_its_explicit_shape(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["scenarios"]["generate-json"].pop("stream"))

    def test_score_has_no_stream_field(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["scenarios"]["score"].update(
                {"stream": True}))

    def test_score_needs_continuation_knobs(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["scenarios"]["score"].pop("continuations"))

    def test_speculative_cannot_drive_a_burst(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["scenarios"]["speculative"].update(
                {"burst_concurrency": 2}))

    def test_stream_cannot_use_a_group(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["scenarios"]["generate-stream"].update(
                {"n": 2}))

    def test_speculative_needs_two_tokens(self):
        def mutate(s):
            s["tiers"]["smoke"]["workload"]["max_new_tokens"] = 1
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_a_burst_must_fit_the_queue(self):
        def mutate(s):
            s["tiers"]["smoke"]["workload"]["max_queued"] = 1
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_a_tier_must_name_known_scenarios(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["tiers"]["smoke"]["scenarios"].append(
                "bogus"))

    def test_pattern_knobs_are_pattern_specific(self):
        def mutate(s):
            s["tiers"]["smoke"]["workload"]["hot_prompts"] = 2
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_the_default_tier_must_exist(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s.update({"default_tier": "long"}))

    def test_recipe_digest_tracks_the_recipe(self):
        suite = self.load(lambda s: None)
        first = server_suite.recipe_digest(suite, "smoke")
        self.assertEqual(first, server_suite.recipe_digest(suite, "smoke"))
        suite = self.load(lambda s: s["tiers"]["smoke"]["workload"].update(
            {"prompt_tokens": 65}))
        self.assertNotEqual(first, server_suite.recipe_digest(suite, "smoke"))


class RequestShapeTest(unittest.TestCase):
    def errors(self, **overrides):
        values = dict(mode="generate", stream=False, n=1, speculative=False,
                      continuations=None, continuation_tokens=None,
                      max_new_tokens=4, burst_concurrency=0)
        values.update(overrides)
        return server_suite.request_shape_errors(**values)

    def test_a_plain_generate_request_is_valid(self):
        self.assertEqual(self.errors(), [])

    def test_speculative_needs_two_tokens_and_no_burst(self):
        self.assertTrue(self.errors(speculative=True, max_new_tokens=1))
        self.assertTrue(self.errors(speculative=True, burst_concurrency=2))

    def test_stream_and_group_are_exclusive(self):
        self.assertTrue(self.errors(stream=True, n=2))

    def test_score_has_no_stream_group_or_drafting(self):
        self.assertTrue(self.errors(mode="score", stream=True))
        self.assertTrue(self.errors(mode="score", n=2))
        self.assertTrue(self.errors(mode="score", speculative=True))


class ScenarioArgvTest(unittest.TestCase):
    def setUp(self):
        self.suite = SuiteFile()
        self.addCleanup(self.suite.cleanup)
        self.loaded = server_suite.load_suite(self.suite.write(suite_dict()))
        self.run = server_matrix.Run(
            model=Path("/m/model.gguf"), server=None, python="python3",
            stamp="t", prefix=Path("/out/server_model_t"))

    def argv(self, scenario):
        return server_matrix.scenario_argv(
            self.loaded.scenarios[scenario],
            self.loaded.tiers["smoke"].workload, "d" * 64,
            Path("/out/provenance.json"), self.run, Path("/out/x.json"))

    def test_the_recipe_knobs_ride_on_every_invocation(self):
        argv = self.argv("generate-stream")
        self.assertIn("--prefill-chunk", argv)
        self.assertIn("--pattern", argv)
        self.assertIn("--cache-entries", argv)
        self.assertIn("--max-queued", argv)
        self.assertIn("--provenance", argv)
        self.assertIn("--spec-digest", argv)
        self.assertIn("--stream", argv)
        self.assertIn("--concurrency", argv)

    def test_score_carries_continuation_knobs_only(self):
        argv = self.argv("score")
        self.assertIn("--mode", argv)
        self.assertIn("--continuations", argv)
        self.assertNotIn("--max-new-tokens", argv)
        self.assertNotIn("--stream", argv)

    def test_speculative_has_no_burst_flag(self):
        argv = self.argv("speculative")
        self.assertIn("--speculative", argv)
        self.assertNotIn("--concurrency", argv)


class Recorder:
    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    def __call__(self, argv, check):
        self.calls.append(argv)
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            raise subprocess.CalledProcessError(7, argv)
        return subprocess.CompletedProcess(argv, 0)


def fake_provenance(run):
    return {"code": {"commit": "c" * 40, "dirty": False, "diff_sha256": None},
            "hardware": {"cpu": "cpu", "gpus": []},
            "build": {"build_commit": "b" * 40, "build_dirty": False}}


class MatrixRunTest(unittest.TestCase):
    def run_matrix(self, execute):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        suite = Path(directory.name) / "server-suite.json"
        suite.write_text(json.dumps(suite_dict()))
        out = Path(directory.name) / "out"
        code = server_matrix.main([
            "--model", str(Path(directory.name) / "model.gguf"),
            "--suite", str(suite), "--tier", "smoke",
            "--out-dir", str(out), "--stamp", "t1",
        ], execute=execute, collect=fake_provenance)
        meta = json.loads((out / "server_model_t1.meta.json").read_text())
        return code, meta, suite, out

    def test_a_tier_runs_its_scenarios_and_marks_complete(self):
        recorder = Recorder()
        code, meta, suite, out = self.run_matrix(recorder)
        self.assertEqual(code, 0)
        self.assertEqual(len(recorder.calls), 3)
        self.assertEqual(meta["schema"], "server-matrix.v1")
        self.assertEqual(meta["status"], "complete")
        self.assertEqual(meta["tier"], "smoke")
        self.assertEqual(meta["scenarios"],
                         ["speculative", "generate-json", "score"])
        self.assertEqual(len(meta["suite"]["tier_digest"]), 64)
        self.assertEqual(len(meta["suite"]["file_sha256"]), 64)
        self.assertEqual(set(meta["scenario_digests"]),
                         {"speculative", "generate-json", "score"})
        self.assertEqual(meta["workload"]["prompt_tokens"], 64)
        self.assertEqual(meta["code"]["commit"], "c" * 40)
        first = recorder.calls[0]
        self.assertTrue(
            first[first.index("--model") + 1].endswith("model.gguf"))
        self.assertTrue(first[-1].startswith(str(out)))

    def test_a_failing_scenario_marks_the_set_failed(self):
        recorder = Recorder(fail_on=2)
        code, meta, _, _ = self.run_matrix(recorder)
        self.assertEqual(code, 7)
        self.assertEqual(meta["status"], "failed")
        self.assertEqual(meta["scenarios"], ["speculative", "generate-json"])

    def test_list_needs_no_model_and_marks_the_default_tier(self):
        with tempfile.TemporaryDirectory() as directory:
            suite = Path(directory) / "server-suite.json"
            suite.write_text(json.dumps(suite_dict()))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = server_matrix.main(["--suite", str(suite), "--list"])
        self.assertEqual(code, 0)
        self.assertIn("smoke (default): speculative, generate-json, score",
                      output.getvalue())


if __name__ == "__main__":
    unittest.main()
