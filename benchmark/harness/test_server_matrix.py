import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_bench  # noqa: E402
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
            "mixed-burst": {"mode": "mixed", "sequence": "weighted",
                            "burst_concurrency": 2, "cache_tokens": 0,
                            "classes": [
                                {"name": "generate", "kind": "generate",
                                 "share": 1, "stream": True,
                                 "prompt_start": 220000},
                                {"name": "score", "kind": "score", "share": 1,
                                 "continuations": 2,
                                 "continuation_tokens": 16,
                                 "prompt_start": 230000},
                            ]},
        },
        "tiers": {
            "smoke": {
                "workload": {"prompt_tokens": 64, "max_new_tokens": 4,
                             "requests": 2, "cache_budgets": [0],
                             "cache_entries": [8], "max_concurrency": 2,
                             "max_queued": 16, "prefill_chunk": 4,
                             "pattern": "alternate"},
                "scenarios": ["speculative", "generate-json", "score", "mixed-burst"],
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

    def test_shipped_deep_tier_measures_deep_decode(self):
        # The batch tier's 32-token bursts stay below the split pair gate;
        # this tier is the c=2/4/8 readout that crosses it.
        shipped = server_suite.load_suite(server_matrix.DEFAULT_SUITE)
        deep = shipped.tiers["deep"]
        self.assertEqual(deep.scenarios,
                         ("generate-burst-2", "generate-burst-4",
                          "generate-burst-8"))
        self.assertEqual(deep.workload.prompt_tokens, 1024)
        self.assertEqual(deep.workload.max_new_tokens, 32)

    def test_shipped_batch_sweep_covers_wider_batches(self):
        # The fixed batch tier stops at c=8, which is too small for the wider
        # serving study; batch-sweep names the candidate rungs up to the
        # server's max_concurrency option so --probe-max-batch can select the
        # range the device and model actually serve.
        shipped = server_suite.load_suite(server_matrix.DEFAULT_SUITE)
        sweep = shipped.tiers["batch-sweep"]
        self.assertEqual(
            sweep.scenarios,
            tuple(f"generate-burst-{width}"
                  for width in (2, 4, 8, 16, 32, 64)))
        self.assertEqual(sweep.workload.prompt_tokens, 32)
        self.assertEqual(sweep.workload.max_new_tokens, 32)
        self.assertEqual(sweep.workload.max_concurrency, 64)
        self.assertEqual(sweep.workload.max_queued, 64)
        self.assertEqual(sweep.workload.cache_budgets, (0,))

    def test_shipped_deep_8k_tier_measures_the_deployed_split_cell(self):
        # Same c=2/4/8 recipe as deep, one rung deeper: decoding starts at
        # 8193 keys, so burst-8 runs the 64-split rung (24 heads x 64 splits
        # x 8 sequences = 12288 single-head warps). Its burst prompts start
        # below the default range because eight 8193-token prompts do not fit
        # above BURST_PROMPT_START inside the 27B vocabulary.
        shipped = server_suite.load_suite(server_matrix.DEFAULT_SUITE)
        deep = shipped.tiers["deep"]
        deep_8k = shipped.tiers["deep-8k"]
        self.assertEqual(deep_8k.scenarios, deep.scenarios)
        self.assertEqual(deep_8k.workload.prompt_tokens, 8192)
        self.assertEqual(deep_8k.workload.max_new_tokens, 32)
        self.assertEqual(deep_8k.workload.max_concurrency, 8)
        self.assertEqual(deep_8k.workload.cache_budgets, (0,))
        self.assertEqual(deep_8k.workload.burst_prompt_start, 180000)
        self.assertEqual(
            [name for name, tier in shipped.tiers.items()
             if tier.workload.burst_prompt_start is not None], ["deep-8k"])

    def test_a_burst_range_needs_a_scenario_that_runs_a_burst(self):
        # Nothing would consume the knob on a tier whose scenarios run no
        # concurrent leg, so the catalog refuses it instead of recording a
        # range the artifact never used.
        with self.assertRaises(Exception):
            self.load(lambda s: (
                s["tiers"]["smoke"].update({"scenarios": ["speculative"]}),
                s["tiers"]["smoke"]["workload"].update(
                    {"burst_prompt_start": 180000})))
        with self.assertRaises(Exception):
            self.load(lambda s: s["tiers"]["smoke"]["workload"].update(
                {"burst_prompt_start": "180000"}))

    def test_an_unset_burst_range_stays_out_of_the_recipe(self):
        # consumed_workload is built with asdict, so an unset knob must be
        # dropped: a null in the payload would move the recipe digest of every
        # tier that never names a range (all four that ship today).
        suite = server_suite.load_suite(self.suite.write(suite_dict()))
        workload = suite.tiers["smoke"].workload
        scenario = suite.scenarios["generate-json"]
        self.assertNotIn("burst_prompt_start",
                         server_suite.consumed_workload(scenario, workload))
        named = self.load(lambda s: s["tiers"]["smoke"]["workload"].update(
            {"burst_prompt_start": 180000}))
        consumed = server_suite.consumed_workload(
            named.scenarios["generate-json"], named.tiers["smoke"].workload)
        self.assertEqual(consumed["burst_prompt_start"], 180000)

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
        def mutate(s):
            s["scenarios"]["generate-json"].update(
                {"stream": True, "n": 2})
        with self.assertRaises(Exception):
            self.load(mutate)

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

    def test_mixed_classes_need_disjoint_prompt_ranges(self):
        def mutate(s):
            s["scenarios"]["mixed-burst"]["classes"][1]["prompt_start"] = 220001
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_mixed_needs_two_classes(self):
        def mutate(s):
            s["scenarios"]["mixed-burst"]["classes"].pop()
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_mixed_class_names_are_unique(self):
        def mutate(s):
            s["scenarios"]["mixed-burst"]["classes"][1]["name"] = "generate"
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_mixed_cache_must_stay_disabled(self):
        def mutate(s):
            s["scenarios"]["mixed-burst"]["cache_tokens"] = 32768
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_a_generate_class_has_no_score_shape(self):
        def mutate(s):
            s["scenarios"]["mixed-burst"]["classes"][0]["continuations"] = 2
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_a_score_class_needs_its_continuation_shape(self):
        def mutate(s):
            s["scenarios"]["mixed-burst"]["classes"][1].pop("continuations")
        with self.assertRaises(Exception):
            self.load(mutate)

    def test_mixed_sequence_is_weighted_only(self):
        with self.assertRaises(Exception):
            self.load(lambda s: s["scenarios"]["mixed-burst"].update(
                {"sequence": "alternate"}))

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

    def test_a_mixed_digest_ignores_knobs_it_does_not_run(self):
        before = self.load(lambda s: None)
        after = self.load(lambda s: s["tiers"]["smoke"]["workload"].update(
            {"requests": 9, "cache_budgets": [32768], "pattern": "repeat"}))
        self.assertEqual(
            server_suite.scenario_digest(before, "smoke", "mixed-burst"),
            server_suite.scenario_digest(after, "smoke", "mixed-burst"))
        # The sequential leg does consume them, so its digest must move.
        self.assertNotEqual(
            server_suite.scenario_digest(before, "smoke", "generate-json"),
            server_suite.scenario_digest(after, "smoke", "generate-json"))

    def test_dispatch_order_is_weighted_and_deterministic(self):
        equal = (server_suite.GenerateClass("g", 1, False, 1),
                 server_suite.ScoreClass("s", 1, 1, 2, 3))
        self.assertEqual(server_suite.dispatch_order(equal, 4),
                         ("g", "s", "g", "s"))
        weighted = (server_suite.GenerateClass("g", 2, False, 1),
                    server_suite.ScoreClass("s", 1, 1, 2, 3))
        self.assertEqual(server_suite.dispatch_order(weighted, 4),
                         ("g", "s", "g", "g"))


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
            scenario, "d" * 64, Path("/out/provenance.json"), self.run,
            Path("/out/x.json"), Path("/suite.json"), "smoke")

    def test_the_catalog_reference_carries_no_measurement_knobs(self):
        argv = self.argv("generate-stream")
        for flag in ("--suite", "--tier", "--scenario", "--spec-digest",
                     "--provenance", "--out"):
            self.assertIn(flag, argv)
        for flag in ("--mode", "--stream", "--concurrency", "--pattern",
                     "--cache-budgets", "--prompt-tokens"):
            self.assertNotIn(flag, argv)

    def test_every_scenario_is_named_verbatim(self):
        for name in ("speculative", "generate-stream", "score",
                     "mixed-burst"):
            argv = self.argv(name)
            self.assertEqual(argv[argv.index("--scenario") + 1], name)

    def test_the_digest_is_attested_not_recomputed_silently(self):
        argv = self.argv("generate-stream")
        self.assertEqual(argv[argv.index("--spec-digest") + 1], "d" * 64)


class ErrorParser:
    def error(self, message):
        raise SystemExit(message)


class SuiteResolutionTest(unittest.TestCase):
    def setUp(self):
        self.suite = SuiteFile()
        self.addCleanup(self.suite.cleanup)
        self.path = self.suite.write(suite_dict())
        self.loaded = server_suite.load_suite(self.path)

    def test_a_generate_scenario_resolves_the_workload(self):
        resolution = server_bench.resolve_scenario(
            self.loaded, "smoke", "generate-json")
        self.assertEqual(resolution["mode"], "generate")
        self.assertEqual(resolution["prompt_tokens"], 64)
        self.assertEqual(resolution["cache_budgets"], [0])
        self.assertEqual(resolution["concurrency"], 2)
        self.assertIsNone(resolution["cache_tokens"])
        self.assertIsNone(resolution["continuations"])

    def test_a_tier_that_names_a_burst_range_resolves_it(self):
        # The tier's own value overrides the parser default; a tier that names
        # none keeps it, so it resolves the namespace it did before the knob.
        payload = suite_dict()
        payload["tiers"]["smoke"]["workload"]["burst_prompt_start"] = 180000
        named = server_suite.load_suite(self.suite.write(payload))
        resolved = server_bench.resolve_scenario(named, "smoke",
                                                 "generate-json")
        self.assertEqual(resolved["burst_prompt_start"], 180000)
        self.assertNotIn(
            "burst_prompt_start",
            server_bench.resolve_scenario(self.loaded, "smoke",
                                          "generate-json"))

    def test_a_mixed_scenario_resolves_classes_and_cache_policy(self):
        resolution = server_bench.resolve_scenario(
            self.loaded, "smoke", "mixed-burst")
        self.assertEqual(resolution["mode"], "mixed")
        self.assertEqual(resolution["cache_tokens"], 0)
        self.assertEqual(resolution["concurrency"], 2)
        self.assertEqual(
            [cls.name for cls in resolution["mix_classes"]],
            ["generate", "score"])
        # Continuations belong to the score class, not the run.
        self.assertNotIn("continuations", resolution)

    def test_apply_suite_writes_the_resolved_namespace(self):
        args = SimpleNamespace(scenario="score", suite=self.path, tier=None,
                               spec_digest=None)
        server_bench.apply_suite(
            args, ["--suite", str(self.path), "--scenario", "score"],
            ErrorParser())
        self.assertEqual(args.mode, "score")
        self.assertEqual(args.continuations, 2)
        self.assertEqual(args.cache_budgets, [0])
        self.assertEqual(args.spec_digest,
                         server_suite.scenario_digest(
                             self.loaded, "smoke", "score"))

    def test_measurement_overrides_are_refused(self):
        args = SimpleNamespace(scenario="score", suite=self.path, tier=None,
                               spec_digest=None)
        with self.assertRaises(SystemExit):
            server_bench.apply_suite(
                args, ["--suite", str(self.path), "--scenario", "score",
                       "--prompt-tokens", "1"], ErrorParser())

    def test_a_foreign_spec_digest_is_a_regression(self):
        args = SimpleNamespace(scenario="score", suite=self.path, tier=None,
                               spec_digest="0" * 64)
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.apply_suite(
                args, ["--suite", str(self.path), "--scenario", "score"],
                ErrorParser())
        self.assertEqual(caught.exception.code, bench.EXIT_REGRESSION)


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
        self.assertEqual(len(recorder.calls), 4)
        self.assertEqual(meta["schema"], "server-matrix.v1")
        self.assertEqual(meta["status"], "complete")
        self.assertEqual(meta["tier"], "smoke")
        self.assertEqual(meta["scenarios"],
                         ["speculative", "generate-json", "score",
                          "mixed-burst"])
        self.assertEqual(len(meta["suite"]["tier_digest"]), 64)
        self.assertEqual(len(meta["suite"]["file_sha256"]), 64)
        self.assertEqual(set(meta["scenario_digests"]),
                         {"speculative", "generate-json", "score",
                          "mixed-burst"})
        self.assertEqual(meta["workload"]["prompt_tokens"], 64)
        self.assertEqual(meta["code"]["commit"], "c" * 40)
        first = recorder.calls[0]
        self.assertTrue(
            first[first.index("--model") + 1].endswith("model.gguf"))
        self.assertEqual(first[first.index("--scenario") + 1], "speculative")
        self.assertEqual(first[first.index("--tier") + 1], "smoke")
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
        self.assertIn(
            "smoke (default): speculative, generate-json, score, mixed-burst",
            output.getvalue())

    def test_a_max_batch_skips_wider_burst_scenarios(self):
        recorder = Recorder()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            code = server_matrix.main([
                "--model", str(Path(directory) / "model.gguf"),
                "--tier", "batch", "--max-batch", "4",
                "--out-dir", str(out), "--stamp", "t1",
            ], execute=recorder, collect=fake_provenance)
            meta = json.loads((out / "server_model_t1.meta.json").read_text())
        self.assertEqual(code, 0)
        self.assertEqual(meta["scenarios"],
                         ["generate-burst-2", "generate-burst-4"])
        self.assertEqual(meta["batch_limit"], 4)
        self.assertEqual(set(meta["scenario_digests"]),
                         {"generate-burst-2", "generate-burst-4"})
        self.assertEqual([call[call.index("--scenario") + 1]
                          for call in recorder.calls],
                         ["generate-burst-2", "generate-burst-4"])

    def test_probe_filters_scenarios_and_attests_the_probe(self):
        recorder = Recorder()
        seen = {}

        def fake_probe(run, workload, widths, hardware):
            seen["widths"] = widths
            return {"max_batch": 16,
                    "tested": [{"width": 8, "ok": True},
                               {"width": 32, "ok": False},
                               {"width": 16, "ok": True}]}

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "out"
            code = server_matrix.main([
                "--model", str(Path(directory) / "model.gguf"),
                "--tier", "batch-sweep", "--probe-max-batch",
                "--out-dir", str(out), "--stamp", "t1",
            ], execute=recorder, collect=fake_provenance, probe=fake_probe)
            meta = json.loads((out / "server_model_t1.meta.json").read_text())
        self.assertEqual(code, 0)
        self.assertEqual(seen["widths"], [2, 4, 8, 16, 32, 64])
        self.assertEqual(meta["batch_probe"]["max_batch"], 16)
        self.assertEqual(meta["batch_limit"], 16)
        self.assertEqual(meta["scenarios"],
                         ["generate-burst-2", "generate-burst-4",
                          "generate-burst-8", "generate-burst-16"])
        self.assertEqual(meta["status"], "complete")


class BatchProbeSelectionTest(unittest.TestCase):
    def test_find_max_batch_searches_candidate_rungs(self):
        widths = [2, 4, 8, 16, 32, 64]
        max_batch, tested = server_matrix.find_max_batch(
            widths, lambda width: width <= 16)
        self.assertEqual(max_batch, 16)
        self.assertTrue(any(not entry["ok"] for entry in tested))
        self.assertTrue(any(entry["ok"] for entry in tested))
        self.assertTrue(all(entry["width"] in widths for entry in tested))
        max_batch, _ = server_matrix.find_max_batch(
            widths, lambda width: width <= 11)
        self.assertEqual(max_batch, 8)

    def test_no_supported_width_returns_zero(self):
        max_batch, tested = server_matrix.find_max_batch(
            [2, 4, 8], lambda width: False)
        self.assertEqual(max_batch, 0)
        self.assertTrue(tested)
        self.assertTrue(all(not entry["ok"] for entry in tested))


if __name__ == "__main__":
    unittest.main()
