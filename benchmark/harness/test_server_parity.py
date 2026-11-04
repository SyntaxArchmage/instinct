#!/usr/bin/env python3
"""Unit tests for server_parity.py (no model or server required)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_parity  # noqa: E402

# A complete, valid `/model` limits block. Tests that only care about shape
# pass this; the boundary-probe tests below pass their own numbers.
LIMITS = {"max_samples": 16, "max_score_continuations": 16,
          "max_timeout_ms": 86400000}


def fake_cli(directory: str) -> Path:
    path = Path(directory) / "fake-cli"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import struct, sys\n"
        "argv = sys.argv\n"
        "if '--tokens-out' in argv:\n"
        "    tokens = argv[argv.index('--tokens-out') + 1]\n"
        "    open(tokens, 'wb').write(struct.pack('<3i', 4, 5, 6))\n"
        "if '--score-out' in argv:\n"
        "    scores = argv[argv.index('--score-out') + 1]\n"
        "    open(scores, 'wb').write("
        "struct.pack('<4f', -1.5, -2.5, -3.5, -4.5))\n"
        "if '--samples-out' in argv:\n"
        "    samples = argv[argv.index('--samples-out') + 1]\n"
        "    open(samples, 'wb').write(struct.pack('<4i', 1, 2, 3, 4))\n")
    path.chmod(0o755)
    return path


class ParseI32Test(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(server_parity.parse_i32(struct.pack("<3i", 4, 5, 6)),
                         [4, 5, 6])

    def test_misaligned_fails(self):
        with self.assertRaises(bench.BenchError):
            server_parity.parse_i32(b"\x01\x02\x03")


class ParseF32Test(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(server_parity.parse_f32(
            struct.pack("<3f", -1.5, -2.5, -3.5)), [-1.5, -2.5, -3.5])

    def test_misaligned_fails(self):
        with self.assertRaises(bench.BenchError):
            server_parity.parse_f32(b"\x01\x02\x03")


class CliDumpsTest(unittest.TestCase):
    def test_reads_tokens_and_slices_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = fake_cli(directory)
            tokens, scores, samples = server_parity.cli_dumps(
                fake, Path("model.gguf"), "1,2", 3, ["3,4", "5,6"], "cpu", 128,
                30.0)
        self.assertEqual(tokens, [4, 5, 6])
        self.assertEqual(scores, [[-1.5, -2.5], [-3.5, -4.5]])
        self.assertEqual(samples, [])

    def test_without_score_continuations(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = fake_cli(directory)
            tokens, scores, samples = server_parity.cli_dumps(
                fake, Path("model.gguf"), "1,2", 3, [], "cpu", 128, 30.0)
        self.assertEqual(tokens, [4, 5, 6])
        self.assertEqual(scores, [])
        self.assertEqual(samples, [])

    def test_combined_run_slices_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = fake_cli(directory)
            tokens, scores, samples = server_parity.cli_dumps(
                fake, Path("model.gguf"), "1,2", 2, ["3,4", "5,6"], "cpu", 128,
                30.0, samples={"n": 2, "temperature": 1.0, "seed": 0})
        self.assertEqual(tokens, [4, 5, 6])
        self.assertEqual(scores, [[-1.5, -2.5], [-3.5, -4.5]])
        self.assertEqual(samples, [[1, 2], [3, 4]])


class SamplesCliFlagsTest(unittest.TestCase):
    def test_base_flags_only(self):
        self.assertEqual(
            server_parity.samples_cli_flags(
                {"n": 2, "temperature": 1.0, "seed": 7}),
            ["--samples", "2", "--temperature", "1", "--seed", "7"])

    def test_truncation_knobs(self):
        flags = server_parity.samples_cli_flags(
            {"n": 2, "temperature": 1.0, "seed": 0, "top_k": 40,
             "top_p": 0.9, "min_p": 0.05, "typical_p": 0.9})
        self.assertEqual(flags, [
            "--samples", "2", "--temperature", "1", "--seed", "0",
            "--top-k", "40", "--top-p", "0.9", "--min-p", "0.05",
            "--typical-p", "0.9"])


class ServerTokensTest(unittest.TestCase):
    def test_reads_generate_response(self):
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, {"tokens": [7, 8]})):
            result = server_parity.server_tokens(18181, "1,2", 2, 5.0, False)
        self.assertEqual(result.tokens, [7, 8])

    def test_reads_stream_tokens(self):
        stream = bench.StreamResult(0.1, 0.05, [7, 8], "max_tokens", {})
        with mock.patch.object(bench, "instinct_stream",
                               return_value=stream):
            result = server_parity.server_tokens(18181, "1,2", 2, 5.0, True)
        self.assertEqual(result.tokens, [7, 8])

    def test_speculative_requests_mtp(self):
        payload = {"tokens": [7, 8], "speculative_drafts": 3,
                   "speculative_accepted": 1}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)) as req:
            result = server_parity.server_tokens(18181, "1,2", 2, 5.0,
                                                 False, speculative=True)
        self.assertEqual(result.tokens, [7, 8])
        self.assertEqual(result.drafts, 3)
        self.assertIn(b"speculative=1", req.call_args.args[2])


class ServerScoresTest(unittest.TestCase):
    def test_reads_score_response(self):
        payload = {"logprobs": [-1.0, -2.0], "cancelled": False,
                   "timings": {"prompt_n": 0, "cache_n": 2, "scored_n": 2,
                               "forwarded_n": 1}}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)):
            scores = server_parity.server_scores(18181, "1,2", ["3,4"], 5.0)
        self.assertEqual(scores.logprobs, [[-1.0, -2.0]])
        self.assertEqual(scores.forwarded_n, 1)
        self.assertEqual(scores.prompt_n, 0)

    def test_cancelled_score_fails(self):
        payload = {"logprobs": [], "cancelled": True}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)):
            with self.assertRaises(bench.BenchError):
                server_parity.server_scores(18181, "1,2", ["3,4"], 5.0)

    def test_reads_batch_scores(self):
        payload = {"results": [
            {"logprobs": [-1.0, -2.0], "cancelled": False},
            {"logprobs": [-3.0, -4.0], "cancelled": False},
        ], "timings": {"prompt_n": 0, "cache_n": 2, "scored_n": 4,
                       "forwarded_n": 2}}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)):
            scores = server_parity.server_scores(
                18181, "1,2", ["3,4", "5,6"], 5.0)
        self.assertEqual(scores.logprobs, [[-1.0, -2.0], [-3.0, -4.0]])
        # One request-level block for every continuation it carried.
        self.assertEqual(scores.scored_n, 4)

    def test_timings_must_be_present(self):
        # A completed request that reports no counters at all would be read as
        # honest by a leg that only compared logprobs.
        payload = {"logprobs": [-1.0], "cancelled": False}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)):
            scores = server_parity.server_scores(18181, "1,2", ["3,4"], 5.0)
        self.assertIsNone(scores.forwarded_n)
        self.assertFalse(server_parity.score_counters_covered(scores, 2, 0))


class ServerSamplesTest(unittest.TestCase):
    CONFIG = {"n": 2, "temperature": 1.0, "seed": 0}

    def test_reads_sample_streams(self):
        payload = {"results": [{"tokens": [1, 2]}, {"tokens": [3, 4]}]}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)):
            group = server_parity.server_samples(18181, "1,2", 2,
                                                 self.CONFIG, 5.0)
        self.assertEqual(group.streams, [[1, 2], [3, 4]])
        # A missing timings block is reported as None, not as zero: the
        # evaluator must be able to tell "not measured" from "measured zero".
        self.assertIsNone(group.prompt_n)
        self.assertIsNone(group.predicted_n)

    def test_short_sample_fails(self):
        payload = {"results": [{"tokens": [1]}, {"tokens": [3, 4]}]}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)):
            with self.assertRaises(bench.BenchError):
                server_parity.server_samples(18181, "1,2", 2, self.CONFIG, 5.0)


class ServerTerminationTest(unittest.TestCase):
    def test_requests_carry_targets(self):
        payload = {"tokens": [7], "finish_reason": "stop"}
        for kwargs, expected in [
            ({"stop": "7", "eos": -1}, b"&stop=7"),
            ({"stop": None, "eos": 7}, b"&eos=7"),
        ]:
            with self.subTest(kwargs=kwargs):
                with mock.patch.object(
                        bench, "http_json",
                        return_value=(0.1, payload)) as request:
                    result = server_parity.server_generation(
                        18181, "1,2", 1, 5.0, stream=False,
                        speculative=False, **kwargs)
                self.assertEqual(
                    result, server_parity.GenerateSummary([7], "stop"))
                self.assertIn(expected, request.call_args.args[2])

    def test_stream_request_reads_finish(self):
        stream = bench.StreamResult(0.1, 0.05, [7], "eos", {})
        with mock.patch.object(bench, "instinct_stream",
                               return_value=stream) as request:
            result = server_parity.server_generation(
                18181, "1,2", 1, 5.0, stop=None, eos=7, stream=True,
                speculative=False)
        self.assertEqual(result, server_parity.GenerateSummary([7], "eos"))
        self.assertIn(b"&stream=1", request.call_args.args[2])

    def test_extra_query_suffix(self):
        payload = {"tokens": [7], "finish_reason": "max_tokens"}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)) as request:
            server_parity.server_generation(
                18181, "1,2", 1, 5.0, extra="timeout_ms=1")
        self.assertIn(b"&timeout_ms=1", request.call_args.args[2])


class TerminationRequestsTest(unittest.TestCase):
    def test_matrix_and_stop_csv(self):
        with mock.patch.object(
                server_parity, "server_generation",
                return_value=server_parity.GenerateSummary([7], "stop")
                ) as request:
            results = server_parity.termination_requests(
                18181, "1,2", 5.0, [4, 5, 7], 10)
        self.assertEqual(len(results), 12)
        self.assertIn("speculative-stream/stop-eos", results)
        # 0 is the first token outside the prefix, used as the never-firing
        # first stop element.
        self.assertEqual(request.call_args_list[0].kwargs["stop"], "0,7")
        self.assertEqual(request.call_args_list[0].args[2], 3)


# The finish reason each termination case must report; EOS wins when the same
# token is both. Shared so a new case cannot be added to one test only.
TERMINATION_FINISH = {"stop": "stop", "eos": "eos", "stop-eos": "eos"}


# The termination probes replay a prefix of the parity prompt, which the
# earlier legs left in the cache; by default the builders below report it the
# way those legs do.
TERMINATION_PROMPT_N = 3


def termination_results(tokens, finish=None, decode_steps=None,
                        prompt_n=0, cache_n=TERMINATION_PROMPT_N):
    """One summary per (transport, case), with counters valid by construction.

    Plain transports report one decode step per returned token but the
    terminal one; speculative transports report draft attempts, so their
    counter is its own value and must equal `speculative_drafts`.
    """
    finish = dict(TERMINATION_FINISH, **(finish or {}))
    results = {}
    for transport, _, speculative in server_parity.TERMINATION_TRANSPORTS:
        steps = decode_steps
        if steps is None:
            steps = len(tokens) - 1
        drafts = steps if speculative else None
        for case, reason in finish.items():
            results[f"{transport}/{case}"] = server_parity.GenerateSummary(
                list(tokens), reason, steps if not speculative else drafts,
                drafts, steps // 2 if speculative else None, prompt_n,
                cache_n)
    return results


def termination_reuse(results):
    """The window total a termination builder's responses report."""
    return sum(result.cache_n or 0 for result in results.values())


class EvaluateTerminationTest(unittest.TestCase):
    def make(self, stop_finish="stop", eos_finish="eos",
             stop_eos_finish="eos", tokens=(4, 5, 7)):
        return termination_results(
            tokens, {"stop": stop_finish, "eos": eos_finish,
                     "stop-eos": stop_eos_finish})

    def evaluate(self, results, expected, reused=None):
        if reused is None:
            reused = termination_reuse(results)
        return server_parity.evaluate_termination(
            results, expected, TERMINATION_PROMPT_N, reused)

    def test_all_cases_match(self):
        result, passed = self.evaluate(self.make(), [4, 5, 7])
        self.assertTrue(passed)
        self.assertEqual(result["cases"]["stream/stop-eos"]["finish_reason"],
                         "eos")
        self.assertEqual(result["expected_tokens"], [4, 5, 7])

    def test_wrong_finish_reason_fails(self):
        result, passed = self.evaluate(self.make(stop_finish="max_tokens"),
                                       [4, 5, 7])
        self.assertFalse(passed)
        self.assertEqual(result["cases"]["nonstream/stop"]["status"], "fail")

    def test_extra_token_fails(self):
        _, passed = self.evaluate(self.make(tokens=(4, 5, 7, 8)), [4, 5, 7])
        self.assertFalse(passed)

    def test_missing_prompt_accounting_fails(self):
        # These probes replay the cached parity prompt; a response that claims
        # no prompt work describes an engine that ran none.
        _, passed = self.evaluate(
            termination_results((4, 5, 7), prompt_n=0, cache_n=0), [4, 5, 7])
        self.assertFalse(passed)

    def test_a_hit_reported_as_a_prefill_fails_the_case(self):
        # Each termination probe replays the cached prompt, so its own response
        # must report the hit -- a full prefill covers the prompt but prices
        # work the cache skipped.
        results = termination_results((4, 5, 7))
        results["stream/stop"] = results["stream/stop"]._replace(
            prompt_n=TERMINATION_PROMPT_N, cache_n=0)
        result, passed = self.evaluate(results, [4, 5, 7])
        self.assertFalse(passed)
        self.assertEqual(result["cases"]["stream/stop"]["status"], "fail")
        self.assertFalse(result["cases"]["stream/stop"]["reuse_covered"])
        self.assertTrue(result["cases"]["nonstream/stop"]["status"] == "pass")

    def test_draft_counters_are_checked_here_too(self):
        # The early-stop path parses the same response shape as the transports
        # leg, so it is held to the same rule.
        results = termination_results((4, 5, 7))
        results["speculative/stop"] = results["speculative/stop"]._replace(
            speculative_accepted=9)
        _, passed = self.evaluate(results, [4, 5, 7])
        self.assertFalse(passed)


class LogitProcessorRequestsTest(unittest.TestCase):
    def test_queries_carry_processors(self):
        with mock.patch.object(
                server_parity, "server_generation",
                return_value=server_parity.GenerateSummary([7, 7],
                                                           "max_tokens")
                ) as request:
            results = {
                name: server_parity.logit_processor_probe(18181, "1,2", 5.0,
                                                          extra)
                for name, extra in
                server_parity.logit_processor_probes(7).items()}
        self.assertEqual(sorted(results), ["blocked_by_penalty",
                                          "forced_by_bias"])
        bias = request.call_args_list[0].kwargs
        self.assertIn(f"logit_bias=7:{server_parity.LOGIT_BIAS_FORCE}",
                      bias["extra"])
        self.assertEqual(bias["sampling"], {"top_k": 1})
        self.assertEqual(bias["temperature"], 1.0)
        penalty = request.call_args_list[1].kwargs["extra"]
        self.assertIn(f"logit_bias=7:{server_parity.LOGIT_BIAS_FORCE}",
                      penalty)
        self.assertIn("penalty_last_n=1", penalty)
        self.assertIn(f"penalty_repeat={server_parity.PENALTY_REPEAT_BLOCK}",
                      penalty)


class ReuseWindowCoveredTest(unittest.TestCase):
    def make(self, *cache_ns):
        return [server_parity.GenerateSummary([1], "max_tokens", cache_n=n)
                for n in cache_ns]

    def test_the_window_total_must_match(self):
        responses = self.make(4, 4)
        self.assertTrue(server_parity.reuse_window_covered(responses, 8))
        # A disagreement in either direction fails: the responses and the
        # counter must describe the same reuse.
        self.assertFalse(server_parity.reuse_window_covered(responses, 4))
        self.assertFalse(server_parity.reuse_window_covered(responses, 9))

    def test_it_is_not_a_per_response_rule(self):
        # A response that over-reports a hit beside one that under-reports it
        # sums to the window's total: the ledger half cannot separate them,
        # which is why every caller pairs it with `bench.reuse_covered`.
        self.assertTrue(server_parity.reuse_window_covered(self.make(8, 0), 8))

    def test_a_missing_counter_cannot_satisfy_a_nonzero_window(self):
        # `cache_n` defaults to None; reading it as 0 is only sound when the
        # window moved no reuse, and the per-response rule catches the rest.
        responses = [server_parity.GenerateSummary([1], "max_tokens")]
        self.assertFalse(server_parity.reuse_window_covered(responses, 4))


class LogitProcessorProbesTest(unittest.TestCase):
    def test_each_probe_is_one_request(self):
        # The windows around these probes measure one request each, so the
        # split must not change what either request asks for.
        probes = server_parity.logit_processor_probes(7)
        self.assertEqual(list(probes), ["forced_by_bias", "blocked_by_penalty"])
        self.assertEqual(probes["forced_by_bias"],
                         f"logit_bias=7:{server_parity.LOGIT_BIAS_FORCE}")
        self.assertIn("penalty_last_n=1", probes["blocked_by_penalty"])

        with mock.patch.object(
                server_parity, "server_generation",
                return_value=server_parity.GenerateSummary([7, 7],
                                                           "max_tokens")
                ) as request:
            for extra in probes.values():
                server_parity.logit_processor_probe(18181, "1,2", 5.0, extra)
        issued = [call.kwargs["extra"] for call in request.call_args_list]
        self.assertEqual(issued, list(probes.values()))


class EvaluateLogitProcessorsTest(unittest.TestCase):
    NATURAL = [7, 8]
    PROMPT = 4

    def make(self, bias_tokens=(7, 7), penalty_tokens=(7, 8),
             bias_finish="max_tokens", penalty_finish="max_tokens",
             prompt_n=0, cache_n=PROMPT):
        return {
            "forced_by_bias": server_parity.GenerateSummary(
                list(bias_tokens), bias_finish, prompt_n=prompt_n,
                cache_n=cache_n),
            "blocked_by_penalty": server_parity.GenerateSummary(
                list(penalty_tokens), penalty_finish, prompt_n=prompt_n,
                cache_n=cache_n),
        }

    def evaluate(self, results, reused=None):
        """By default each probe's window moved the reuse its response reports,
        so tests about the other rules are not tripped by this one."""
        if reused is None:
            reused = {name: result.cache_n
                      for name, result in results.items()}
        return server_parity.evaluate_logit_processors(
            results, 7, self.NATURAL, self.PROMPT, reused)

    def test_controls_pass(self):
        result, passed = self.evaluate(self.make())
        self.assertTrue(passed)
        self.assertEqual(result["forced_token"], 7)
        self.assertEqual(result["cases"]["blocked_by_penalty"]["expected"],
                         self.NATURAL)
        self.assertEqual(result["cases"]["blocked_by_penalty"]["status"],
                         "pass")

    def test_bias_not_applied_fails(self):
        _, passed = self.evaluate(self.make(bias_tokens=(7, 8)))
        self.assertFalse(passed)

    def test_penalty_not_applied_fails(self):
        _, passed = self.evaluate(self.make(penalty_tokens=(7, 7)))
        self.assertFalse(passed)

    def test_penalty_must_restore_natural_second_token(self):
        _, passed = self.evaluate(self.make(penalty_tokens=(7, 9)))
        self.assertFalse(passed)

    def test_wrong_finish_fails(self):
        _, passed = self.evaluate(self.make(bias_finish="eos"))
        self.assertFalse(passed)

    def test_penalty_wrong_finish_fails(self):
        _, passed = self.evaluate(self.make(penalty_finish="eos"))
        self.assertFalse(passed)

    def test_missing_prompt_accounting_fails(self):
        _, passed = self.evaluate(self.make(prompt_n=0, cache_n=0))
        self.assertFalse(passed)


class DeadlineProbeTest(unittest.TestCase):
    def probe(self, stream, context_length=8192, speculative=False):
        result = server_parity.GenerateSummary([7], "cancelled")
        prompt = server_parity.deadline_prompt(context_length)
        with mock.patch.object(server_parity, "server_generation",
                               return_value=result) as request:
            server_parity.deadline_probe(18181, 5.0, prompt, stream,
                                         speculative=speculative)
        return request.call_args

    def test_the_probe_expires_and_carries_its_own_prompt(self):
        for stream in (False, True):
            call = self.probe(stream)
            self.assertEqual(call.kwargs["stream"], stream)
            self.assertFalse(call.kwargs["speculative"])
            self.assertIn(f"timeout_ms={server_parity.TIMEOUT_MS}",
                          call.kwargs["extra"])

    def test_a_speculative_probe_uses_the_serial_driver(self):
        call = self.probe(False, speculative=True)
        self.assertTrue(call.kwargs["speculative"])
        self.assertFalse(call.kwargs["stream"])
        self.assertIn(f"timeout_ms={server_parity.TIMEOUT_MS}",
                      call.kwargs["extra"])

    def test_prompt_is_clamped_to_the_context(self):
        # The 4K probe has to leave its budget room between prompt and context.
        self.assertEqual(
            server_parity.deadline_prompt_tokens(8192),
            server_parity.TIMEOUT_PROMPT_TOKENS)
        self.assertEqual(server_parity.deadline_prompt_tokens(100),
                         100 - server_parity.TIMEOUT_MAX_NEW_TOKENS)
        prompt = self.probe(False, context_length=100).args[1]
        self.assertEqual(len(prompt.split(",")),
                         server_parity.deadline_prompt_tokens(100))


class TimeoutControlRequestTest(unittest.TestCase):
    def test_control_replays_the_parity_prompt(self):
        result = server_parity.GenerateSummary([7], "max_tokens")
        with mock.patch.object(server_parity, "server_generation",
                               return_value=result) as request:
            server_parity.timeout_control_request(
                18181, "1,2", 5.0, LIMITS["max_timeout_ms"])
        self.assertEqual(request.call_args.args[1], "1,2")
        self.assertIn(f"timeout_ms={server_parity.TIMEOUT_OK_MS}",
                      request.call_args.kwargs["extra"])

    def test_control_is_clamped_to_the_advertised_cap(self):
        with mock.patch.object(server_parity, "server_generation",
                               return_value=server_parity.GenerateSummary(
                                   [], "max_tokens")) as request:
            server_parity.timeout_control_request(18181, "1,2", 5.0, 4000)
        self.assertIn("timeout_ms=4000", request.call_args.kwargs["extra"])


class EvaluateTimeoutTest(unittest.TestCase):
    BEFORE = {"cancelled": 0, "generations": 0, "completed": 0}
    # The window holds the two expiring probes and the one control.
    AFTER = {"cancelled": 2, "generations": 3, "completed": 1}
    PROMPT = server_parity.TIMEOUT_PROMPT_TOKENS

    def evaluate(self, deadline=None, reused=None, control=None,
                 before=None, after=None):
        deadline = deadline or {
            "nonstream": server_parity.GenerateSummary(
                [], "cancelled", prompt_n=0, cache_n=0),
            "stream": server_parity.GenerateSummary(
                [7], "cancelled", prompt_n=0, cache_n=self.PROMPT),
        }
        reused = reused or {"nonstream": 0, "stream": self.PROMPT}
        control = control or server_parity.GenerateSummary(
            [1, 2, 3, 4, 5, 6, 7, 8], "max_tokens",
            prompt_n=0, cache_n=64)
        return server_parity.evaluate_timeout(
            deadline, self.PROMPT, reused, control, 64, 64,
            before or self.BEFORE, after or self.AFTER)

    def test_cancelled_and_control_pass(self):
        result, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertEqual(result["stats"]["cancelled_delta"], 2)
        self.assertEqual(result["cases"]["not_expired"]["status"], "pass")

    def test_a_cancelled_probe_reports_its_whole_prompt_or_none(self):
        # The cancelled prompt is only partly covered by the cache; the honest
        # shapes are 0 + 0 (cancelled mid-prefill, the nonstream probe) and the
        # full prompt (cancelled just after its last chunk, the stream one).
        result, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertTrue(result["cases"]["nonstream"]["reuse_accounted"])
        self.assertTrue(result["cases"]["stream"]["reuse_accounted"])

    def test_a_partial_prompt_account_fails(self):
        deadline = {
            "nonstream": server_parity.GenerateSummary(
                [], "cancelled", prompt_n=0, cache_n=0),
            "stream": server_parity.GenerateSummary(
                [7], "cancelled", prompt_n=128, cache_n=0),
        }
        result, passed = self.evaluate(deadline=deadline)
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["stream"]["reuse_accounted"])

    def test_a_reported_hit_must_match_the_probe_window(self):
        # A probe cancelled after adopting the cached prefix reports the whole
        # prompt; its own window says how much of that was reuse.
        deadline = {
            "nonstream": server_parity.GenerateSummary(
                [], "cancelled", prompt_n=0, cache_n=0),
            "stream": server_parity.GenerateSummary(
                [7], "cancelled", prompt_n=0, cache_n=self.PROMPT),
        }
        result, passed = self.evaluate(deadline=deadline,
                                       reused={"nonstream": 0, "stream": 0})
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["stream"]["reuse_accounted"])

    def test_a_missing_prompt_account_fails(self):
        deadline = {
            "nonstream": server_parity.GenerateSummary(
                [], "cancelled", prompt_n=0, cache_n=0),
            "stream": server_parity.GenerateSummary([7], "cancelled"),
        }
        _, passed = self.evaluate(deadline=deadline)
        self.assertFalse(passed)

    def test_a_token_rules_out_an_empty_prompt_account(self):
        # The stream probe emitted a token, so its prompt completed and 0 + 0
        # is not a shape it can report; the tokenless probe may still.
        deadline = {
            "nonstream": server_parity.GenerateSummary(
                [], "cancelled", prompt_n=0, cache_n=0),
            "stream": server_parity.GenerateSummary(
                [7], "cancelled", prompt_n=0, cache_n=0),
        }
        result, passed = self.evaluate(deadline=deadline)
        self.assertFalse(passed)
        self.assertTrue(result["cases"]["nonstream"]["reuse_accounted"])
        self.assertFalse(result["cases"]["stream"]["reuse_accounted"])

    def test_the_control_must_report_the_reuse_it_caused(self):
        # The control replays the cached parity prompt, so the whole prompt
        # must be reported as reused -- a full prefill is a miss the cache
        # ledger above never saw.
        control = server_parity.GenerateSummary(
            [1, 2], "max_tokens", prompt_n=64, cache_n=0)
        result, passed = self.evaluate(control=control)
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["not_expired"]["reuse_covered"])

    def test_completed_timeout_fails(self):
        # The account is legal (whole prompt, hit matching the window), so only
        # the finish reason can fail this case.
        deadline = {
            "nonstream": server_parity.GenerateSummary(
                [], "cancelled", prompt_n=0, cache_n=0),
            "stream": server_parity.GenerateSummary(
                [7], "max_tokens", prompt_n=0, cache_n=self.PROMPT),
        }
        _, passed = self.evaluate(deadline=deadline)
        self.assertFalse(passed)

    def test_control_cancelled_fails(self):
        control = server_parity.GenerateSummary(
            [1], "cancelled", prompt_n=0, cache_n=64)
        _, passed = self.evaluate(control=control)
        self.assertFalse(passed)

    def test_control_short_fails(self):
        control = server_parity.GenerateSummary(
            [1, 2], "max_tokens", prompt_n=0, cache_n=64)
        _, passed = self.evaluate(control=control)
        self.assertFalse(passed)

    def test_missing_cancelled_telemetry_fails(self):
        _, passed = self.evaluate(after=dict(self.AFTER, cancelled=1))
        self.assertFalse(passed)


class ScoreTimeoutRequestsTest(unittest.TestCase):
    def test_deadline_and_control(self):
        payload = {"logprobs": [], "cancelled": True}
        with mock.patch.object(server_parity, "score_request",
                               return_value=payload) as request:
            server_parity.score_timeout_request(
                18181, "1,2", 5.0, server_parity.TIMEOUT_MS)
            server_parity.score_timeout_request(
                18181, "1,2", 5.0,
                server_parity.unexpiring_deadline_ms(LIMITS["max_timeout_ms"]))
        self.assertEqual(len(request.call_args_list), 2)
        cancelled = request.call_args_list[0]
        self.assertEqual(cancelled.args[1], "1,2")
        self.assertEqual(cancelled.kwargs["timeout_ms"],
                         server_parity.TIMEOUT_MS)
        control = request.call_args_list[1]
        self.assertEqual(control.args[1], "1,2")
        # The unexpiring control never exceeds the advertised deadline cap: a
        # server that caps deadlines lower must still answer it, or the leg
        # would fail for a reason unrelated to cancellation.
        self.assertEqual(control.kwargs["timeout_ms"],
                         server_parity.TIMEOUT_OK_MS)

    def test_control_is_clamped_to_the_advertised_cap(self):
        self.assertEqual(server_parity.unexpiring_deadline_ms(4000), 4000)
        self.assertEqual(
            server_parity.unexpiring_deadline_ms(LIMITS["max_timeout_ms"]),
            server_parity.TIMEOUT_OK_MS)

    def test_the_builder_sends_the_deadline_it_is_given(self):
        # The clamp belongs to the caller so a long deadline can never be
        # silently shortened by the request builder.
        with mock.patch.object(server_parity, "score_request",
                               return_value={}) as request:
            server_parity.score_timeout_request(18181, "1,2", 5.0, 4000)
        self.assertEqual(request.call_args.kwargs["timeout_ms"], 4000)


class EvaluateGroupTimeoutTest(unittest.TestCase):
    BEFORE = {"cancelled": 0, "generations": 0, "completed": 0}
    AFTER = {"cancelled": 1, "generations": 1, "completed": 0}
    PROMPT = server_parity.TIMEOUT_PROMPT_TOKENS
    N = server_parity.GROUP_TIMEOUT_N
    BUDGET = server_parity.TIMEOUT_MAX_NEW_TOKENS

    def make(self, streams=None, prompt_n=0, cache_n=0,
             predicted_n=None, decode_steps=None):
        counts = [0] * self.N if streams is None else streams
        samples = [[7] * count for count in counts]
        counters, steps = server_parity.group_counters(samples)
        return {"results": [{"tokens": sample, "finish_reason": "cancelled"}
                            for sample in samples],
                "timings": {"prompt_n": prompt_n, "cache_n": cache_n,
                            "predicted_n": (counters if predicted_n is None
                                            else predicted_n),
                            "decode_steps": (steps if decode_steps is None
                                             else decode_steps)}}

    def evaluate(self, probe=None, reused=0, after=None):
        return server_parity.evaluate_group_timeout(
            probe or self.make(), self.PROMPT, reused, self.BEFORE,
            after or self.AFTER)

    def test_a_cancelled_group_keeps_its_shape(self):
        result, passed = self.evaluate(
            self.make(streams=[2, 0], prompt_n=self.PROMPT))
        self.assertTrue(passed, result)
        self.assertEqual(result["cases"]["shape"]["results"], self.N)
        self.assertTrue(result["cases"]["shape"]["short_of_budget"])
        self.assertEqual(result["stats"]["cancelled_delta"], 1)

    def test_a_sample_token_rules_out_an_empty_account(self):
        # One sample returned a token, so the group's prompt completed and the
        # request-level account cannot be 0 + 0.
        result, passed = self.evaluate(self.make(streams=[2, 0]))
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["timings"]["reuse_accounted"])

    def test_a_cancel_that_never_ran_a_sample_still_passes(self):
        # The 4K deadline usually fires during prefill, before any sample.
        result, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertEqual(result["cases"]["shape"]["sample_tokens"], [0, 0])

    def test_a_short_results_list_fails(self):
        probe = self.make()
        probe["results"].pop()
        _, passed = self.evaluate(probe)
        self.assertFalse(passed)

    def test_a_completed_sample_inside_a_cancelled_group_fails(self):
        # The account is legal, so only the shape can fail this probe.
        probe = self.make(streams=[2, 0], prompt_n=self.PROMPT)
        probe["results"][1]["finish_reason"] = "max_tokens"
        _, passed = self.evaluate(probe)
        self.assertFalse(passed)

    def test_a_group_that_ran_to_budget_is_not_a_cancel(self):
        probe = self.make(streams=[self.BUDGET] * self.N,
                          prompt_n=self.PROMPT)
        _, passed = self.evaluate(probe)
        self.assertFalse(passed)

    def test_predicted_n_must_sum_the_samples(self):
        _, passed = self.evaluate(self.make(streams=[2, 0], predicted_n=4,
                                            prompt_n=self.PROMPT))
        self.assertFalse(passed)

    def test_decode_steps_must_sum_the_samples(self):
        _, passed = self.evaluate(self.make(streams=[2, 0], decode_steps=2,
                                            prompt_n=self.PROMPT))
        self.assertFalse(passed)

    def test_a_reported_hit_must_match_the_window(self):
        # The 4K prompt is adopted whole from the cache and then cancelled: the
        # report is legal, but the cache's share must be what this window moved.
        result, passed = self.evaluate(
            self.make(cache_n=self.PROMPT), reused=9)
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["timings"]["reuse_accounted"])

    def test_a_whole_prompt_cancelled_after_its_last_chunk_passes(self):
        result, passed = self.evaluate(
            self.make(prompt_n=self.PROMPT), reused=0)
        self.assertTrue(passed, result)
        self.assertTrue(result["cases"]["timings"]["reuse_accounted"])

    def test_over_reporting_the_prompt_fails(self):
        # Both samples cannot have forwarded the one prompt they share.
        _, passed = self.evaluate(
            self.make(prompt_n=self.PROMPT, cache_n=self.PROMPT), reused=0)
        self.assertFalse(passed)

    def test_a_group_counts_once_not_per_sample(self):
        _, passed = self.evaluate(
            after=dict(self.AFTER, cancelled=2))
        self.assertFalse(passed)


class GroupTerminationTest(unittest.TestCase):
    BEFORE = {"requests": 3, "generations": 3, "completed": 3}
    AFTER = {"requests": 4, "generations": 4, "completed": 4}
    PROMPT = 64
    BUDGET = 4
    TARGET = 7

    def stopped(self, results, predicted_n=None):
        streams = [result["tokens"] for result in results]
        counters, steps = server_parity.group_counters(streams)
        return {"results": results,
                "timings": {"prompt_n": 0, "cache_n": self.PROMPT,
                            "predicted_n": (counters if predicted_n is None
                                            else predicted_n),
                            "decode_steps": steps}}

    def evaluate(self, reference=None, stopped=None, target=None, reused=None):
        return server_parity.evaluate_group_termination(
            reference or [[self.TARGET, 8], [9, 10, 11, 12]],
            stopped or self.stopped([
                {"tokens": [self.TARGET], "finish_reason": "stop"},
                {"tokens": [9, 10, 11, 12], "finish_reason": "max_tokens"}]),
            self.TARGET if target is None else target,
            self.PROMPT, self.PROMPT if reused is None else reused,
            self.BEFORE, self.AFTER)

    def test_only_the_sample_that_emitted_the_token_stops(self):
        result, passed = self.evaluate()
        self.assertTrue(passed, result)
        self.assertEqual(result["stopped_samples"], 1)

    def test_a_group_wide_stop_fails(self):
        # Both samples end on the target: the per-sample expectations come
        # from a reference where only one sample emits it, so the second
        # sample's cut is wrong even though its finish reason says stop.
        stopped = self.stopped([
            {"tokens": [self.TARGET], "finish_reason": "stop"},
            {"tokens": [self.TARGET], "finish_reason": "stop"}])
        result, passed = self.evaluate(stopped=stopped)
        self.assertFalse(passed)
        self.assertEqual(result["cases"][1]["status"], "fail")

    def test_the_stop_ends_the_stream_on_the_token(self):
        # Stopping one short of the target is a different stream, not a
        # different reason.
        stopped = self.stopped([
            {"tokens": [], "finish_reason": "stop"},
            {"tokens": [9, 10, 11, 12], "finish_reason": "max_tokens"}])
        result, passed = self.evaluate(stopped=stopped)
        self.assertFalse(passed)
        self.assertEqual(result["cases"][0]["expected_tokens"], [self.TARGET])

    def test_a_sibling_that_should_have_run_to_budget_fails(self):
        stopped = self.stopped([
            {"tokens": [self.TARGET], "finish_reason": "stop"},
            {"tokens": [9], "finish_reason": "max_tokens"}])
        result, passed = self.evaluate(reference=[[self.TARGET, 8], [9, 10]],
                                       stopped=stopped)
        self.assertFalse(passed)
        self.assertEqual(result["cases"][1]["status"], "fail")

    def test_the_sums_follow_what_ran_not_the_budget(self):
        # A response that priced n x budget would report the full group.
        _, passed = self.evaluate(stopped=self.stopped([
            {"tokens": [self.TARGET], "finish_reason": "stop"},
            {"tokens": [9, 10, 11, 12], "finish_reason": "max_tokens"}],
            predicted_n=self.BUDGET * 2))
        self.assertFalse(passed)

    def test_the_response_must_account_for_the_prompt(self):
        # The stop run replays the cached parity prompt: reporting the whole
        # prompt as cache is legal only if this window moved that much reuse.
        result, passed = self.evaluate(reused=9)
        self.assertFalse(passed)
        self.assertFalse(result["timings"]["reuse_covered"])

    def test_the_task_is_counted_once(self):
        result, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertEqual(result["stats"]["requests_delta"], 1)
        self.assertEqual(result["stats"]["completed_delta"], 1)


class EvaluateSpeculativeTimeoutTest(unittest.TestCase):
    BEFORE = {"cancelled": 0, "generations": 0, "completed": 0,
              "speculative_generations": 0, "speculative_drafts": 0,
              "speculative_accepted": 0}
    AFTER = {"cancelled": 2, "generations": 2, "completed": 0,
             "speculative_generations": 2, "speculative_drafts": 0,
             "speculative_accepted": 0}
    PROMPT = server_parity.TIMEOUT_PROMPT_TOKENS
    BUDGET = server_parity.TIMEOUT_MAX_NEW_TOKENS

    @staticmethod
    def summary(tokens=(), finish="cancelled", drafts=0, accepted=0,
                decode_steps=0, prompt_n=0, cache_n=0):
        return server_parity.GenerateSummary(
            list(tokens), finish, decode_steps=decode_steps,
            speculative_drafts=drafts, speculative_accepted=accepted,
            prompt_n=prompt_n, cache_n=cache_n)

    def evaluate(self, nonstream=None, stream=None, reused=None, after=None):
        deadline = {"nonstream": nonstream or self.summary(),
                    "stream": stream or self.summary()}
        reused = reused or {"nonstream": 0, "stream": 0}
        return server_parity.evaluate_speculative_timeout(
            deadline, self.PROMPT, reused, self.BEFORE, after or self.AFTER)

    def test_both_transports_carry_their_zero_counters(self):
        result, passed = self.evaluate()
        self.assertTrue(passed, result)
        for name in ("nonstream", "stream"):
            case = result["cases"][name]
            self.assertEqual(case["speculative_drafts"], 0)
            self.assertEqual(case["speculative_accepted"], 0)
            self.assertTrue(case["decode_steps_covered"])
        self.assertEqual(result["stats"]["speculative_generations_delta"], 2)

    def test_a_response_without_the_draft_counters_fails(self):
        # The contract says every speculative result carries both, even at
        # zero: a plain result shape cannot pass for a speculative one.
        result, passed = self.evaluate(
            stream=self.summary(drafts=None, accepted=None))
        self.assertFalse(passed)
        self.assertEqual(result["cases"]["stream"]["status"], "fail")

    def test_a_draft_count_that_claims_an_attempt_fails(self):
        # The deadline fires during the 4K prompt's prefill, so no attempt can
        # have run; a non-zero count claims work the response never reported.
        _, passed = self.evaluate(stream=self.summary(drafts=1))
        self.assertFalse(passed)

    def test_a_boolean_counter_is_not_a_count(self):
        _, passed = self.evaluate(
            stream=self.summary(drafts=False, accepted=False))
        self.assertFalse(passed)

    def test_decode_steps_must_agree_with_the_drafts(self):
        result, passed = self.evaluate(stream=self.summary(decode_steps=1))
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["stream"]["decode_steps_covered"])

    def test_an_unexpiring_response_fails(self):
        _, passed = self.evaluate(stream=self.summary(
            tokens=[7], finish="max_tokens", drafts=1, accepted=1,
            decode_steps=1, prompt_n=self.PROMPT))
        self.assertFalse(passed)

    def test_the_token_list_must_stay_inside_the_budget(self):
        # The account is legal, so only the budget can fail this probe.
        _, passed = self.evaluate(stream=self.summary(
            tokens=[7] * self.BUDGET, prompt_n=self.PROMPT))
        self.assertFalse(passed)

    def test_a_partial_prompt_account_fails(self):
        result, passed = self.evaluate(nonstream=self.summary(prompt_n=128))
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["nonstream"]["reuse_accounted"])

    def test_a_token_rules_out_an_empty_prompt_account(self):
        # A token can only come from the speculative decode loop, which runs
        # after the prompt completed. (A real prefill cancel emits neither
        # drafts nor tokens; this fixture isolates the accounting rule from
        # the counters so removing `emitted` here cannot go unnoticed.)
        result, passed = self.evaluate(
            stream=self.summary(tokens=[7], prompt_n=0, cache_n=0))
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["stream"]["reuse_accounted"])

    def test_a_reported_hit_must_match_the_window(self):
        # The 4K prompt is adopted whole from the cache and then cancelled:
        # the report is legal, but the cache's share must be this window's.
        result, passed = self.evaluate(
            nonstream=self.summary(cache_n=self.PROMPT))
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["nonstream"]["reuse_accounted"])

    def test_each_transport_is_held_to_its_own_window(self):
        # Both probes hit the cached parity prefix; the window each moved is
        # its own, so one transport's reuse cannot excuse the other's report.
        probe = self.summary(cache_n=self.PROMPT)
        result, passed = self.evaluate(
            nonstream=probe, stream=probe,
            reused={"nonstream": self.PROMPT, "stream": self.PROMPT})
        self.assertTrue(passed, result)
        _, passed = self.evaluate(
            nonstream=probe, stream=probe,
            reused={"nonstream": self.PROMPT, "stream": 0})
        self.assertFalse(passed)

    def test_a_whole_prompt_cancelled_after_its_last_chunk_passes(self):
        result, passed = self.evaluate(
            nonstream=self.summary(prompt_n=self.PROMPT))
        self.assertTrue(passed, result)
        self.assertTrue(result["cases"]["nonstream"]["reuse_accounted"])

    def test_the_task_is_attributed_to_the_speculative_counter(self):
        _, passed = self.evaluate(
            after=dict(self.AFTER, speculative_generations=0))
        self.assertFalse(passed)

    def test_each_cancelled_probe_is_one_generation(self):
        _, passed = self.evaluate(after=dict(self.AFTER, generations=1))
        self.assertFalse(passed)


class EvaluateScorePrefixHitTest(unittest.TestCase):
    PROMPT = server_parity.PREFIX_EXTRA_TOKENS + 64
    REUSED = PROMPT - server_parity.PREFIX_EXTRA_TOKENS
    COUNTERS = (server_parity.PREFIX_EXTRA_TOKENS, REUSED)
    BEFORE = {"prefill_cache_prefix_hits": 0, "prefill_cache_hits": 0,
              "prefill_cache_misses": 0, "prefill_cache_reused_tokens": 0}

    def after(self, **changes):
        stats = {"prefill_cache_prefix_hits": 1, "prefill_cache_hits": 1,
                 "prefill_cache_misses": 0,
                 "prefill_cache_reused_tokens": self.REUSED}
        stats.update(changes)
        return stats

    def evaluate(self, logprobs=(-0.5, -1.5), counters=None,
                 reference=(-0.5, -1.5), after=None):
        prompt_n, cache_n = counters or self.COUNTERS
        run = score_run([logprobs], prompt_n=prompt_n, cache_n=cache_n)
        return server_parity.evaluate_score_prefix_hit(
            run, list(reference), list(range(self.PROMPT)),
            self.BEFORE, after or self.after())

    def test_an_adopted_prefix_scores_like_an_independent_prefill(self):
        result, passed = self.evaluate()
        self.assertTrue(passed, result)
        self.assertEqual(result["reused_tokens"], self.REUSED)
        self.assertEqual(result["counters"]["cache_n"], self.REUSED)

    def test_a_full_prefill_on_a_cached_prompt_fails(self):
        # The counters say the prefix was reused; an account that claims the
        # whole prompt was forwarded prices a prefill that never ran.
        result, passed = self.evaluate(counters=(self.PROMPT, 0))
        self.assertFalse(passed)
        self.assertFalse(result["counters"]["reuse_covered"])

    def test_a_cache_share_that_misses_the_window_fails(self):
        result, passed = self.evaluate(
            counters=(self.PROMPT - (self.REUSED - 1), self.REUSED - 1))
        self.assertFalse(passed)

    def test_logprobs_that_differ_from_the_cli_fail(self):
        _, passed = self.evaluate(reference=(-0.5, -2.5))
        self.assertFalse(passed)

    def test_a_miss_instead_of_a_prefix_hit_fails(self):
        _, passed = self.evaluate(after=self.after(prefill_cache_prefix_hits=0,
                                              prefill_cache_misses=1))
        self.assertFalse(passed)

    def test_a_window_that_reused_more_than_the_prompt_fails(self):
        _, passed = self.evaluate(after=self.after(
            prefill_cache_reused_tokens=self.REUSED + 32))
        self.assertFalse(passed)


class EvaluateScoreTimeoutTest(unittest.TestCase):
    BEFORE = {"scores": 0, "score_completed": 0, "score_cancelled": 0}
    AFTER = {"scores": 2, "score_completed": 1, "score_cancelled": 1}
    PROMPT = 64

    def make(self, cancelled=True, cancelled_logprobs=(),
             control_logprobs=(-1.0, -2.0)):
        return {
            "cancelled": {"cancelled": cancelled,
                          "logprobs": list(cancelled_logprobs),
                          "timings": {"scored_n": len(cancelled_logprobs),
                                      "prompt_n": 0, "cache_n": 0}},
            "not_expired": {"cancelled": False,
                            "logprobs": list(control_logprobs),
                            "timings": {"scored_n": len(control_logprobs),
                                        "prompt_n": 0,
                                        "cache_n": self.PROMPT}},
        }

    def evaluate(self, results=None, cancelled_reused=0, before=None,
                 after=None):
        results = results or self.make()
        return server_parity.evaluate_score_timeout(
            results["cancelled"], self.PROMPT, cancelled_reused,
            results["not_expired"], self.PROMPT, before or self.BEFORE,
            after or self.AFTER)

    def test_cancelled_and_control_pass(self):
        result, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertEqual(result["stats"]["score_cancelled_delta"], 1)
        self.assertEqual(result["cases"]["cancelled"]["status"], "pass")

    def test_completed_deadline_fails(self):
        _, passed = self.evaluate(self.make(cancelled=False))
        self.assertFalse(passed)

    def test_control_must_score_every_token(self):
        _, passed = self.evaluate(self.make(control_logprobs=(-1.0,)))
        self.assertFalse(passed)

    def test_scored_n_must_match_logprobs(self):
        results = self.make()
        results["cancelled"]["timings"]["scored_n"] = 1
        _, passed = self.evaluate(results)
        self.assertFalse(passed)

    def test_missing_logprobs_key_fails(self):
        results = self.make()
        del results["cancelled"]["logprobs"]
        _, passed = self.evaluate(results)
        self.assertFalse(passed)

    def test_a_partial_prompt_account_fails(self):
        # The cancelled score may report its prompt whole or not at all; half
        # of it is a count the response cannot justify.
        results = self.make()
        results["cancelled"]["timings"].update(prompt_n=32, cache_n=0)
        result, passed = self.evaluate(results)
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["cancelled"]["reuse_accounted"])

    def test_a_cancelled_score_can_report_its_whole_prompt(self):
        # Cancelled while scoring: the prompt was adopted from the cache, so
        # the whole of it is accounted even though the logprobs are partial.
        results = self.make()
        results["cancelled"]["timings"].update(prompt_n=0, cache_n=self.PROMPT)
        result, passed = self.evaluate(results, cancelled_reused=self.PROMPT)
        self.assertTrue(passed)
        self.assertTrue(result["cases"]["cancelled"]["reuse_accounted"])

    def test_a_cancelled_hit_must_match_its_own_window(self):
        # The cancelled request's window moved no reuse, so the hit it reports
        # is a prefill the cache never performed.
        results = self.make()
        results["cancelled"]["timings"].update(prompt_n=0, cache_n=self.PROMPT)
        result, passed = self.evaluate(results, cancelled_reused=0)
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["cancelled"]["reuse_accounted"])

    def test_a_logprob_rules_out_an_empty_prompt_account(self):
        # A returned logprob proves scoring began, which requires the prompt to
        # have been fed, so the cancelled score cannot report 0 + 0.
        results = self.make(cancelled_logprobs=(-0.5,))
        result, passed = self.evaluate(results)
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["cancelled"]["reuse_accounted"])

    def test_the_control_must_report_the_reuse_it_caused(self):
        results = self.make()
        results["not_expired"]["timings"].update(prompt_n=self.PROMPT,
                                                 cache_n=0)
        result, passed = self.evaluate(results)
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["not_expired"]["reuse_covered"])

    def test_missing_cancelled_telemetry_fails(self):
        _, passed = self.evaluate(after=dict(self.AFTER, score_cancelled=0))
        self.assertFalse(passed)


class FakeSocket:
    """Minimal raw socket: queued reads, sent bytes, and close tracking."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.sent = b""
        self.shutdown_how = None
        self.closed = False

    def sendall(self, data):
        self.sent += data

    def recv(self, size):
        return self.chunks.pop(0) if self.chunks else b""

    def settimeout(self, timeout):
        self.timeout = timeout

    def shutdown(self, how):
        self.shutdown_how = how

    def close(self):
        self.closed = True


class DisconnectProbeTest(unittest.TestCase):
    def test_half_close_reads_cancelled_finish(self):
        fake = FakeSocket([
            b"HTTP/1.1 200 OK\r\n\r\n" + b'data: {"token":1}\n\n',
            b'data: {"finish_reason":"cancelled","timings":'
            b'{"prompt_n":0,"cache_n":64}}\n\n',
            b"",
        ])
        with mock.patch.object(server_parity.socket, "create_connection",
                               return_value=fake):
            probe = server_parity.disconnect_probe(18181, "1,2", 5.0)
        self.assertTrue(probe["saw_token"])
        self.assertEqual(probe["finish_reason"], "cancelled")
        # The terminal event's account travels with the probe, so the leg can
        # hold it to the cache instead of dropping it.
        self.assertEqual(probe["timings"], {"prompt_n": 0, "cache_n": 64})
        self.assertEqual(fake.shutdown_how, server_parity.socket.SHUT_WR)
        self.assertTrue(fake.closed)
        self.assertIn(b"stream=1", fake.sent)
        self.assertIn(b"max_new_tokens=200", fake.sent)

    def test_a_finish_without_a_token_is_not_a_token(self):
        # The premise of the whole-prompt rule: only a token event proves the
        # prompt completed, so a stream that ended before one did not.
        fake = FakeSocket([
            b"HTTP/1.1 200 OK\r\n\r\n" + b'data: {"finish_reason":"cancelled",'
            b'"timings":{"prompt_n":0,"cache_n":0}}\n\n',
            b"",
        ])
        with mock.patch.object(server_parity.socket, "create_connection",
                               return_value=fake):
            probe = server_parity.disconnect_probe(18181, "1,2", 5.0)
        self.assertFalse(probe["saw_token"])
        self.assertEqual(probe["finish_reason"], "cancelled")


class EvaluateDisconnectTest(unittest.TestCase):
    BEFORE = {"cancelled": 0, "generations": 0, "completed": 0,
              "queue_abandoned": 0}
    PROBE = {"saw_token": True, "finish_reason": "cancelled",
             "timings": {"prompt_n": 0, "cache_n": 64}}
    PROMPT = 64

    def after(self, **changes):
        stats = dict(self.BEFORE, cancelled=1, generations=1)
        stats.update(changes)
        return stats

    def evaluate(self, probe=None, reused=None, after=None):
        probe = probe or self.PROBE
        return server_parity.evaluate_disconnect(
            probe, self.PROMPT,
            probe["timings"]["cache_n"] if reused is None else reused,
            self.BEFORE, after or self.after())

    def test_cancelled_after_peer_close_passes(self):
        result, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertEqual(result["stats"]["cancelled_delta"], 1)
        self.assertEqual(result["finish_reason"], "cancelled")

    def test_no_token_fails(self):
        _, passed = self.evaluate(dict(self.PROBE, saw_token=False))
        self.assertFalse(passed)

    def test_completed_finish_fails(self):
        _, passed = self.evaluate(dict(self.PROBE, finish_reason="max_tokens"))
        self.assertFalse(passed)

    def test_a_partial_prompt_account_fails(self):
        # The stream was cancelled after its prompt, so the account must be
        # the whole prompt; half of it is a count nothing justifies.
        _, passed = self.evaluate(dict(
            self.PROBE, timings={"prompt_n": 32, "cache_n": 0}))
        self.assertFalse(passed)

    def test_a_reported_hit_must_match_the_window(self):
        _, passed = self.evaluate(reused=0)
        self.assertFalse(passed)

    def test_a_zero_account_fails(self):
        # The probe read a token before it half-closed, and tokens are written
        # only after the prompt completes, so "cancelled before prefill" cannot
        # describe this response.
        _, passed = self.evaluate(
            dict(self.PROBE, timings={"prompt_n": 0, "cache_n": 0}))
        self.assertFalse(passed)

    def test_completed_generation_fails(self):
        _, passed = self.evaluate(after=self.after(completed=1))
        self.assertFalse(passed)

    def test_queued_abandon_fails(self):
        _, passed = self.evaluate(after=self.after(queue_abandoned=1))
        self.assertFalse(passed)


class AbandonProbeTest(unittest.TestCase):
    def test_queued_request_is_dropped(self):
        before = {"requests": 0, "generations": 0}
        blocker = FakeSocket([
            b'HTTP/1.1 200 OK\r\n\r\n{"tokens":[],"finish_reason":'
            b'"max_tokens"}\n'])
        queued = FakeSocket([])
        with mock.patch.object(
                server_parity.socket, "create_connection",
                side_effect=[blocker, queued]) as connect, \
                mock.patch.object(
                    server_parity, "wait_counter",
                    side_effect=[{"requests": 1, "generations": 1},
                                 {"requests": 2, "generations": 1}]):
            probe = server_parity.abandon_probe(18181, "1,2", 5.0, before)
        self.assertEqual(connect.call_count, 2)
        self.assertTrue(queued.closed)
        self.assertTrue(blocker.closed)
        self.assertEqual(probe["blocker_finish"], "max_tokens")


class EvaluateAbandonTest(unittest.TestCase):
    BEFORE = {"requests": 0, "queue_abandoned": 0, "generations": 0,
              "completed": 0, "cancelled": 0}
    AFTER = {"requests": 2, "queue_abandoned": 1, "generations": 1,
             "completed": 1, "cancelled": 0}
    PROBE = {"blocker_finish": "max_tokens"}

    def test_blocker_completed_and_queue_dropped(self):
        result, passed = server_parity.evaluate_abandon(
            self.PROBE, self.BEFORE, self.AFTER)
        self.assertTrue(passed)
        self.assertEqual(result["stats"]["queue_abandoned_delta"], 1)
        self.assertEqual(result["stats"]["generations_delta"], 1)

    def test_queued_task_ran_fails(self):
        after = dict(self.AFTER, generations=2, completed=2)
        _, passed = server_parity.evaluate_abandon(
            self.PROBE, self.BEFORE, after)
        self.assertFalse(passed)

    def test_blocker_cancelled_fails(self):
        _, passed = server_parity.evaluate_abandon(
            {"blocker_finish": "cancelled"},
            self.BEFORE, self.AFTER)
        self.assertFalse(passed)

    def test_missing_second_request_fails(self):
        after = dict(self.AFTER, requests=1)
        _, passed = server_parity.evaluate_abandon(
            self.PROBE, self.BEFORE, after)
        self.assertFalse(passed)


class EvaluateCacheTest(unittest.TestCase):
    STATS = {"prefill_cache_hits": 7, "prefill_cache_misses": 1,
             "prefill_cache_prefix_hits": 0, "prefill_cache_evictions": 0,
             "prefill_cache_reused_tokens": 7 * 64,
             "prefill_cache_entries": 1, "prefill_cache_tokens": 64,
             "prefill_cache_capacity_tokens": 32768,
             "prefill_cache_capacity_entries": 8}

    def evaluate(self, stats, prompt_len=64):
        return server_parity.evaluate_cache(stats, prompt_len, 32768, 8, 8)

    def test_every_request_accounted_for(self):
        cache, passed = self.evaluate(self.STATS)
        self.assertTrue(passed)
        self.assertEqual(cache["status"], "pass")
        self.assertEqual(cache["scope"], "exact-hit")

    def test_missing_hit_fails(self):
        stats = dict(self.STATS, prefill_cache_hits=6)
        _, passed = self.evaluate(stats)
        self.assertFalse(passed)

    def test_extra_miss_fails(self):
        stats = dict(self.STATS, prefill_cache_misses=2)
        _, passed = self.evaluate(stats)
        self.assertFalse(passed)

    def test_reused_tokens_must_match(self):
        stats = dict(self.STATS, prefill_cache_reused_tokens=7 * 63)
        _, passed = self.evaluate(stats)
        self.assertFalse(passed)

    def test_capacity_echo_must_match(self):
        stats = dict(self.STATS, prefill_cache_capacity_entries=4)
        _, passed = self.evaluate(stats)
        self.assertFalse(passed)

    def test_missing_counters_fail(self):
        _, passed = self.evaluate({})
        self.assertFalse(passed)

    def test_disabled_cache_fails(self):
        stats = dict(self.STATS, prefill_cache_capacity_tokens=0)
        _, passed = self.evaluate(stats)
        self.assertFalse(passed)


class PrefixHitTest(unittest.TestCase):
    # The stored parity prompt; every request below reuses exactly this much.
    STATS_BEFORE = {"prefill_cache_hits": 7, "prefill_cache_prefix_hits": 0,
                    "prefill_cache_misses": 1,
                    "prefill_cache_reused_tokens": 7 * 64}
    PROMPT = list(range(1, 65)) + list(
        range(65, 65 + server_parity.PREFIX_EXTRA_TOKENS))

    def stats_after(self, **overrides):
        after = dict(self.STATS_BEFORE, prefill_cache_hits=8,
                     prefill_cache_prefix_hits=1,
                     prefill_cache_reused_tokens=7 * 64 + 64)
        after.update(overrides)
        return after

    REUSED = len(PROMPT) - server_parity.PREFIX_EXTRA_TOKENS

    # What a prefix hit must report: the cache covered the stored part and the
    # suffix was forwarded.
    COUNTERS = (server_parity.PREFIX_EXTRA_TOKENS,
                len(PROMPT) - server_parity.PREFIX_EXTRA_TOKENS)

    def evaluate(self, tokens=(1, 2, 3), stats_after=None,
                 counters=COUNTERS):
        prompt_n, cache_n = counters
        result = server_parity.GenerateSummary(
            list(tokens), "max_tokens", prompt_n=prompt_n, cache_n=cache_n)
        return server_parity.evaluate_prefix_hit(
            result, [1, 2, 3], self.PROMPT, self.STATS_BEFORE,
            stats_after or self.stats_after())

    def test_prompt_accounting_matches_the_reused_prefix(self):
        for counters in ((0, 0),                  # nothing accounted
                         (len(self.PROMPT), 0),   # reuse ignored
                         (0, len(self.PROMPT))):  # suffix skipped
            record, passed = self.evaluate(counters=counters)
            self.assertFalse(passed, counters)
            self.assertFalse(record["reuse_covered"], counters)

    def test_missing_prompt_counters_fail(self):
        # A response that reports no prompt work at all cannot pass; the leg
        # only reuses the parity prompt, so its absence is never legitimate.
        record, passed = self.evaluate(counters=(None, None))
        self.assertFalse(passed)
        self.assertFalse(record["reuse_covered"])

    def test_prefix_prompt_extends_the_parity_prompt(self):
        prompt = server_parity.prefix_prompt([1, 2, 3, 4])
        self.assertEqual(prompt[:4], [1, 2, 3, 4])
        self.assertEqual(len(prompt), 4 + server_parity.PREFIX_EXTRA_TOKENS)
        # The suffix must not overlap the prompt range, so chunked prefill
        # cannot hide a bad adoption in a shared block.
        self.assertTrue(all(token > 4 for token in prompt[4:]))

    def test_reuse_is_verified(self):
        record, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertEqual(record["status"], "pass")
        self.assertEqual(record["stats"]["prefill_cache_prefix_hits_delta"], 1)
        self.assertEqual(record["stats"]["prefill_cache_reused_tokens_delta"], 64)

    def test_stream_mismatch_fails(self):
        _, passed = self.evaluate(tokens=(1, 2, 9))
        self.assertFalse(passed)

    def test_miss_instead_of_prefix_hit_fails(self):
        _, passed = self.evaluate(stats_after=self.stats_after(
            prefill_cache_prefix_hits=0, prefill_cache_misses=1))
        self.assertFalse(passed)

    def test_wrong_reused_token_count_fails(self):
        _, passed = self.evaluate(stats_after=self.stats_after(
            prefill_cache_reused_tokens=7 * 64 + 32))
        self.assertFalse(passed)


class ErrorChecksTest(unittest.TestCase):
    def test_case_set_is_stable(self):
        checks = server_parity.error_checks(100, 4096, LIMITS)
        names = [check[0] for check in checks]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("post-health", names)
        self.assertIn("score-too-many-continuations", names)
        self.assertIn("prompt-over-context", names)
        self.assertIn("max-new-tokens-over-context", names)
        self.assertIn("timeout-over-cap", names)
        self.assertIn("score-timeout-over-cap", names)
        for _, _, _, expected, message in checks:
            self.assertIn(expected, (400, 404, 405))
            self.assertTrue(message)

    def test_boundary_probes_follow_the_advertised_limits(self):
        # A server that advertises a different cap must be probed at *its* cap;
        # sizing them from a constant in this repo would test the harness's
        # copy of the number instead of the server's promise.
        checks = {check[0]: check[1] for check in
                  server_parity.error_checks(100, 4096, {
                      "max_samples": 3, "max_score_continuations": 2,
                      "max_timeout_ms": 500})}
        self.assertIn("&n=4", checks["too-many-samples"])
        self.assertEqual(checks["score-too-many-continuations"].count(
            "continuation="), 3)
        self.assertTrue(checks["timeout-over-cap"].endswith("timeout_ms=501"))
        self.assertTrue(
            checks["score-timeout-over-cap"].endswith("timeout_ms=501"))


class AdvertisedLimitsTest(unittest.TestCase):
    def test_limits_are_read_verbatim(self):
        limits, errors = server_parity.advertised_limits({
            "max_samples": 16, "max_score_continuations": 16,
            "max_timeout_ms": 86400000})
        self.assertEqual(errors, [])
        self.assertEqual(limits, LIMITS)

    def test_malformed_limits_are_reported(self):
        limits, errors = server_parity.advertised_limits(
            {"max_samples": 0, "max_score_continuations": True})
        self.assertIsNone(limits["max_timeout_ms"])
        self.assertEqual(len(errors), 3)


class ResponseStatusTest(unittest.TestCase):
    def test_reads_the_status_line(self):
        self.assertEqual(server_parity.response_status(
            b"HTTP/1.1 413 Payload Too Large\r\n\r\n"), 413)

    def test_garbage_is_none(self):
        self.assertIsNone(server_parity.response_status(b""))


class BodyLimitRequestsTest(unittest.TestCase):
    def test_above_the_limit_is_refused_on_the_header(self):
        sock = FakeSocket([b"HTTP/1.1 413 Payload Too Large\r\n\r\n"
                           b"request body too large\n"])
        with mock.patch.object(server_parity, "connect_generate",
                               return_value=sock) as connect, \
                mock.patch.object(bench, "http_request",
                                  return_value=(400, b"invalid tokens\n")):
            results = server_parity.body_limit_requests(18181, 4096, 5.0)
        # Refused from Content-Length alone: the declared size is over the cap
        # and no body is sent.
        self.assertEqual(connect.call_args.kwargs["declared_length"], 4097)
        self.assertEqual(connect.call_args.args[1], b"")
        self.assertEqual(results[0]["http_status"], 413)

    def test_at_the_limit_reaches_the_token_parser(self):
        with mock.patch.object(server_parity, "connect_generate",
                               return_value=FakeSocket([])), \
                mock.patch.object(bench, "http_request",
                                  return_value=(400, b"invalid tokens\n")
                                  ) as request:
            results = server_parity.body_limit_requests(18181, 4096, 5.0)
        # The junk body is exactly at the cap, so framing accepts it and the
        # token parser answers instead of the 413 path.
        self.assertEqual(len(request.call_args.args[2]), 4096)
        self.assertEqual(results[1]["http_status"], 400)
        self.assertEqual(results[1]["expected_error"], "invalid tokens")


class FramingRequestsTest(unittest.TestCase):
    def run_probe(self):
        socks = [FakeSocket([b"HTTP/1.1 400 Bad Request\r\n\r\n"
                             + message.encode() + b"\n"])
                 for _, _, _, message in server_parity.FRAMING_CASES]
        with mock.patch.object(server_parity.socket, "create_connection",
                               side_effect=socks):
            results = server_parity.framing_requests(18181, 5.0)
        return results, socks

    def test_each_violation_is_refused_with_its_message(self):
        results, socks = self.run_probe()
        self.assertEqual([result["http_status"] for result in results],
                         [400, 400, 400])
        for result, sock, (_, headers, body, _) in zip(
                results, socks, server_parity.FRAMING_CASES):
            self.assertIn(headers, sock.sent)
            self.assertTrue(sock.sent.endswith(body))
            self.assertTrue(sock.closed)
            self.assertTrue(result["expected_error"] in result["body"])

    def test_an_accepted_frame_is_reported_as_answered(self):
        # The probe reports what arrived; the status/message mismatch is the
        # error leg's verdict (pinned by `EvaluateErrorsTest`).
        with mock.patch.object(server_parity.socket, "create_connection",
                               return_value=FakeSocket([
                                   b"HTTP/1.1 200 OK\r\n\r\n{}\n"])):
            results = server_parity.framing_requests(18181, 5.0)
        self.assertEqual(results[0]["http_status"], 200)

    def test_an_answer_without_a_close_is_reported_with_its_reply(self):
        # The close is part of the contract: a server that sends the 400 and
        # keeps the connection open must fail, and the readout should still
        # show what it answered.
        class StallingSocket(FakeSocket):
            def recv(self, size):
                if self.chunks:
                    return self.chunks.pop(0)
                raise server_parity.socket.timeout("timed out")

        with mock.patch.object(server_parity.socket, "create_connection",
                               return_value=StallingSocket([
                                   b"HTTP/1.1 400 Bad Request\r\n\r\n"
                                   b"duplicate Content-Length\n"])):
            results = server_parity.framing_requests(18181, 5.0)
        self.assertIsNone(results[0]["http_status"])
        self.assertIn("connection not closed", results[0]["body"])
        self.assertIn("duplicate Content-Length", results[0]["body"])


class HeaderLimitRequestsTest(unittest.TestCase):
    OK = (200, b"ok\n")
    REFUSED = (413, b"request header too large\n")

    def run_probe(self, replies, cap=65536):
        # `replies` is one (status, body) per probe, in the order the probes run:
        # at-cap, over-cap, unterminated-at-cap. A None status means the server
        # never answered and the connection closed.
        socks = [FakeSocket([] if status is None
                            else [b"HTTP/1.1 %d X\r\n\r\n" % status, body])
                 for (status, body) in replies]
        with mock.patch.object(server_parity.socket, "create_connection",
                               side_effect=socks):
            return (server_parity.header_limit_requests(18181, 5.0, cap),
                    socks)

    def test_the_cap_is_probed_at_and_over(self):
        results, socks = self.run_probe(
            [self.OK, self.REFUSED, self.REFUSED])
        self.assertEqual([len(sock.sent) for sock in socks],
                         [65536, 65537, 65536])
        # The third probe is the same head with no terminator at all, exactly
        # at the cap -- the state that used to wait for a byte that never helps.
        self.assertFalse(socks[2].sent.endswith(b"\r\n\r\n"))
        _, passed = server_parity.evaluate_errors(results)
        self.assertTrue(passed)

    def test_the_probe_pads_the_standard_health_request(self):
        # The cap is measured on the same request line and host as every other
        # health probe, with keep-alive off so the reply ends at the close.
        _, socks = self.run_probe([self.OK, self.REFUSED, self.REFUSED])
        self.assertTrue(socks[0].sent.startswith(server_parity.HEALTH_REQUEST
                                                 .split(b"\r\n")[0] + b"\r\n"))
        self.assertIn(b"Connection: close\r\n", socks[0].sent)
        self.assertIn(b"X-Pad: ", socks[0].sent)

    def test_the_at_cap_answer_is_the_health_body(self):
        # A 200 whose body is something else is not the health answer the cap
        # probe promises.
        results, _ = self.run_probe(
            [(200, b"broken\n"), self.REFUSED, self.REFUSED])
        case, passed = server_parity.evaluate_errors(results)
        self.assertFalse(passed)
        self.assertEqual(case["cases"]["header-at-cap"]["status"], "fail")

    def test_an_unterminated_cap_head_is_refused_not_waited_on(self):
        # A parser that keeps waiting for the terminator times out instead of
        # answering; the probe's short deadline turns that into a failed case.
        results, _ = self.run_probe([self.OK, self.REFUSED, (None, b"")])
        case, passed = server_parity.evaluate_errors(results)
        self.assertFalse(passed)
        self.assertEqual(case["cases"]["header-unterminated-at-cap"]["status"],
                         "fail")

    def test_the_probe_follows_the_advertised_cap(self):
        # A server that advertises a different cap is probed at that value;
        # the harness keeps no copy of the constant.
        results, socks = self.run_probe(
            [self.OK, self.REFUSED, self.REFUSED], cap=8192)
        self.assertEqual([len(sock.sent) for sock in socks],
                         [8192, 8193, 8192])
        _, passed = server_parity.evaluate_errors(results)
        self.assertTrue(passed)

    def test_a_lenient_server_fails_the_over_cap_probe(self):
        results, _ = self.run_probe([self.OK, self.OK, self.OK])
        case, passed = server_parity.evaluate_errors(results)
        self.assertFalse(passed)
        self.assertEqual(case["cases"]["header-over-cap"]["status"], "fail")

    def test_the_probe_uses_the_short_parse_budget(self):
        # A parse answer is immediate; a stalled read must fail in seconds
        # rather than consuming the request budget.
        with mock.patch.object(server_parity.socket, "create_connection",
                               return_value=FakeSocket([])) as connect:
            server_parity.header_limit_requests(18181, 600.0, 65536)
        self.assertEqual(connect.call_args.kwargs["timeout"],
                         server_parity.INTERIM_TIMEOUT_S)


class LargePromptProbeTest(unittest.TestCase):
    def test_admitted_prompt_passes(self):
        with mock.patch.object(bench, "http_request",
                               return_value=(200, b'{"tokens":[],'
                                                  b'"finish_reason":"cancelled"}')
                               ) as request:
            result = server_parity.large_prompt_probe(18181, 262144, 5.0)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["http_status"], 200)
        self.assertGreater(result["body_bytes"], server_parity.LEGACY_BODY_CAP)
        self.assertEqual(result["timeout_ms"], server_parity.TIMEOUT_MS)
        self.assertIn(b"timeout_ms=1", request.call_args.args[2])

    def test_small_context_has_nothing_to_prove(self):
        self.assertIsNone(
            server_parity.large_prompt_probe(18181, 4096, 5.0))

    def test_old_cap_or_unserved_request_fails(self):
        with mock.patch.object(bench, "http_request",
                               return_value=(413, b"request body too large")):
            result = server_parity.large_prompt_probe(18181, 262144, 5.0)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["http_status"], 413)


REFUSED = (b"HTTP/1.1 503 Service Unavailable\r\n\r\n"
           b"too many connections\n")


class ConnectionLimitProbeTest(unittest.TestCase):
    def run_probe(self, extra_reply):
        held = [FakeSocket([]) for _ in range(4)]
        extra = FakeSocket([extra_reply])
        with mock.patch.object(server_parity.socket, "create_connection",
                               side_effect=held + [extra]):
            result, passed = server_parity.connection_limit_probe(18181, 4, 5.0)
        return held, result, passed

    def test_over_cap_is_refused(self):
        held, result, passed = self.run_probe(REFUSED)
        self.assertTrue(passed)
        self.assertEqual(result["http_status"], 503)
        # A silent held socket would be reclaimed by the idle timeout and free
        # the slot, so the probe occupies each one with a partial request.
        self.assertTrue(all(sock.sent for sock in held))
        # Every held connection is released, so the next leg starts clean.
        self.assertTrue(all(sock.closed for sock in held))

    def test_accepted_over_cap_fails(self):
        _, result, passed = self.run_probe(b"HTTP/1.1 200 OK\r\n\r\nok\n")
        self.assertFalse(passed)
        self.assertEqual(result["max_connections"], 4)


class EvaluateConnectionCountTest(unittest.TestCase):
    def test_the_refusal_is_counted(self):
        stats, passed = server_parity.evaluate_connection_count(
            {"connections_rejected": 0}, {"connections_rejected": 1})
        self.assertTrue(passed)
        self.assertEqual(stats["connections_rejected_delta"], 1)

    def test_an_extra_rejection_still_counts(self):
        # A handler thread from before the fill can still hold its slot, so the
        # refused socket may be a fill socket and the delta two. The leg is
        # about the count moving at all, not about which socket moved it.
        stats, passed = server_parity.evaluate_connection_count(
            {"connections_rejected": 0}, {"connections_rejected": 2})
        self.assertTrue(passed)
        self.assertEqual(stats["connections_rejected_delta"], 2)

    def test_uncounted_refusal_fails(self):
        # The 503 is there, but the accept loop never recorded it: /stats would
        # tell an operator nothing was refused.
        stats, passed = server_parity.evaluate_connection_count(
            {"connections_rejected": 0}, {"connections_rejected": 0})
        self.assertFalse(passed)
        self.assertEqual(stats["connections_rejected_delta"], 0)


class ExpectContinueProbeTest(unittest.TestCase):
    def run_probe(self, interim, reply, unsupported):
        with mock.patch.object(server_parity.socket, "create_connection",
                               side_effect=[FakeSocket([interim, reply]),
                                            FakeSocket([unsupported])]):
            return server_parity.expect_continue_probe(18181, "1,2", 1, 5.0)

    def test_interim_then_result(self):
        result, passed = self.run_probe(
            b"HTTP/1.1 100 Continue\r\n\r\n", SERVED_RESPONSE,
            b"HTTP/1.1 417 Expectation Failed\r\n\r\nunsupported Expect\n")
        self.assertTrue(passed)
        self.assertEqual(result["interim_status"], 100)
        self.assertEqual(result["http_status"], 200)
        self.assertEqual(result["unsupported"], 417)

    def test_missing_interim_fails(self):
        result, passed = self.run_probe(
            b"", SERVED_RESPONSE,
            b"HTTP/1.1 417 Expectation Failed\r\n\r\nunsupported Expect\n")
        self.assertFalse(passed)
        self.assertIsNone(result["interim_status"])

    def test_unsupported_expectation_must_be_417(self):
        result, passed = self.run_probe(
            b"HTTP/1.1 100 Continue\r\n\r\n", SERVED_RESPONSE,
            b"HTTP/1.1 400 Bad Request\r\n\r\nmalformed header\n")
        self.assertFalse(passed)
        self.assertEqual(result["unsupported"], 400)


RESPONSE_BODY = b'{"tokens":[1],"finish_reason":"max_tokens"}'


class KeepaliveProbeTest(unittest.TestCase):
    GENERATE_BODY = b'{"tokens":[1],"finish_reason":"max_tokens"}'
    SCORE_BODY = b'{"logprobs":[-0.1,-0.2],"total_logprob":-0.3}'
    BODIES = {"/generate": GENERATE_BODY, "/score": SCORE_BODY}

    @staticmethod
    def handler(body, length=True):
        response = mock.Mock()
        response.status = 200
        response.getheader.return_value = str(len(body)) if length else None
        response.read.return_value = body
        return response

    def run_probe(self, overrides=None, length=True):
        overrides = overrides or {}
        responses = [self.handler(overrides.get(path, self.BODIES[path]),
                                  length)
                     for path in server_parity.KEEPALIVE_ROUTES]
        with mock.patch.object(server_parity.socket, "create_connection",
                               return_value=FakeSocket([])), \
                mock.patch.object(server_parity.http.client, "HTTPResponse",
                                  side_effect=responses):
            return server_parity.keepalive_probe(18181, "1,2", 5.0)

    def test_routes_reuse_one_connection(self):
        result, passed = self.run_probe()
        self.assertTrue(passed)
        self.assertEqual(len(result["statuses"]),
                         len(server_parity.KEEPALIVE_ROUTES))

    def test_unframed_response_fails(self):
        result, passed = self.run_probe(length=False)
        self.assertFalse(passed)
        self.assertFalse(result["content_length"])

    def test_empty_generation_fails(self):
        _, passed = self.run_probe({"/generate": b'{"tokens":[]}'})
        self.assertFalse(passed)

    def test_empty_score_fails(self):
        _, passed = self.run_probe({"/score": b'{"logprobs":[]}'})
        self.assertFalse(passed)


class HttpVersionProbeTest(unittest.TestCase):
    # The contract, written out independently of HTTP_VERSION_CASES: a case
    # dropping out or flipping its policy must fail this table, not just pass
    # the probe against a fake server derived from the same constant.
    CONTRACT = {
        "http10-default": (b"HTTP/1.0", None, "close"),
        "http10-keep-alive": (b"HTTP/1.0", b"keep-alive", "keep-alive"),
        "http11-default": (b"HTTP/1.1", None, "keep-alive"),
        "http11-close": (b"HTTP/1.1", b"close", "close"),
        "generate-http10-default": (b"HTTP/1.0", None, "close"),
    }

    @staticmethod
    def reply(connection):
        return (b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                b"Content-Length: 3\r\nConnection: " + connection +
                b"\r\n\r\nok\n")

    def run_probe(self, policies):
        # One socket per case, in HTTP_VERSION_CASES order; FakeSocket returns
        # EOF once its chunks are drained, which is the close case's check.
        socks = []
        for connection, stays_open in policies:
            chunks = [self.reply(connection)]
            if stays_open:
                chunks.append(self.reply(b"close"))
            socks.append(FakeSocket(chunks))
        with mock.patch.object(server_parity.socket, "create_connection",
                               side_effect=socks):
            return server_parity.http_version_probe(18181, 5.0)

    def faithful(self):
        return [(b"keep-alive" if stays_open else b"close", stays_open)
                for *_, stays_open in server_parity.HTTP_VERSION_CASES]

    def test_the_case_table_matches_the_published_contract(self):
        published = {
            name: (version, connection,
                   "keep-alive" if stays_open else "close")
            for name, _, version, connection, stays_open
            in server_parity.HTTP_VERSION_CASES}
        self.assertEqual(published, self.CONTRACT)

    def test_each_version_keeps_its_policy_and_the_header_overrides_it(self):
        result, passed = self.run_probe(self.faithful())
        self.assertTrue(passed)
        self.assertEqual(set(result["cases"]), set(self.CONTRACT))

    def test_a_wrong_connection_header_fails(self):
        # HTTP/1.0 without an explicit keep-alive must say close; claiming
        # keep-alive is the client-visible half of the same mistake.
        policies = self.faithful()
        policies[0] = (b"keep-alive", False)
        result, passed = self.run_probe(policies)
        self.assertFalse(passed)
        self.assertEqual(result["cases"]["http10-default"]["status"], "fail")

    def test_a_connection_the_server_keeps_open_fails_the_close_case(self):
        # The header says close but the socket stays open: a client that
        # believes the header waits for an EOF that never comes.
        policies = self.faithful()
        policies[0] = (b"close", True)
        result, passed = self.run_probe(policies)
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["http10-default"]["closed"])

    def test_a_closed_connection_that_should_have_been_reused_fails(self):
        policies = self.faithful()
        policies[1] = (b"keep-alive", False)  # HTTP/1.0 + keep-alive
        result, passed = self.run_probe(policies)
        self.assertFalse(passed)
        self.assertEqual(result["cases"]["http10-keep-alive"]["status"], "fail")


class KeepaliveStatsTest(unittest.TestCase):
    def test_reuse_delta_is_pinned(self):
        record, passed = server_parity.stats_record(
            {"requests_reused": 4}, {"requests_reused": 6},
            {"requests_reused": len(server_parity.KEEPALIVE_ROUTES) - 1})
        self.assertTrue(passed)
        self.assertEqual(record["requests_reused_delta"], 2)

    def test_missing_reuse_fails(self):
        _, passed = server_parity.stats_record(
            {"requests_reused": 4}, {"requests_reused": 4},
            {"requests_reused": 2})
        self.assertFalse(passed)


class LiveSnapshotProbeTest(unittest.TestCase):

    def run_probe(self, stats):
        # Shrink the sampling window so the unit test does not block for the
        # production 2 s; the probe reads both constants at call time.
        with mock.patch.object(server_parity, "connect_generate",
                               return_value=FakeSocket([b""])), \
                mock.patch.object(server_parity, "socket"), \
                mock.patch.object(server_parity, "select") as fake_select, \
                mock.patch.object(server_parity.bench, "json_get_reused",
                                  return_value=stats), \
                mock.patch.object(server_parity, "read_socket",
                                  return_value=b""), \
                mock.patch.object(server_parity, "LIVE_SNAPSHOT_WINDOW_S",
                                  0.02), \
                mock.patch.object(server_parity, "LIVE_SNAPSHOT_INTERVAL_S", 0):
            fake_select.select.return_value = ([], [], [])
            return server_parity.live_snapshot_probe(18181, "1,2", 5.0)

    @staticmethod
    def balanced(active=1, completed=1):
        # completed + queue 1 + active = 3 = requests
        return telemetry_stats(requests=3, completed=completed, queue_depth=1,
                               active=active)

    def test_balanced_snapshots_pass(self):
        result, passed = self.run_probe(self.balanced())
        self.assertTrue(passed)
        self.assertGreaterEqual(result["samples"], 3)
        self.assertGreaterEqual(result["in_flight"], 3)
        self.assertEqual(result["deficit_samples"], 0)

    def test_surplus_is_recorded_not_failed(self):
        # An outcome written before `active` is released counts twice; that
        # ordering is what makes `active == 0` imply every outcome is visible.
        result, passed = self.run_probe(self.balanced(completed=2))
        self.assertTrue(passed)
        self.assertEqual(result["surplus_samples"], result["samples"])
        self.assertEqual(result["max_surplus"], 1)

    def test_unaccounted_request_fails(self):
        # requests 3 but only two buckets: the task is in neither queue nor active.
        result, passed = self.run_probe(self.balanced(active=0))
        self.assertFalse(passed)
        self.assertEqual(result["max_deficit"], 1)

    def test_idle_probe_fails(self):
        # No sample with a task in flight only re-runs the at-rest check.
        result, passed = self.run_probe(
            telemetry_stats(requests=3, completed=3, active=0))
        self.assertFalse(passed)
        self.assertEqual(result["in_flight"], 0)


class AdvertisedCapsTest(unittest.TestCase):
    MODEL = {"max_connections": 128, "max_concurrency": 1, "max_queued": 16,
             "max_header_bytes": 65536}

    def test_transport_executor_and_frame_are_split(self):
        caps, errors = server_parity.advertised_caps(self.MODEL)
        self.assertEqual(errors, [])
        self.assertEqual(caps, {"transport": 128,
                                "executor": {"max_concurrency": 1,
                                             "max_queued": 16},
                                "frame": {"max_header_bytes": 65536}})

    def test_malformed_caps_are_reported_not_fatal(self):
        model = dict(self.MODEL, max_queued=None, max_concurrency=True,
                     max_header_bytes="64k")
        caps, errors = server_parity.advertised_caps(model)
        self.assertEqual(len(errors), 3)
        self.assertIsNone(caps["frame"]["max_header_bytes"])


class ConfigEchoTest(unittest.TestCase):
    LAUNCHED = {"backend": "cpu", "prefill_chunk": 128,
                "max_concurrency": 1, "max_connections": 64}

    def test_matching_echo_passes(self):
        result, passed = server_parity.evaluate_config_echo(
            dict(self.LAUNCHED), self.LAUNCHED)
        self.assertTrue(passed)
        self.assertEqual(result["errors"], [])

    def test_a_dropped_flag_is_named(self):
        # The server started with --prefill-chunk 128 but reports 256: every
        # later cancellation probe would be sized against a chunk it does not
        # use, and nothing else in the readout would say so.
        model = dict(self.LAUNCHED, prefill_chunk=256)
        result, passed = server_parity.evaluate_config_echo(model,
                                                           self.LAUNCHED)
        self.assertFalse(passed)
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("prefill_chunk", result["errors"][0])

    def test_a_missing_field_is_a_mismatch(self):
        model = {key: value for key, value in self.LAUNCHED.items()
                 if key != "backend"}
        _, passed = server_parity.evaluate_config_echo(model, self.LAUNCHED)
        self.assertFalse(passed)

    def test_a_boolean_does_not_pass_as_one(self):
        # JSON `true == 1` in Python, so a server echoing `"prefill_chunk": true`
        # would otherwise look like the launched `1`.
        _, passed = server_parity.evaluate_config_echo(
            dict(self.LAUNCHED, prefill_chunk=True),
            dict(self.LAUNCHED, prefill_chunk=1))
        self.assertFalse(passed)


class RejectionTest(unittest.TestCase):
    CAPS = {"max_concurrency": 1, "max_queued": 16}

    @staticmethod
    def reply(status=503, body="server busy\n", admitted=16, head=True):
        return {"status": status, "body": body, "admitted": admitted,
                "head": head}

    @staticmethod
    def counted(requests=18, rejected=1):
        # The stats block rejection_probe embeds, from the same producer.
        stats, _ = server_parity.stats_record(
            {"requests": 0, "queue_rejected": 0},
            {"requests": requests, "queue_rejected": rejected},
            {"requests": 18, "queue_rejected": 1})
        return stats

    def evaluate(self, caps=None, fill_depth=16, active=1, reply=None,
                 stats=None):
        return server_parity.evaluate_rejection(
            self.CAPS if caps is None else caps, fill_depth, active,
            self.reply() if reply is None else reply,
            self.counted() if stats is None else stats)

    def test_a_full_queue_refuses_and_counts(self):
        result, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertEqual(result["stats"]["requests_delta"], 18)
        self.assertEqual(result["stats"]["queue_rejected_delta"], 1)

    def test_a_queue_that_never_filled_fails(self):
        # The extra request would have been the last queued one, not refused.
        _, passed = self.evaluate(fill_depth=15)
        self.assertFalse(passed)

    def test_an_active_count_off_the_cap_fails(self):
        _, passed = self.evaluate(active=2)
        self.assertFalse(passed)

    def test_an_uncounted_refusal_fails(self):
        # The client got its 503 but /stats never counted it: the request
        # would vanish from the reconciliation identity.
        _, passed = self.evaluate(stats=self.counted(rejected=0))
        self.assertFalse(passed)

    def test_a_cancelled_head_fails(self):
        # The refusal cancelled the generation that was already running; the
        # at-rest identity counts cancelled and completed alike.
        _, passed = self.evaluate(reply=self.reply(head=False))
        self.assertFalse(passed)

    def test_a_dropped_admitted_task_fails(self):
        # A refusal that improperly cancels work already queued is a real
        # regression even though the 503 itself is correct.
        _, passed = self.evaluate(reply=self.reply(admitted=15))
        self.assertFalse(passed)

    def test_accepting_the_task_past_the_cap_fails(self):
        _, passed = self.evaluate(reply=self.reply(status=200, body=""))
        self.assertFalse(passed)


class InterleavingTest(unittest.TestCase):
    """The leg must fail on a serial executor, not just pass on a parallel one."""

    LONG = [11, 12]
    SHORT = [21, 22]

    @staticmethod
    def reply(tokens=(), finish="max_tokens"):
        body = (b'{"tokens":[' + b",".join(str(t).encode() for t in tokens) +
                b'],"finish_reason":"' + finish.encode() + b'"}')
        return b"HTTP/1.1 200 OK\r\n\r\n" + body

    @staticmethod
    def stream(tokens):
        return b"".join(
            b'data: {"token":%d,"done":false}\n\n' % token
            for token in tokens) + b'data: {"finish_reason":"max_tokens"}\n\n'

    def evaluate(self, *, ttft=0.05, peak_active=2, long_tokens=None,
                 short_tokens=None, concurrency=2):
        probe = {
            "streams": {
                "long": self.reply(self.LONG if long_tokens is None
                                   else long_tokens),
                "short": self.stream(self.SHORT if short_tokens is None
                                     else short_tokens),
            },
            "ttft_s": ttft, "peak_active": peak_active, "long_s": 0.9,
        }
        return server_parity.evaluate_interleaving(
            probe, concurrency, {"long": self.LONG, "short": self.SHORT})

    def test_interleaved_streams_pass(self):
        result, passed = self.evaluate()
        self.assertTrue(passed)
        self.assertEqual(result["ttft_ms"], 50.0)
        self.assertTrue(result["long_still_running"])

    def test_a_short_request_that_never_answered_in_the_window_fails(self):
        # Serial execution answers the long request first: no first token
        # inside its lifetime, so the leg must fail even though both streams
        # match.
        result, passed = self.evaluate(ttft=None, peak_active=1)
        self.assertFalse(passed)
        self.assertFalse(result["long_still_running"])
        self.assertIsNone(result["ttft_ms"])

    def test_a_queued_short_request_fails_the_gauge(self):
        # `active` never reaching the cap means only one sequence was live:
        # the request was queued, not interleaved.
        _, passed = self.evaluate(peak_active=1)
        self.assertFalse(passed)

    def test_changed_tokens_fail(self):
        _, passed = self.evaluate(short_tokens=[21])
        self.assertFalse(passed)

    def test_a_failed_long_stream_fails(self):
        probe_reply = (b"HTTP/1.1 500 Internal Server Error\r\n\r\n"
                       b'{"tokens":[11,12],"finish_reason":"max_tokens"}')
        probe = {"streams": {"long": probe_reply,
                             "short": self.stream(self.SHORT)},
                 "ttft_s": 0.05, "peak_active": 2, "long_s": 0.9}
        _, passed = server_parity.evaluate_interleaving(
            probe, 2, {"long": self.LONG, "short": self.SHORT})
        self.assertFalse(passed)


class MixedTrafficTest(unittest.TestCase):
    """Every request kind must land in its own bucket, and no handoff may
    drop a task from the reconciliation identity."""

    @staticmethod
    def reply(tokens=(1, 2), finish="max_tokens"):
        body = (b'{"tokens":[' + b",".join(str(t).encode() for t in tokens) +
                b'],"finish_reason":"' + finish.encode() + b'"}')
        return b"HTTP/1.1 200 OK\r\n\r\n" + body

    @staticmethod
    def score(cancelled=False):
        body = (b'{"logprobs":[0.5],"cancelled":true}'
                if cancelled else b'{"logprobs":[0.5]}')
        return b"HTTP/1.1 200 OK\r\n\r\n" + body

    @staticmethod
    def group(n=2, finish="max_tokens"):
        rows = b",".join(b'{"tokens":[1],"finish_reason":"' +
                         finish.encode() + b'"}' for _ in range(n))
        return b"HTTP/1.1 200 OK\r\n\r\n" + b'{"results":[' + rows + b"]}"

    def probe(self, *, replies=None, statuses=None, deficit_samples=0):
        bodies = ([b"tokens=1,2&max_new_tokens=8"] * 2
                  + [b"tokens=1,2&max_new_tokens=8&n=2&temperature=1"]
                  + [b"tokens=1,2&continuation=3,4"])
        return {
            "long": b"".join(b'data: {"token":%d,"done":false}\n\n' % token
                             for token in
                             range(server_parity.MIXED_LONG_MAX_NEW_TOKENS))
                   + b'data: {"finish_reason":"max_tokens"}\n\n',
            "bodies": bodies,
            "replies": replies or [self.reply(), self.reply(), self.group(),
                                   self.score()],
            "deficit_samples": deficit_samples,
            "max_deficit": deficit_samples,
            "peak_active": 2, "peak_queue": 3, "samples": 12,
            "before": self.counters(0, 0, 0, 0, 0),
            "after": self.counters(5, 4, 4, 1, 1),
        }

    @staticmethod
    def counters(requests, generations, completed, scores, score_completed):
        return {"requests": requests, "generations": generations,
                "completed": completed, "scores": scores,
                "score_completed": score_completed, "cancelled": 0,
                "failed": 0}

    def test_a_mixed_window_passes(self):
        result, passed = server_parity.evaluate_mixed_traffic(self.probe())
        self.assertTrue(passed)
        self.assertEqual(result["queued_kinds"],
                         {"plain": 2, "group": 1, "score": 1})
        self.assertEqual(result["stats"]["generations_delta"], 4)

    def test_a_handoff_that_drops_a_task_fails(self):
        # A task missing from every bucket is the one thing the identity is
        # for; only the handoff between the two executors can do it.
        _, passed = server_parity.evaluate_mixed_traffic(
            self.probe(deficit_samples=1))
        self.assertFalse(passed)

    def test_an_unanswered_request_fails(self):
        _, passed = server_parity.evaluate_mixed_traffic(
            self.probe(replies=[
                self.reply(finish="cancelled"), self.reply(),
                self.group(), self.score()]))
        self.assertFalse(passed)

    def test_a_cancelled_score_fails(self):
        _, passed = server_parity.evaluate_mixed_traffic(
            self.probe(replies=[self.reply(), self.reply(), self.group(),
                                self.score(cancelled=True)]))
        self.assertFalse(passed)

    def test_a_group_batch_of_the_wrong_size_fails(self):
        _, passed = server_parity.evaluate_mixed_traffic(
            self.probe(replies=[self.reply(), self.reply(),
                                self.group(n=1), self.score()]))
        self.assertFalse(passed)

    def test_a_kind_in_the_wrong_bucket_fails(self):
        # The /score was counted as a generation: every request was answered,
        # but the accounting no longer says what ran.
        probe = self.probe()
        probe["after"] = self.counters(5, 5, 5, 0, 0)
        _, passed = server_parity.evaluate_mixed_traffic(probe)
        self.assertFalse(passed)


class StreamFrameProbeTest(unittest.TestCase):
    PROMPT = 64

    def handler(self, content_type="text/event-stream", connection="close",
                length=None, events=server_parity.STREAM_FRAME_TOKENS,
                finish="max_tokens", timings=None):
        if timings is None:
            timings = {"prompt_n": 0, "cache_n": self.PROMPT}
        body = b"".join(b'data: {"token":%d,"done":false}\n\n' % token
                        for token in range(events))
        body += (b'data: {"finish_reason":"' + finish.encode() +
                 b'","timings":' + json.dumps(timings).encode() + b'}\n\n')
        response = mock.Mock()
        response.status = 200
        response.read.return_value = body
        response.getheader.side_effect = {
            "Content-Type": content_type,
            "Connection": connection,
            "Content-Length": None if length is None else str(length),
        }.get
        return response

    def run_probe(self, response, reused=None):
        if reused is None:
            reused = self.PROMPT
        with mock.patch.object(server_parity, "connect_generate",
                               return_value=FakeSocket([])), \
                mock.patch.object(server_parity.http.client, "HTTPResponse",
                                  return_value=response):
            raw = server_parity.stream_frame_probe(18181, "1,2", 5.0)
        return server_parity.evaluate_stream_frame(raw, self.PROMPT, reused)

    def test_event_stream_frame_passes(self):
        result, passed = self.run_probe(self.handler())
        self.assertTrue(passed)
        self.assertIsNone(result["content_length"])
        self.assertEqual(result["connection"], "close")
        self.assertTrue(result["reuse_covered"])

    def test_content_length_fails(self):
        result, passed = self.run_probe(self.handler(length=100))
        self.assertFalse(passed)
        self.assertFalse(result["frame_passed"])

    def test_keep_alive_fails(self):
        result, passed = self.run_probe(self.handler(connection="keep-alive"))
        self.assertFalse(passed)
        self.assertFalse(result["frame_passed"])

    def test_wrong_media_type_fails(self):
        result, passed = self.run_probe(
            self.handler(content_type="application/json"))
        self.assertFalse(passed)
        self.assertFalse(result["frame_passed"])

    def test_stream_without_finish_event_fails(self):
        response = self.handler()
        response.read.return_value = b'data: {"token":1}\n\n'
        result, passed = self.run_probe(response)
        self.assertFalse(passed)
        self.assertFalse(result["frame_passed"])

    def test_a_stream_that_ends_cancelled_is_not_a_completed_frame(self):
        # The probe sends no deadline, so a cancelled finish means the request
        # did not run to its budget; a correctly framed, truncated stream is
        # still a failing leg.
        result, passed = self.run_probe(self.handler(finish="cancelled"))
        self.assertFalse(passed)
        self.assertFalse(result["frame_passed"])

    def test_a_partial_prompt_account_fails(self):
        # The stream runs to its budget, so the prompt must be accounted whole.
        result, passed = self.run_probe(
            self.handler(timings={"prompt_n": 32, "cache_n": 0}))
        self.assertFalse(passed)
        self.assertTrue(result["frame_passed"])
        self.assertFalse(result["reuse_covered"])

    def test_a_reported_hit_must_match_the_window(self):
        _, passed = self.run_probe(self.handler(), reused=0)
        self.assertFalse(passed)

    def test_a_transport_failure_still_reports_the_shape(self):
        # The readout must keep every fact the contract requires, and carry
        # the transport's reason rather than a null one.
        with mock.patch.object(server_parity, "connect_generate",
                               side_effect=ConnectionResetError("reset")):
            raw = server_parity.stream_frame_probe(18181, "1,2", 5.0)
        result, passed = server_parity.evaluate_stream_frame(
            raw, self.PROMPT, self.PROMPT)
        self.assertFalse(passed)
        self.assertIsNotNone(result["error"])
        self.assertIsNone(result["http_status"])
        self.assertFalse(result["frame_passed"])
        self.assertFalse(result["reuse_covered"])


class PipelineProbeTest(unittest.TestCase):
    PROMPT = 64
    TOKENS = [7, 8, 9, 10]

    @staticmethod
    def head(length):
        return ("HTTP/1.1 200 OK\r\nContent-Length: %d\r\n"
                "Connection: keep-alive\r\n\r\n" % length).encode()

    def generate(self, prompt_n=0, cache_n=None, tokens=None):
        tokens = self.TOKENS if tokens is None else tokens
        payload = {"tokens": tokens, "finish_reason": "max_tokens",
                   "timings": {"prompt_n": prompt_n,
                               "cache_n": self.PROMPT if cache_n is None
                               else cache_n,
                               "decode_steps": len(tokens) - 1}}
        return json.dumps(payload).encode()

    def body(self, payload):
        return self.head(len(payload)) + payload

    def probe(self, generate=None, middle=server_parity.HEALTH_BODY,
              third=None):
        generate = self.generate() if generate is None else generate
        return {"responses": [self.reply(payload) for payload in (
            generate, middle, generate if third is None else third)]}

    @staticmethod
    def reply(payload):
        return {"status": 200, "content_length": len(payload),
                "connection": "keep-alive", "payload": payload}

    def before(self):
        return {key: 0 for key in self.AFTER}

    def after(self, **changes):
        return dict(self.AFTER, **changes)

    AFTER = {"requests": 2, "requests_reused": 1, "generations": 2,
             "completed": 2, "cancelled": 0, "failed": 0,
             "prefill_cache_hits": 2, "prefill_cache_misses": 0}

    def evaluate(self, probe, reused=None, after=None, reference=None):
        # Both requests replay one cached prompt, so the window moved the reuse
        # of two prompts -- not one.
        return server_parity.evaluate_pipeline(
            probe, self.TOKENS if reference is None else reference,
            self.PROMPT, 2 * self.PROMPT if reused is None else reused,
            self.before(), after or self.after())

    def test_three_replies_are_split_by_length(self):
        # The replies arrive in one read, split only by Content-Length, and
        # the second request is in the buffer before the first is answered.
        generate = self.body(self.generate())
        sock = FakeSocket([generate + self.body(server_parity.HEALTH_BODY)
                           + generate[:40],
                           generate[40:]])
        with mock.patch.object(server_parity.socket, "create_connection",
                               return_value=sock):
            probe = server_parity.pipeline_probe(18181, "1,2", 4, 5.0)
        result, passed = self.evaluate(probe)
        self.assertTrue(passed, result)
        self.assertEqual(len(probe["responses"]), 3)
        self.assertEqual(sock.sent.count(b"POST /generate"), 2)
        self.assertIn(server_parity.HEALTH_REQUEST, sock.sent)

    def test_a_reordered_health_reply_fails(self):
        _, passed = self.evaluate(self.probe(middle=b"no\n"))
        self.assertFalse(passed)

    def test_an_unframed_reply_fails(self):
        probe = self.probe()
        probe["responses"][1]["content_length"] = None
        _, passed = self.evaluate(probe)
        self.assertFalse(passed)

    def test_a_closing_reply_fails(self):
        probe = self.probe()
        probe["responses"][2]["connection"] = "close"
        _, passed = self.evaluate(probe)
        self.assertFalse(passed)

    def test_a_forwarded_prompt_on_a_cached_replay_fails(self):
        # The parity prompt is in the cache; reporting it as forwarded prices a
        # prefill the engine skipped.
        result, passed = self.evaluate(self.probe(
            generate=self.generate(prompt_n=self.PROMPT, cache_n=0)))
        self.assertFalse(passed)
        self.assertFalse(result["cases"]["generate0"]["reuse_covered"])

    def test_a_window_that_did_not_move_the_report_fails(self):
        _, passed = self.evaluate(self.probe(), reused=0)
        self.assertFalse(passed)

    def test_streams_are_held_to_the_cli_reference(self):
        # Comparing the two replies with each other would accept one broken
        # adoption that answered the same wrong stream twice.
        _, passed = self.evaluate(self.probe(), reference=[7, 8, 9, 1])
        self.assertFalse(passed)

    def test_one_reply_differing_from_the_other_fails(self):
        _, passed = self.evaluate(self.probe(
            third=self.generate(tokens=[7, 8, 9])))
        self.assertFalse(passed)

    def test_an_uncounted_request_fails(self):
        _, passed = self.evaluate(self.probe(), after=self.after(requests=3))
        self.assertFalse(passed)

    def test_a_transport_failure_still_reports_the_shape(self):
        with mock.patch.object(server_parity.socket, "create_connection",
                               side_effect=ConnectionResetError("gone")):
            probe = server_parity.pipeline_probe(18181, "1,2", 4, 5.0)
        result, passed = self.evaluate(probe)
        self.assertFalse(passed)
        self.assertIsNotNone(result["error"])
        self.assertEqual(result["responses"], [])


class PendingRequestProbeTest(unittest.TestCase):
    def run_probe(self, chunks):
        sleep = mock.patch.object(server_parity.time, "sleep",
                                  return_value=None)
        with mock.patch.object(server_parity.socket, "create_connection",
                               return_value=FakeSocket(chunks)), sleep as slept:
            result = server_parity.pending_request_probe(18181, 1000, 5.0)
        return result, slept.call_args.args[0]

    def test_a_client_that_waits_is_answered(self):
        # The header block is the frame boundary: the answer is keep-alive.
        (result, _), waited = self.run_probe([b"HTTP/1.1 200 OK\r\n\r\n"])
        self.assertEqual(result["http_status"], 200)
        # The wait is what gives the leg its power: the probe must actually
        # wait past the advertised timeout it was given, not skip the sleep.
        self.assertEqual(waited, (1000 + server_parity.PENDING_DELAY_SLACK_MS)
                         / 1000.0)

    def test_a_hang_up_before_the_request_fails(self):
        # What polling with a zero timeout produced: EOF with no response.
        (_, passed), _ = self.run_probe([b""])
        self.assertFalse(passed)


class IdleReclaimProbeTest(unittest.TestCase):
    def run_probe(self, silent_chunks, after_chunks, timeout_ms=1000):
        socks = [FakeSocket(silent_chunks), FakeSocket(after_chunks)]
        with mock.patch.object(server_parity.socket, "create_connection",
                               side_effect=socks):
            return server_parity.idle_reclaim_probe(18181, timeout_ms, 5.0)

    def test_both_idle_paths_close(self):
        result, passed = self.run_probe([], [SERVED_RESPONSE, b""])
        self.assertTrue(passed)
        self.assertEqual(result["http_status"], 200)

    def test_connection_held_past_timeout_fails(self):
        # Bytes after the advertised timeout mean the slot is still held.
        _, passed = self.run_probe([], [SERVED_RESPONSE, b"GET /health"])
        self.assertFalse(passed)

    def test_silent_socket_with_trailing_bytes_fails(self):
        _, passed = self.run_probe([b"HTTP/1.1 200 OK\r\n\r\n"],
                                   [SERVED_RESPONSE, b""])
        self.assertFalse(passed)


class ChatTokensTest(unittest.TestCase):
    VOCAB = 1000

    def test_cases(self):
        cases = (
            ({"im_start_token": 10, "im_end_token": 11}, True),
            # An id past the vocab cannot be sent by a token-ID client.
            ({"im_start_token": 1000, "im_end_token": 11}, False),
            # Half-configured pairs leave a turn unrenderable.
            ({"im_start_token": 10, "im_end_token": -1}, False),
            # Neither marker: the model simply has no chat surface.
            ({"im_start_token": -1, "im_end_token": -1}, True),
            # Equal ids make render and stop indistinguishable.
            ({"im_start_token": 10, "im_end_token": 10}, False),
            # Missing block is a contract violation, not "no chat surface".
            (None, False),
        )
        for chat, expected in cases:
            with self.subTest(chat=chat):
                _, passed = server_parity.evaluate_chat_tokens(chat, self.VOCAB)
                self.assertEqual(passed, expected)


class ServerIdentityTest(unittest.TestCase):
    # What the gate measured from the binary file itself.
    MEASURED = {"build_commit": "a" * 40, "build_dirty": False}

    def evaluate(self, build):
        return server_parity.evaluate_server_identity({"build": build},
                                                      self.MEASURED)

    def test_matching_build_passes(self):
        self.assertTrue(self.evaluate({"commit": "a" * 40,
                                       "dirty": False})[1])

    def test_other_commit_fails(self):
        self.assertFalse(self.evaluate({"commit": "b" * 40,
                                        "dirty": False})[1])

    def test_dirty_flag_must_match(self):
        self.assertFalse(self.evaluate({"commit": "a" * 40,
                                        "dirty": True})[1])

    def test_missing_build_block_fails(self):
        result, passed = server_parity.evaluate_server_identity({},
                                                                self.MEASURED)
        self.assertFalse(passed)
        self.assertEqual(result["status"], "fail")


class ErrorRequestsTest(unittest.TestCase):
    def test_transport_error_recorded(self):
        with mock.patch.object(bench, "http_request",
                               side_effect=TimeoutError("slow")):
            results = server_parity.error_requests(18181, 600.0, 100, 4096,
                                                   LIMITS)
        self.assertEqual(len(results), len(server_parity.error_checks(
            100, 4096, LIMITS)))
        self.assertIsNone(results[0]["http_status"])
        self.assertIn("transport error", results[0]["body"])

    def test_short_probe_timeout(self):
        with mock.patch.object(bench, "http_request",
                               return_value=(400, b"x")) as request:
            server_parity.error_requests(18181, 600.0, 100, 4096, LIMITS)
        self.assertEqual(request.call_args.args[1], 10.0)


class EvaluateErrorsTest(unittest.TestCase):
    def test_status_and_message_must_match(self):
        results = [
            {"name": "a", "http_status": 400, "expected": 400,
             "expected_error": "bad", "body": "bad request"},
            {"name": "b", "http_status": 400, "expected": 400,
             "expected_error": "bad", "body": "something else"},
            {"name": "c", "http_status": None, "expected": 400,
             "expected_error": "bad", "body": "transport error"},
        ]
        result, passed = server_parity.evaluate_errors(results)
        self.assertFalse(passed)
        self.assertEqual(result["cases"]["a"]["status"], "pass")
        self.assertEqual(result["cases"]["b"]["status"], "fail")
        self.assertEqual(result["cases"]["c"]["status"], "fail")
        self.assertEqual(result["cases"]["b"]["body"], "something else")


class EvaluateTerminationStepsTest(unittest.TestCase):
    """The response's decode counter must match the tokens it returned."""

    TOKENS = [1, 2, 3]

    def evaluate(self, results, expected, reused=None):
        if reused is None:
            reused = termination_reuse(results)
        return server_parity.evaluate_termination(
            results, expected, TERMINATION_PROMPT_N, reused)

    def test_three_tokens_mean_two_decode_steps(self):
        results = termination_results(self.TOKENS)
        result, passed = self.evaluate(results, self.TOKENS)
        self.assertTrue(passed)
        self.assertEqual(result["cases"]["stream/stop"]["decode_steps"], 2)

    def test_a_full_budget_report_fails(self):
        # The terminal token is sampled, not decoded: reporting the budget
        # would describe one decode the engine never ran.
        results = termination_results(self.TOKENS, decode_steps=3)
        result, passed = self.evaluate(results, self.TOKENS)
        self.assertFalse(passed)
        self.assertEqual(result["cases"]["stream/stop"]["status"], "fail")

    def test_a_missing_counter_fails(self):
        # `timings` is part of every response; dropping the counter is a
        # violation, not something to skip the comparison for.
        results = {
            key: server_parity.GenerateSummary(list(self.TOKENS), reason)
            for key, reason in ((f"{t}/{c}", r) for t, _, _ in
                                server_parity.TERMINATION_TRANSPORTS
                                for c, r in TERMINATION_FINISH.items())}
        _, passed = self.evaluate(results, self.TOKENS)
        self.assertFalse(passed)

    def test_speculative_counts_its_own_drafts(self):
        # Speculative decode reports draft attempts, and the response carries
        # that counter separately; the two must agree.
        results = termination_results(self.TOKENS, decode_steps=0)
        results["speculative/stop"] = server_parity.GenerateSummary(
            list(self.TOKENS), "stop", 5, 4, 2, 0, TERMINATION_PROMPT_N)
        _, passed = self.evaluate(results, self.TOKENS)
        self.assertFalse(passed)

    def test_speculative_agreement_passes(self):
        # A different unit is fine as long as the response agrees with itself:
        # plain transports still match their tokens, speculative ones match
        # their own draft counter.
        results = {}
        for transport, _, speculative in server_parity.TERMINATION_TRANSPORTS:
            steps = 5 if speculative else len(self.TOKENS) - 1
            for case, reason in TERMINATION_FINISH.items():
                results[f"{transport}/{case}"] = server_parity.GenerateSummary(
                    list(self.TOKENS), reason, steps,
                    steps if speculative else None,
                    steps // 2 if speculative else None, 0,
                    TERMINATION_PROMPT_N)
        _, passed = self.evaluate(results, self.TOKENS)
        self.assertTrue(passed)


class EvaluateSamplesTest(unittest.TestCase):
    PROMPT = 4
    MAX_NEW = 2

    @classmethod
    def group(cls, streams, prompt_n=0, cache_n=4, predicted_n=None,
              decode_steps=2):
        # Same number the evaluator derives from the streams, so a case that
        # means to test the prompt rule does not fail on the counter rule first.
        return server_parity.GroupSample(
            streams, prompt_n, cache_n,
            predicted_n if predicted_n is not None
            else len(streams) * cls.MAX_NEW, decode_steps)

    def evaluate(self, group, cli=None, reused=None):
        """By default the request's cache lookup moved the reuse its response
        reports, so tests about the other rules are not tripped by this one."""
        return server_parity.evaluate_samples(
            group, cli if cli is not None else group.streams, self.PROMPT,
            group.cache_n if reused is None else reused)

    def test_all_samples_must_match(self):
        result, passed = self.evaluate(self.group([[1, 2], [3, 4]]))
        self.assertTrue(passed)
        self.assertEqual(result["candidates"][1]["status"], "pass")

    def test_mismatch_fails(self):
        result, passed = self.evaluate(self.group([[1, 2], [3, 4]]),
                                       [[1, 2], [3, 9]])
        self.assertFalse(passed)
        self.assertEqual(result["candidates"][1]["matched_prefix"], 1)

    def test_prompt_work_is_reported_once_not_per_sample(self):
        # A driver that re-prefilled the prompt for each sample would report
        # n * the prompt; the group is one request with one prompt.
        result, passed = self.evaluate(self.group([[1, 2], [3, 4]],
                                                  cache_n=self.PROMPT * 2))
        self.assertFalse(passed)
        self.assertEqual(result["timings"]["status"], "fail")

    def test_a_per_sample_prefill_reports_n_copies(self):
        # cache_n alone covered the prompt, so the extra copy is prompt_n.
        result, passed = self.evaluate(self.group([[1, 2], [3, 4]],
                                                  prompt_n=self.PROMPT * 2,
                                                  cache_n=0))
        self.assertFalse(passed)
        self.assertEqual(result["timings"]["status"], "fail")

    def test_missing_prompt_counts_fail(self):
        result, passed = self.evaluate(
            server_parity.GroupSample([[1, 2], [3, 4]]))
        self.assertFalse(passed)
        self.assertEqual(result["timings"]["status"], "fail")

    def test_predicted_counts_must_sum_every_sample(self):
        # predicted_n is documented as "each sample's token count, summed";
        # reporting one sample's worth hides a dropped sample's decode.
        result, passed = self.evaluate(
            self.group([[1, 2], [3, 4]], predicted_n=self.MAX_NEW))
        self.assertFalse(passed)
        self.assertEqual(result["timings"]["status"], "fail")

    def test_the_prompt_reuse_must_be_the_one_this_request_moved(self):
        # The group re-sends the cached parity prompt, so a response reporting
        # the whole prompt as forwarded covers the sum while describing a
        # prefill the cache skipped.
        group = self.group([[1, 2], [3, 4]], cache_n=self.PROMPT)
        result, passed = self.evaluate(group, reused=0)
        self.assertFalse(passed)
        self.assertFalse(result["timings"]["reuse_covered"])
        result, passed = self.evaluate(
            self.group([[1, 2], [3, 4]], prompt_n=self.PROMPT, cache_n=0),
            reused=self.PROMPT)
        self.assertFalse(passed)
        self.assertFalse(result["timings"]["reuse_covered"])

    def test_a_missing_decode_step_count_fails(self):
        result, passed = self.evaluate(
            self.group([[1, 2], [3, 4]], decode_steps=None))
        self.assertFalse(passed)
        self.assertEqual(result["timings"]["status"], "fail")


class EvaluateScoresTest(unittest.TestCase):
    def test_exact_f32_passes(self):
        result, passed = server_parity.evaluate_scores(
            [-1.00000001, -2.0], [-1.0, -2.0])
        self.assertTrue(passed)
        self.assertEqual(result["max_abs_diff"], 0.0)

    def test_real_difference_or_length_fails(self):
        _, passed = server_parity.evaluate_scores([-1.0], [-1.1])
        self.assertFalse(passed)
        _, passed = server_parity.evaluate_scores([-1.0, -2.0], [-1.0])
        self.assertFalse(passed)


PROMPT_TOKENS = 4


def score_run(logprobs, *, prompt_n=0, cache_n=PROMPT_TOKENS,
              scored_n=None, forwarded_n=None) -> server_parity.ScoreRun:
    """One /score request: by default it reports the counters a completed
    request must report -- every token scored, all but each continuation's
    first forwarded, the whole prompt served from the cache."""
    runs = [list(values) for values in logprobs]
    returned = sum(len(values) for values in runs)
    return server_parity.ScoreRun(
        runs, prompt_n, cache_n,
        returned if scored_n is None else scored_n,
        returned - len(runs) if forwarded_n is None else forwarded_n)


def score_single(logprobs, **overrides) -> server_parity.ScoreRun:
    return score_run([logprobs], **overrides)


class EvaluateScoreRunTest(unittest.TestCase):
    def evaluate(self, singles, batch, cli, reused=None, batch_reused=None):
        """By default each request's cache lookup moved the reuse its response
        reports, so tests about the other rules are not tripped by this one."""
        if reused is None:
            reused = {index: sample.cache_n
                      for index, sample in enumerate(singles)}
        if batch_reused is None and batch is not None:
            batch_reused = batch.cache_n
        return server_parity.evaluate_score_run(singles, batch, cli,
                                                PROMPT_TOKENS, reused,
                                                batch_reused)

    def test_all_candidates_match_cli(self):
        singles = [score_single([-1.0, -2.0]), score_single([-3.0, -4.0])]
        cli = [[-1.0, -2.0], [-3.0, -4.0]]
        result, passed = self.evaluate(
            singles, score_run([[-1.0, -2.0], [-3.0, -4.0]]), cli)
        self.assertTrue(passed)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["candidates"][1]["single"]["status"], "pass")
        self.assertEqual(result["candidates"][1]["batch"]["status"], "pass")
        # Two continuations of two tokens score four and forward two rows:
        # each continuation's first token comes from the prompt logits.
        self.assertEqual(result["batch_counters"]["scored_n"], 4)
        self.assertEqual(result["batch_counters"]["forwarded_n"], 2)

    def test_batch_mismatch_fails(self):
        singles = [score_single([-1.0, -2.0]), score_single([-3.0, -4.0])]
        cli = [[-1.0, -2.0], [-3.0, -4.0]]
        result, passed = self.evaluate(
            singles, score_run([[-1.0, -2.0], [-3.0, -4.5]]), cli)
        self.assertFalse(passed)
        self.assertEqual(result["candidates"][1]["batch"]["status"], "fail")

    def test_single_and_batch_are_both_anchored_to_cli(self):
        singles = [score_single([-1.0, -2.0]), score_single([-3.0, -4.0])]
        cli = [[-1.0, -2.0], [-3.0, -4.5]]
        result, passed = self.evaluate(
            singles, score_run([[-1.0, -2.0], [-3.0, -4.0]]), cli)
        self.assertFalse(passed)
        self.assertEqual(result["candidates"][1]["single"]["status"], "fail")
        self.assertEqual(result["candidates"][1]["batch"]["status"], "fail")

    def test_the_prompt_reuse_must_be_the_one_this_request_moved(self):
        # Each /score re-sends the cached parity prompt; a response reporting a
        # full prefill covers the sum while describing work the cache skipped.
        lied = score_single([-1.0, -2.0], prompt_n=PROMPT_TOKENS, cache_n=0)
        result, passed = self.evaluate([lied], None, [[-1.0, -2.0]],
                                       reused={0: PROMPT_TOKENS})
        self.assertFalse(passed)
        self.assertFalse(result["candidates"][0]["counters"]["reuse_covered"])

    def test_single_candidate_without_batch(self):
        result, passed = self.evaluate(
            [score_single([-1.0, -2.0])], None, [[-1.0, -2.0]])
        self.assertTrue(passed)
        self.assertIsNone(result["candidates"][0]["batch"])

    def test_score_counters_must_cover_the_work(self):
        # Each continuation's first token is scored from the prompt logits and
        # never forwarded, and the prompt is served once for the whole request.
        # Each case misreports one counter on one of the two shapes.
        honest_single = score_single([-1.0, -2.0])
        honest_batch = score_run([[-1.0, -2.0], [-3.0, -4.0]])
        cases = (
            # A single continuation forwards one row, not two.
            ("single", score_single([-1.0, -2.0], forwarded_n=2),
             honest_batch),
            # A batch must not claim a row per continuation's first token.
            ("batch", honest_single,
             score_run([[-1.0, -2.0], [-3.0, -4.0]], forwarded_n=4)),
            # scored_n covers every token it returned, not one candidate's.
            ("single", score_single([-1.0, -2.0], scored_n=1), honest_batch),
            ("batch", honest_single,
             score_run([[-1.0, -2.0], [-3.0, -4.0]], scored_n=2)),
            # The prompt is covered once, by forwarding or by the cache.
            ("single", score_single([-1.0, -2.0], cache_n=0), honest_batch),
            ("batch", honest_single,
             score_run([[-1.0, -2.0], [-3.0, -4.0]], cache_n=3)),
            # A response that reports no counters at all is not honest either;
            # this is the case a cancelled prompt leaves behind, which the leg
            # must never see because server_scores rejects a cancelled result.
            ("single", server_parity.ScoreRun([[-1.0, -2.0]]), honest_batch),
        )
        for where, singular, batched in cases:
            result, passed = self.evaluate([singular], batched, [[-1.0, -2.0]])
            self.assertFalse(passed, where)
            reported = (result["batch_counters"] if where == "batch"
                        else result["candidates"][0]["counters"])
            self.assertEqual(reported["status"], "fail", where)


def transport_sample(tokens, *, prompt_n=PROMPT_TOKENS, cache_n=0,
                     drafts=None, accepted=None) -> server_parity.ServerSample:
    """One transport's answer to a PROMPT_TOKENS-token request: by default it
    forwarded the whole prompt and reported a counter consistent with its own
    tokens (or, when speculative, with its draft count), which is what a
    complete leg reports."""
    return server_parity.ServerSample(
        tokens, drafts, accepted, prompt_n, cache_n,
        len(tokens) - 1 if drafts is None else drafts)


class StatsAroundTest(unittest.TestCase):
    def test_reports_the_reuse_the_request_moved(self):
        before = {"prefill_cache_reused_tokens": 64}
        after = {"prefill_cache_reused_tokens": 128, "other": 9}
        with mock.patch.object(server_parity, "read_stats",
                               return_value=after):
            result, reused, cursor = server_parity.stats_around(
                18181, 5.0, before, lambda: "answer")
        self.assertEqual(result, "answer")
        self.assertEqual(reused, 64)
        # The snapshot is handed on, so the next probe needs no read of its own.
        self.assertIs(cursor, after)


class EvaluateSpeculativeStatsTest(unittest.TestCase):
    BEFORE = {"speculative_generations": 1, "speculative_drafts": 3,
              "speculative_accepted": 1}
    REPORTED = [(3, 1), (2, 1)]

    def make(self, **overrides):
        after = dict(self.BEFORE)
        expected = {"speculative_generations": len(self.REPORTED),
                    "speculative_drafts": 5, "speculative_accepted": 2}
        after.update({key: after[key] + value
                      for key, value in expected.items()})
        after.update(overrides)
        return after

    def test_the_counters_must_match_the_responses(self):
        result, passed = server_parity.evaluate_speculative_stats(
            self.BEFORE, self.make(), self.REPORTED)
        self.assertTrue(passed)
        self.assertEqual(result["expected_drafts"], 5)
        self.assertEqual(result["speculative_drafts_delta"], 5)

    def test_a_data_driven_mismatch_fails(self):
        # Each counter is checked against the responses, not just against /stats
        # being self-consistent: a dropped attempt, a phantom run, and an
        # accepted count the driver never reported each fail on their own.
        expected = {"speculative_generations": 2, "speculative_drafts": 5,
                    "speculative_accepted": 2}
        for key, delta in expected.items():
            after = self.make()
            after[key] = self.BEFORE[key] + delta + 1
            _, passed = server_parity.evaluate_speculative_stats(
                self.BEFORE, after, self.REPORTED)
            self.assertFalse(passed, key)


class EvaluateTransportsTest(unittest.TestCase):
    def evaluate(self, samples, mtp_modes=set(), reused=None):
        """By default each request's cache counter is the reuse its response
        reports, so tests about the other rules are not tripped by this one;
        the reuse tests pass the counter the run actually moved."""
        if reused is None:
            reused = {name: sample.cache_n for name, sample in samples.items()}
        return server_parity.evaluate_transports(
            samples, [1, 2, 3], 3, mtp_modes, PROMPT_TOKENS, reused)

    def test_both_transports_must_match(self):
        samples = {
            "nonstream": transport_sample([1, 2, 3]),
            "stream": transport_sample([1, 2, 3]),
        }
        modes, passed = self.evaluate(samples)
        self.assertTrue(passed)
        self.assertEqual(modes["stream"]["status"], "pass")

    def test_one_mismatch_fails_the_gate(self):
        samples = {
            "nonstream": transport_sample([1, 2, 3]),
            "stream": transport_sample([1, 9, 3]),
        }
        modes, passed = self.evaluate(samples)
        self.assertFalse(passed)
        self.assertEqual(modes["stream"]["matched_prefix"], 1)
        self.assertEqual(modes["stream"]["status"], "fail")

    def test_speculative_requires_draft_counters(self):
        samples = {"speculative": transport_sample([1, 2, 3])}
        _, passed = self.evaluate(samples, {"speculative"})
        self.assertFalse(passed)
        samples["speculative"] = transport_sample([1, 2, 3], drafts=4,
                                                  accepted=2)
        modes, passed = self.evaluate(samples, {"speculative"})
        self.assertTrue(passed)
        self.assertEqual(modes["speculative"]["speculative_drafts"], 4)

    def test_a_plain_transport_must_not_report_drafts(self):
        # The draft counters exist only on the MTP driver's path; a plain
        # response carrying them means the server ran the wrong driver.
        samples = {"nonstream": transport_sample([1, 2, 3], drafts=2,
                                                 accepted=1)}
        modes, passed = self.evaluate(samples)
        self.assertFalse(passed)
        self.assertFalse(modes["nonstream"]["drafts_covered"])

    def test_a_drafted_answer_cannot_accept_more_than_it_drafted(self):
        # accepted comes from the attempts that produced them.
        for accepted in (3, None):
            samples = {"speculative": transport_sample(
                [1, 2, 3], drafts=2, accepted=accepted)}
            modes, passed = self.evaluate(samples, {"speculative"})
            self.assertFalse(passed, accepted)
            self.assertFalse(modes["speculative"]["drafts_covered"], accepted)

    def test_prompt_counts_must_cover_the_prompt(self):
        # Both shapes the serial driver used to report: nothing forwarded at
        # all, and a cache hit that claims tokens no one forwarded. The reuse
        # map matches the response here, so only the sum rule can fail.
        for prompt_n, cache_n in ((0, 0), (0, 9), (2, 0)):
            samples = {"nonstream": transport_sample(
                [1, 2, 3], prompt_n=prompt_n, cache_n=cache_n)}
            modes, passed = self.evaluate(samples)
            case = (prompt_n, cache_n)
            self.assertFalse(passed, case)
            self.assertFalse(modes["nonstream"]["reuse_covered"], case)
            self.assertEqual(modes["nonstream"]["status"], "fail", case)

    def test_decode_counters_must_match_the_tokens(self):
        # The terminal token is sampled, not decoded, so a transport that ran
        # the full budget has decoded one token fewer than it returned. A
        # reported count that disagrees in either direction is a lie the gate
        # can catch here because the budget, unlike eos, is the harness's.
        honest = transport_sample([1, 2, 3])
        self.assertEqual(honest.decode_steps, 2)
        for decode_steps in (3, 1, 0, None):  # over, under, absent
            samples = {"nonstream": honest._replace(decode_steps=decode_steps)}
            modes, passed = self.evaluate(samples)
            self.assertFalse(passed, decode_steps)
            self.assertFalse(modes["nonstream"]["decode_steps_covered"],
                             decode_steps)
            self.assertEqual(modes["nonstream"]["status"], "fail",
                             decode_steps)

    def test_a_drafted_answer_counts_its_own_attempts(self):
        # Speculative decode packs several tokens per step, so the counter is
        # not derivable from the stream; it must agree with the draft counter
        # the same response reported.
        honest = transport_sample([1, 2, 3], drafts=2, accepted=1)
        self.assertEqual(honest.decode_steps, 2)
        for decode_steps in (1, 3, None):
            samples = {"speculative": honest._replace(decode_steps=decode_steps)}
            modes, passed = self.evaluate(samples, {"speculative"})
            self.assertFalse(passed, decode_steps)
            self.assertFalse(modes["speculative"]["decode_steps_covered"],
                             decode_steps)

    def test_a_hit_must_report_the_reuse_it_caused(self):
        # The first transport fills the cache and the rest hit it. Response
        # accounting must match the counter each request moved: a driver that
        # reported the whole prompt as forwarded on a hit covers the sum but
        # prices a prefill the cache skipped.
        miss = transport_sample([1, 2, 3], prompt_n=PROMPT_TOKENS, cache_n=0)
        hit = transport_sample([1, 2, 3], prompt_n=0, cache_n=PROMPT_TOKENS)
        reused = {"nonstream": 0, "stream": PROMPT_TOKENS}
        _, passed = self.evaluate({"nonstream": miss, "stream": hit},
                                  reused=reused)
        self.assertTrue(passed)
        # The same hit, reported as a full prefill: the sum still holds.
        lied = hit._replace(prompt_n=PROMPT_TOKENS, cache_n=0)
        modes, passed = self.evaluate({"nonstream": miss, "stream": lied},
                                      reused=reused)
        self.assertFalse(passed)
        self.assertFalse(modes["stream"]["reuse_covered"])
        self.assertTrue(modes["nonstream"]["reuse_covered"])

    def test_an_exact_cache_hit_covers_the_prompt(self):
        samples = {"nonstream": transport_sample([1, 2, 3], prompt_n=0,
                                                 cache_n=PROMPT_TOKENS)}
        modes, passed = self.evaluate(samples)
        self.assertTrue(passed)
        self.assertEqual(modes["nonstream"]["cache_n"], PROMPT_TOKENS)


def telemetry_stats(**deltas) -> dict:
    """A /stats snapshot whose tasks all landed in one outcome bucket."""
    stats = {key: 0 for key in server_parity.METRIC_SPECS}
    stats.update(deltas)
    return stats


def exposition(stats: dict) -> str:
    """The /metrics body a correct server would write for `stats`."""
    lines = []
    for key in server_parity.METRIC_SPECS:
        name, kind = server_parity.metric_sample(key)
        value = server_parity.metric_value(stats, key)
        text = f"{value:.6f}" if key.endswith("_ns") else str(int(value))
        lines += [f"# HELP {name} help text", f"# TYPE {name} {kind}",
                  f"{name} {text}"]
    return "\n".join(lines) + "\n"


def metrics_readout(body: str, status: int = 200,
                    content_type: str = server_parity.METRICS_CONTENT_TYPE
                    ) -> dict:
    return {"http_status": status, "content_type": content_type, "body": body}


class MetricSampleTest(unittest.TestCase):
    def test_every_stats_field_maps_to_one_name(self):
        names = [spec[0] for spec in server_parity.METRIC_SPECS.values()]
        self.assertEqual(len(names), len(set(names)))

    def test_documented_names(self):
        self.assertEqual(server_parity.metric_sample("requests"),
                         ("instinct_requests_total", "counter"))
        self.assertEqual(server_parity.metric_sample("completed"),
                         ("instinct_generation_completed_total", "counter"))
        self.assertEqual(server_parity.metric_sample("active"),
                         ("instinct_active_requests", "gauge"))
        self.assertEqual(server_parity.metric_sample("generation_ns"),
                         ("instinct_generation_seconds_total", "counter"))

    def test_reconciliation_operands_are_exported_fields(self):
        # A new task bucket must also be a /stats field the mirror covers,
        # otherwise the balance silently stops accounting for it.
        self.assertTrue(set(server_parity.RECONCILED_TASKS)
                        <= set(server_parity.METRIC_SPECS))


class ParseMetricsTest(unittest.TestCase):
    def test_reads_the_exposition(self):
        samples, errors = server_parity.parse_metrics(
            exposition(telemetry_stats(requests=3)))
        self.assertEqual(errors, [])
        self.assertEqual(samples["instinct_requests_total"],
                         {"value": 3.0, "type": "counter"})
        self.assertEqual(samples["instinct_queue_depth"]["type"], "gauge")

    def test_type_without_help_is_reported(self):
        body = exposition(telemetry_stats())
        _, errors = server_parity.parse_metrics(
            body.replace("# HELP instinct_requests_total help text\n", ""))
        self.assertIn("missing HELP for instinct_requests_total", errors)

    def test_duplicate_sample_is_reported(self):
        body = exposition(telemetry_stats())
        _, errors = server_parity.parse_metrics(
            body + "instinct_requests_total 1\n")
        self.assertIn("duplicate sample for instinct_requests_total", errors)


class EvaluateTelemetryTest(unittest.TestCase):
    def test_balanced_and_mirrored_passes(self):
        stats = telemetry_stats(requests=7, completed=5, queue_rejected=1,
                                queue_abandoned=1, generation_ns=1500000)
        result, passed = server_parity.evaluate_telemetry(
            stats, metrics_readout(exposition(stats)))
        self.assertTrue(passed)
        self.assertEqual(result["accounted"], 7)
        self.assertEqual(result["metrics"]["samples"],
                         len(server_parity.METRIC_SPECS))

    def test_unaccounted_task_fails(self):
        stats = telemetry_stats(requests=2, completed=1)
        result, passed = server_parity.evaluate_telemetry(
            stats, metrics_readout(exposition(stats)))
        self.assertFalse(passed)
        self.assertEqual(result["accounted"], 1)

    def test_in_flight_task_fails_the_rest_check(self):
        stats = telemetry_stats(requests=1, active=1)
        result, passed = server_parity.evaluate_telemetry(
            stats, metrics_readout(exposition(stats)))
        self.assertFalse(passed)
        self.assertEqual(result["active"], 1)

    def test_missing_metric_fails(self):
        stats = telemetry_stats(requests=1, completed=1)
        name, kind = server_parity.metric_sample("prefill_cache_tokens")
        body = exposition(stats).replace(
            f"# HELP {name} help text\n# TYPE {name} {kind}\n{name} 0\n", "")
        result, passed = server_parity.evaluate_telemetry(
            stats, metrics_readout(body))
        self.assertFalse(passed)
        self.assertIn(f"missing {name}", result["metrics"]["errors"][0])

    def test_wrong_value_fails(self):
        stats = telemetry_stats(requests=1, completed=1)
        body = exposition(stats).replace("instinct_requests_total 1",
                                         "instinct_requests_total 2")
        result, passed = server_parity.evaluate_telemetry(
            stats, metrics_readout(body))
        self.assertFalse(passed)
        self.assertIn("instinct_requests_total 2.0 != /stats requests 1.0",
                      result["metrics"]["errors"][0])

    def test_wrong_type_fails(self):
        stats = telemetry_stats()
        body = exposition(stats).replace(
            "# TYPE instinct_active_requests gauge",
            "# TYPE instinct_active_requests counter")
        _, passed = server_parity.evaluate_telemetry(stats,
                                                     metrics_readout(body))
        self.assertFalse(passed)

    def test_content_type_and_status_are_pinned(self):
        stats = telemetry_stats()
        body = exposition(stats)
        _, passed = server_parity.evaluate_telemetry(
            stats, metrics_readout(body, content_type="text/plain"))
        self.assertFalse(passed)
        _, passed = server_parity.evaluate_telemetry(
            stats, metrics_readout(body, status=500))
        self.assertFalse(passed)

    def test_extra_sample_fails(self):
        stats = telemetry_stats()
        body = exposition(stats) + "# HELP instinct_extra x\n" \
                                   "# TYPE instinct_extra gauge\n" \
                                   "instinct_extra 1\n"
        result, passed = server_parity.evaluate_telemetry(
            stats, metrics_readout(body))
        self.assertFalse(passed)
        self.assertIn("unaccounted sample instinct_extra",
                      result["metrics"]["errors"][-1])


class EvaluateShutdownTest(unittest.TestCase):
    PROBE = {"refused": True, "queued": 2,
             "replies": [{"status": 200, "finish_reason": "max_tokens"}
                         for _ in range(server_parity.SHUTDOWN_REQUESTS)],
             "exit_code": 0}

    def probe(self, **changes):
        probe = dict(self.PROBE)
        probe["replies"] = [dict(reply) for reply in probe["replies"]]
        probe.update(changes)
        return probe

    def test_drained_and_exited_passes(self):
        result, passed = server_parity.evaluate_shutdown(self.probe())
        self.assertTrue(passed)
        self.assertEqual(result["queued"], 2)
        self.assertEqual(result["status"], "pass")

    def test_still_accepting_fails(self):
        _, passed = server_parity.evaluate_shutdown(
            self.probe(refused=False))
        self.assertFalse(passed)

    def test_cancelled_reply_fails(self):
        replies = [dict(reply) for reply in self.PROBE["replies"]]
        replies[1]["finish_reason"] = "cancelled"
        _, passed = server_parity.evaluate_shutdown(
            self.probe(replies=replies))
        self.assertFalse(passed)

    def test_missing_reply_fails(self):
        _, passed = server_parity.evaluate_shutdown(
            self.probe(replies=self.PROBE["replies"][:1]))
        self.assertFalse(passed)

    def test_nonzero_exit_fails(self):
        _, passed = server_parity.evaluate_shutdown(
            self.probe(exit_code=-15))
        self.assertFalse(passed)

    def test_killed_server_fails(self):
        # bench.stop_server returns None when SIGTERM did not exit it.
        _, passed = server_parity.evaluate_shutdown(
            self.probe(exit_code=None))
        self.assertFalse(passed)

    def test_nothing_queued_at_signal_fails(self):
        # Without a queued task the run proves nothing about draining.
        _, passed = server_parity.evaluate_shutdown(self.probe(queued=0))
        self.assertFalse(passed)


SERVED_RESPONSE = (b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"
                   b'{"tokens":[1],"finish_reason":"max_tokens"}\r\n')


class ShutdownProbeTest(unittest.TestCase):
    def test_signals_only_once_work_is_queued(self):
        finished = mock.Mock()
        finished.poll.return_value = None  # still running when the leg starts
        finished.wait.return_value = 0
        sockets = [FakeSocket([SERVED_RESPONSE, b""])
                   for _ in range(server_parity.SHUTDOWN_REQUESTS)]
        stats = {"queue_depth": 0, "requests": 0, "completed": 0}
        busy = {"queue_depth": 2, "requests": 3, "completed": 0}
        with mock.patch.object(server_parity, "connect_generate",
                               side_effect=sockets) as connect, \
                mock.patch.object(server_parity, "poll_stats",
                                  return_value=busy) as poll, \
                mock.patch.object(server_parity, "wait_refused",
                                  return_value=True):
            probe = server_parity.shutdown_probe(18181, finished, "1,2", 5.0,
                                                 stats)
        poll.assert_called_once()
        finished.terminate.assert_called_once()
        # The drain is expected work, so its connections are not probe-capped.
        self.assertTrue(all(call.kwargs["cap"] is None
                            for call in connect.call_args_list))
        self.assertEqual(probe["queued"], 2)
        self.assertEqual(probe["exit_code"], 0)
        self.assertEqual(len(probe["replies"]),
                         server_parity.SHUTDOWN_REQUESTS)
        self.assertTrue(all(reply["finish_reason"] == "max_tokens"
                            for reply in probe["replies"]))


if __name__ == "__main__":
    unittest.main()
