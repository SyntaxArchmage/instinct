#!/usr/bin/env python3
"""Unit tests for server_compare.py (no server or model required)."""

from __future__ import annotations

import argparse
import json
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_compare  # noqa: E402


def sample(tokens, *, prompt_n=1024, cache_n=0, prompt_ms=2.0, predicted_n=4,
           predicted_ms=100.0, wall_s=0.2, ttft_s=None):
    # Same producer as the harness, so the fixture cannot drift from the row
    # shape the comparison readout writes.
    return bench.server_compare_row(
        tokens, "max_tokens", wall_s, ttft_s,
        {"prompt_n": prompt_n, "cache_n": cache_n, "prompt_ms": prompt_ms,
         "predicted_n": predicted_n, "predicted_ms": predicted_ms},
        predicted_n - 1)


class ParseLengthsTest(unittest.TestCase):
    def test_comma_separated(self):
        self.assertEqual(server_compare.parse_lengths("64,1024,4096"),
                         [64, 1024, 4096])

    def test_rejects_duplicates_and_zero(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            server_compare.parse_lengths("64,64")
        with self.assertRaises(argparse.ArgumentTypeError):
            server_compare.parse_lengths("0")


class RequestBodyTest(unittest.TestCase):
    def test_instinct_body_disables_cache_effects_via_eos(self):
        self.assertEqual(
            bench.parity_generate_body("1,2,3", 8),
            b"tokens=1,2,3&max_new_tokens=8&temperature=0&n=1&eos=-1")
        self.assertEqual(
            bench.parity_samples_body("1,2,3", 8,
                                      {"n": 2, "temperature": 1.0, "seed": 7}),
            b"tokens=1,2,3&max_new_tokens=8&temperature=1&n=2&seed=7&eos=-1")
        self.assertEqual(
            bench.parity_samples_body("1,2,3", 8,
                                      {"n": 2, "temperature": 1.0, "seed": 7,
                                       "top_k": 40, "top_p": 0.9,
                                       "min_p": 0.05, "typical_p": 0.9}),
            b"tokens=1,2,3&max_new_tokens=8&temperature=1&n=2&seed=7&eos=-1"
            b"&top_k=40&top_p=0.9&min_p=0.05&typical_p=0.9")

    def test_llama_body_requests_greedy_token_ids(self):
        body = json.loads(server_compare.llama_body([1, 2, 3], 8))
        self.assertEqual(body["prompt"], [1, 2, 3])
        self.assertEqual(body["n_predict"], 8)
        self.assertEqual(body["samplers"], ["temperature"])
        self.assertEqual(body["temperature"], 0.0)
        self.assertTrue(body["return_tokens"])
        self.assertFalse(body["cache_prompt"])
        self.assertTrue(body["ignore_eos"])
        self.assertFalse(body["stream"])

    def test_stream_bodies(self):
        self.assertTrue(bench.parity_generate_body("1,2", 8, stream=True)
                        .endswith(b"&stream=1"))
        self.assertTrue(json.loads(
            server_compare.llama_body([1, 2], 8, stream=True))["stream"])

    def test_generate_body_stop(self):
        self.assertEqual(
            bench.generate_body("1,2", 8, 1, stop="7,8"),
            "tokens=1,2&max_new_tokens=8&temperature=0&n=1&stop=7,8")

    def test_score_body_timeout(self):
        self.assertEqual(
            bench.score_body("1", ["2,3"], timeout_ms=5),
            "tokens=1&continuation=2,3&timeout_ms=5")


class SampleTest(unittest.TestCase):
    def test_instinct_sample_reads_tokens_and_timings(self):
        payload = {
            "tokens": [4, 5], "finish_reason": "max_tokens",
            "timings": {"prompt_n": 8, "prompt_ms": 4.0, "predicted_n": 2,
                        "predicted_ms": 10.0, "decode_steps": 1},
        }
        with mock.patch.object(bench, "http_json",
                               return_value=(0.2, payload)) as request:
            result = server_compare.sample_instinct(18181, b"body", 5.0)
        self.assertEqual(result["tokens"], [4, 5])
        self.assertEqual(result["decode_steps"], 1)
        self.assertEqual(request.call_args.args[0],
                         "http://127.0.0.1:18181/generate")

    def test_llama_sample_posts_json(self):
        payload = {
            "tokens": [4, 5], "stop_type": "limit",
            "timings": {"prompt_n": 8, "prompt_ms": 4.0, "predicted_n": 2,
                        "predicted_ms": 10.0},
        }
        with mock.patch.object(bench, "http_json",
                               return_value=(0.2, payload)) as request:
            result = server_compare.sample_llama(18181, b"{}", 5.0)
        self.assertEqual(result["tokens"], [4, 5])
        self.assertEqual(result["decode_steps"], 1)
        self.assertEqual(request.call_args.args[0],
                         "http://127.0.0.1:18181/completion")
        self.assertEqual(request.call_args.kwargs["headers"],
                         {"Content-Type": "application/json"})

    def test_instinct_stream_collects_tokens_and_finish(self):
        events = [
            (time.monotonic(), {"token": 4, "logprob": 0.0, "done": False}),
            (time.monotonic(), {"token": 5, "logprob": 0.0, "done": True}),
            (time.monotonic(),
             {"finish_reason": "max_tokens",
              "timings": {"prompt_n": 8, "prompt_ms": 4.0, "predicted_n": 2,
                          "predicted_ms": 10.0, "decode_steps": 1}}),
        ]
        with mock.patch.object(bench, "http_sse", return_value=iter(events)):
            result = server_compare.sample_instinct_stream(18181, b"body", 5.0)
        self.assertEqual(result["tokens"], [4, 5])
        self.assertEqual(result["finish_reason"], "max_tokens")
        self.assertEqual(result["decode_steps"], 1)
        self.assertIsNotNone(result["ttft_s"])

    def test_instinct_stream_requires_finish_event(self):
        events = [(time.monotonic(), {"token": 4, "logprob": 0.0,
                                      "done": False})]
        with mock.patch.object(bench, "http_sse", return_value=iter(events)):
            with self.assertRaises(bench.BenchError):
                server_compare.sample_instinct_stream(18181, b"body", 5.0)

    def test_llama_stream_ignores_empty_final_tokens(self):
        events = [
            (time.monotonic(), {"tokens": [4], "stop": False}),
            (time.monotonic(), {"tokens": [5], "stop": False}),
            (time.monotonic(),
             {"tokens": [], "stop": True, "stop_type": "limit",
              "timings": {"prompt_n": 8, "prompt_ms": 4.0, "predicted_n": 2,
                          "predicted_ms": 10.0}}),
        ]
        with mock.patch.object(bench, "http_sse", return_value=iter(events)):
            result = server_compare.sample_llama_stream(18181, b"{}", 5.0)
        self.assertEqual(result["tokens"], [4, 5])
        self.assertEqual(result["finish_reason"], "limit")
        self.assertEqual(result["decode_steps"], 1)
        self.assertIsNotNone(result["ttft_s"])

    def test_llama_stream_requires_stop_event(self):
        events = [(time.monotonic(), {"tokens": [4], "stop": False})]
        with mock.patch.object(bench, "http_sse", return_value=iter(events)):
            with self.assertRaises(bench.BenchError):
                server_compare.sample_llama_stream(18181, b"{}", 5.0)


class SummarizeTest(unittest.TestCase):
    def test_rates_and_determinism(self):
        samples = [sample([1, 2, 3, 4]), sample([1, 2, 3, 4])]
        result = server_compare.summarize("instinct", samples, 4)
        self.assertTrue(result["streams_deterministic"])
        self.assertEqual(result["prefill_tokens_per_s"]["median"], 512000.0)
        self.assertEqual(result["decode_tokens_per_s"]["median"], 30.0)
        self.assertEqual(result["wall_s"]["median"], 0.2)

    def test_short_stream_fails(self):
        with self.assertRaises(bench.BenchError):
            server_compare.summarize("llama", [sample([1, 2])], 4)


class RequirePromptAccountingTest(unittest.TestCase):
    """A cache-off leg must report the whole prompt as forwarded.

    The rule itself (and its truth table) belongs to `bench.reuse_covered`;
    what this leg owns is that it applies it with `reused = 0` to every rep.
    """

    def test_a_full_prefill_passes(self):
        server_compare.require_prompt_accounting(
            "instinct", [sample([1, 2, 3, 4])], 1024)

    def test_a_prompt_the_sample_does_not_account_for_fails(self):
        # A split prefill that lost the rest reports less than the prompt, and
        # reuse with the cache off is a leg that was not configured as claimed.
        for prompt_n, cache_n in ((1000, 0), (None, 0),
                                  (1000, 24),    # sums, but reports reuse
                                  (1024, 24)):   # sums, every token reused
            with self.subTest(prompt_n=prompt_n, cache_n=cache_n):
                with self.assertRaises(bench.BenchError):
                    server_compare.require_prompt_accounting(
                        "instinct",
                        [sample([1, 2, 3, 4], prompt_n=prompt_n,
                                cache_n=cache_n)], 1024)


if __name__ == "__main__":
    unittest.main()
