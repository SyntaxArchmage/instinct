#!/usr/bin/env python3
"""Unit tests for the paged KV cache readout harness."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import kv_cache_bench  # noqa: E402


def decode_args():
    return SimpleNamespace(
        workload="decode",
        model=Path("model.gguf"),
        base_server=Path("base/instinct-server"),
        candidate_server=Path("candidate/instinct-server"),
        prompt_tokens=512,
        max_new_tokens=8,
        prefill_chunk=128,
        reps=3,
        timeout_s=300.0,
        scenario=None,
    )


class DecodeWorkloadTest(unittest.TestCase):
    def test_bench_ab_records_decode_predicted_ms(self):
        args = decode_args()
        calls = []

        def fake_measure(server, model, config, prompt_tokens, max_new_tokens,
                         prefill_chunk, timeout_s):
            calls.append(server)
            predicted = 100.0 if server == args.base_server else 90.0
            return {"prompt_ms": 1.0, "predicted_ms": predicted,
                    "tokens": [11, 12]}

        labels = {args.base_server: "base1234",
                  args.candidate_server: "cand5678"}
        with mock.patch.object(kv_cache_bench, "measure_cold",
                               side_effect=fake_measure), \
                mock.patch.object(kv_cache_bench, "server_label",
                                  side_effect=lambda path: labels[path]):
            rows = kv_cache_bench.bench_ab(args, Path("paged.json"))

        self.assertEqual(calls, [args.base_server, args.candidate_server,
                                 args.candidate_server, args.base_server,
                                 args.base_server, args.candidate_server])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["scenario"], "paged_decode-p512-chunk128-new8")
        self.assertEqual(row["metric"], "predicted_ms")
        self.assertEqual(row["unit"], "ms")
        self.assertEqual(row["base_commit"], "base1234")
        self.assertEqual(row["cand_commit"], "cand5678")
        self.assertEqual(row["base"], "100.000")
        self.assertEqual(row["cand"], "90.000")
        self.assertEqual(row["delta_pct"], "-10.0")
        self.assertEqual(row["reps"], "3")
        self.assertIn("server predicted_ms over 8 decode tokens", row["notes"])

    def test_decode_token_mismatch_fails(self):
        args = decode_args()
        tokens = {args.base_server: [1, 2],
                  args.candidate_server: [1, 3]}

        def fake_measure(server, *unused):
            return {"prompt_ms": 1.0, "predicted_ms": 10.0,
                    "tokens": tokens[server]}

        with mock.patch.object(kv_cache_bench, "measure_cold",
                               side_effect=fake_measure), \
                mock.patch.object(kv_cache_bench, "server_label",
                                  side_effect=lambda path: "deadbeef"):
            with self.assertRaises(bench.BenchError):
                kv_cache_bench.bench_ab(args, Path("paged.json"))

    def test_measure_cold_validates_timings(self):
        payload = {"tokens": [1, 2],
                   "timings": {"prompt_n": 512, "cache_n": 0,
                               "predicted_n": 8, "prompt_ms": 3.5,
                               "predicted_ms": 42.5}}
        with mock.patch.object(bench, "free_port", return_value=1234), \
                mock.patch.object(bench, "hardware_info", return_value={}), \
                mock.patch.object(bench, "check_gpu_idle"), \
                mock.patch.object(bench, "start_server",
                                  return_value=(object(), "log")), \
                mock.patch.object(bench, "stop_server"), \
                mock.patch.object(bench, "range_prompt_tokens",
                                  return_value=[1, 2]), \
                mock.patch.object(bench, "token_csv", return_value="1,2"), \
                mock.patch.object(bench, "parity_generate_body",
                                  return_value=b"tokens=1,2") as body, \
                mock.patch.object(bench, "http_json",
                                  return_value=(200, payload)):
            measured = kv_cache_bench.measure_cold(
                Path("server"), Path("model.gguf"), Path("paged.json"), 512,
                8, 128, 300.0)
        self.assertEqual(measured, {"prompt_ms": 3.5, "predicted_ms": 42.5,
                                    "tokens": [1, 2]})
        self.assertEqual(body.call_args.args[1], 8)


    def test_measure_cold_rejects_bad_timings(self):
        base_timings = {"prompt_n": 512, "cache_n": 0, "predicted_n": 8,
                        "prompt_ms": 3.5, "predicted_ms": 42.5}
        bad_cases = [
            {**base_timings, "predicted_n": 7},
            {**base_timings, "cache_n": 1},
            {k: v for k, v in base_timings.items() if k != "predicted_ms"},
            {**base_timings, "predicted_ms": 0.0},
        ]
        for timings in bad_cases:
            with self.subTest(timings=timings):
                payload = {"tokens": [1, 2], "timings": timings}
                with mock.patch.object(bench, "free_port", return_value=1234), \
                        mock.patch.object(bench, "hardware_info", return_value={}), \
                        mock.patch.object(bench, "check_gpu_idle"), \
                        mock.patch.object(bench, "start_server",
                                          return_value=(object(), "log")), \
                        mock.patch.object(bench, "stop_server"), \
                        mock.patch.object(bench, "range_prompt_tokens",
                                          return_value=[1, 2]), \
                        mock.patch.object(bench, "token_csv", return_value="1,2"), \
                        mock.patch.object(bench, "parity_generate_body",
                                          return_value=b"tokens=1,2"), \
                        mock.patch.object(bench, "http_json",
                                          return_value=(200, payload)):
                    with self.assertRaises(bench.BenchError):
                        kv_cache_bench.measure_cold(
                            Path("server"), Path("model.gguf"),
                            Path("paged.json"), 512, 8, 128, 300.0)


if __name__ == "__main__":
    unittest.main()
