#!/usr/bin/env python3
"""Unit tests for the benchmark harness (bench.py and server_bench.py)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_bench  # noqa: E402
import server_compare  # noqa: E402
import server_parity  # noqa: E402
import server_suite  # noqa: E402


def stats(median, mad=0.0, n=3):
    return {"median": median, "mad": mad, "min": median, "max": median, "n": n}


def make_case(case_id="ctx-1024", *, prefill=1000.0, decode=60.0,
              memory=1_000_000, promote=True, prompt_sha="a" * 64,
              samples=3):
    return {
        "case_id": case_id,
        "prompt_tokens": 1024,
        "prompt_sha256": prompt_sha,
        "decode_steps": 16,
        "promote": promote,
        "samples": [{"rep": i, "prefill_tokens_per_s": prefill,
                     "decode_tokens_per_s": decode,
                     "peak_device_bytes": memory, "max_rss_kb": 100,
                     "wall_s": 1.0, "gpu_temperature_c": 40.0}
                    for i in range(samples)],
        "stats": {
            "prefill_tokens_per_s": stats(prefill),
            "decode_tokens_per_s": stats(decode),
            "peak_device_bytes": stats(memory),
            "max_rss_kb": stats(100),
            "wall_s": stats(1.0),
        },
        "error": None,
    }


def make_code(dirty=False):
    return {"commit": "c" * 40, "dirty": dirty, "diff_sha256": None}


def make_build(commit="c" * 40, dirty=False):
    return {"cli_path": "cli", "cli_sha256": "e" * 64,
            "build_commit": commit, "build_dirty": dirty,
            "cmake_build_type": "Release", "cuda_arch": "90",
            "compiler": "clang"}


def make_run(case=None, *, dirty=False, tier="smoke", purpose="measure",
             run_id="20261029T000000Z-abc123def456-aabbcc"):
    case = case or make_case()
    return {
        "schema": bench.RUN_SCHEMA,
        "run_id": run_id,
        "created_at": "2026-10-29T00:00:00Z",
        "manifest_sha256": "f" * 64,
        "producer": {"name": "bench.py", "version": "1"},
        "suite": {"id": "qwen38-27b-q4_0", "version": 1, "tier": tier,
                  "sha256": "b" * 64, "file_sha256": "9" * 64,
                  "parity_sha256": "a" * 64},
        "code": make_code(dirty),
        "model": {"path": "model.gguf", "sha256": "d" * 64, "bytes": 1},
        "backend": "cuda",
        "measurement": {"kind": "cold-process", "reps": 3, "warmup": 0,
                        "prefill_chunk": 128},
        "build": make_build(),
        "hardware": {"cpu": "cpu", "os": "linux", "cuda_visible_devices": "1",
                     "gpus": [{
            "index": 1, "name": "H800", "uuid": "GPU-1", "driver": "590",
            "memory_total_mib": 81559}]},
        "purpose": purpose,
        "gpu_preflight": {"status": "clear", "processes": []},
        "case_ids": [case["case_id"]],
        "cases_expected": [case["case_id"]],
        "cases": {case["case_id"]: case},
        "status": "ok",
        "errors": [],
    }


def make_baseline(case=None, *, tier="smoke"):
    case = case or make_case()
    base_case = {
        "prompt_tokens": case["prompt_tokens"],
        "prompt_sha256": case["prompt_sha256"],
        "decode_steps": case["decode_steps"],
        "gate": case.get("gate", True),
        "promote": case["promote"],
        "metrics": case["stats"],
    }
    return {
        "schema": bench.BASELINE_SCHEMA,
        "baseline_id": "test",
        "created_at": "2026-10-29T00:00:00Z",
        "updated_at": "2026-10-29T00:00:00Z",
        "producer": {"name": "bench.py", "version": "1"},
        "suite": {"id": "qwen38-27b-q4_0", "version": 1},
        "model_sha256": "d" * 64,
        "backend": "cuda",
        "measurement": {"kind": "cold-process", "reps": 3, "warmup": 0,
                        "prefill_chunk": 128},
        "build": make_build(),
        "hardware": {"cpu": "cpu", "os": "linux", "cuda_visible_devices": "1",
                     "gpus": [{
            "index": 1, "name": "H800", "uuid": "GPU-1", "driver": "590",
            "memory_total_mib": 81559}]},
        "tiers": {tier: {
            "sha256": "b" * 64,
            "promotion": False,
            "min_score": 1.02,
            "reps_min": 3,
            "accepted_runs": ["r1", "r2"],
            "accepted_manifests": ["m1", "m2"],
            "source_commit": "c" * 40,
            "cases": {case["case_id"]: base_case},
        }},
    }


class MatchedPrefixTest(unittest.TestCase):
    def test_equal_diverging_and_truncated_streams(self):
        self.assertEqual(bench.matched_prefix([1, 2, 3], [1, 2, 3]), 3)
        self.assertEqual(bench.matched_prefix([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(bench.matched_prefix([1, 2, 3], [1, 2]), 2)
        self.assertEqual(bench.matched_prefix([], [1]), 0)


class SuiteParityTest(unittest.TestCase):
    def test_default_suite_has_valid_server_entry(self):
        suite = bench.load_suite(bench.DEFAULT_SUITE)
        self.assertTrue(suite["parity"]["server"])

    def test_server_entry_requires_positive_tokens(self):
        suite = bench.read_json(bench.DEFAULT_SUITE)
        suite["parity"]["server"][0]["n_tokens"] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            bench.write_json(path, suite)
            with self.assertRaises(bench.BenchError):
                bench.load_suite(path)

    def test_server_score_requires_continuations(self):
        suite = bench.read_json(bench.DEFAULT_SUITE)
        suite["parity"]["server"][0]["score"]["continuations"] = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            bench.write_json(path, suite)
            with self.assertRaises(bench.BenchError):
                bench.load_suite(path)

    def test_server_score_requires_batch_candidate(self):
        suite = bench.read_json(bench.DEFAULT_SUITE)
        suite["parity"]["server"][0]["score"]["continuations"] = (
            suite["parity"]["server"][0]["score"]["continuations"][:1])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            bench.write_json(path, suite)
            with self.assertRaises(bench.BenchError):
                bench.load_suite(path)

    def test_server_samples_require_group(self):
        suite = bench.read_json(bench.DEFAULT_SUITE)
        suite["parity"]["server"][0]["samples"]["n"] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            bench.write_json(path, suite)
            with self.assertRaises(bench.BenchError):
                bench.load_suite(path)

    def test_server_cache_requires_positive_caps(self):
        suite = bench.read_json(bench.DEFAULT_SUITE)
        suite["parity"]["server"][0]["cache"]["tokens"] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            bench.write_json(path, suite)
            with self.assertRaises(bench.BenchError):
                bench.load_suite(path)

    def test_server_samples_validate_truncation_knobs(self):
        suite = bench.read_json(bench.DEFAULT_SUITE)
        suite["parity"]["server"][0]["samples"]["top_p"] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            bench.write_json(path, suite)
            with self.assertRaises(bench.BenchError):
                bench.load_suite(path)

    def test_server_samples_reject_unsupported_keys(self):
        suite = bench.read_json(bench.DEFAULT_SUITE)
        suite["parity"]["server"][0]["samples"]["penalty_repeat"] = 1.1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "suite.json"
            bench.write_json(path, suite)
            with self.assertRaises(bench.BenchError):
                bench.load_suite(path)


def make_server_artifact(**overrides):
    """The smallest readout the server parity contract accepts."""
    reply = {"status": 200, "finish_reason": "max_tokens"}
    prefix_stats = {"status": "pass", "prefill_cache_prefix_hits_delta": 1,
                    "prefill_cache_hits_delta": 1,
                    "prefill_cache_misses_delta": 0,
                    "prefill_cache_reused_tokens_delta": 64}
    artifact = {
        "schema": "instinct-server-parity.v55",
        "created_at": "2026-10-30T00:00:00Z",
        "code": make_code(),
        "model": {"path": "model.gguf", "sha256": "d" * 64},
        "hardware": None,
        "server_build": make_build(),
        "cli_build": make_build(),
        "backend": "cuda",
        "prompt_tokens": 64,
        "max_new_tokens": 8,
        "prefill_chunk": 128,
        "status": "pass",
        "transports": {name: {
            "status": "pass", "matched_prefix": 8, "tokens": [1, 2],
            "speculative_drafts": None, "speculative_accepted": None,
            "prompt_n": 64, "cache_n": 0, "reuse_covered": True,
            "reused_tokens": 0,
            "decode_steps": 1, "decode_steps_covered": True,
            "drafts_covered": True}
            for name in ("nonstream", "stream", "speculative",
                         "speculative-stream")},
        "cache": {
            "status": "pass", "scope": "exact-hit",
            **{key: 0 for key in (
                "prefill_cache_hits", "prefill_cache_prefix_hits",
                "prefill_cache_misses", "prefill_cache_evictions",
                "prefill_cache_reused_tokens", "prefill_cache_entries",
                "prefill_cache_tokens", "prefill_cache_capacity_tokens",
                "prefill_cache_capacity_entries")},
        },
        "errors": {"status": "pass", "cases": {
            "unknown-path": {"status": "pass", "http_status": 404,
                             "expected": 404, "expected_error": "unknown path",
                             "body": "unknown path"}}},
        "score": {
            "status": "pass",
            "candidates": [{"single": {"status": "pass", "matched_length": True,
                                       "max_abs_diff": 0.0, "actual": [-1.0],
                                       "expected": [-1.0]},
                            "batch": None,
                            "counters": {"status": "pass", "prompt_n": 0,
                                         "cache_n": 64, "reused_tokens": 64,
                                         "reuse_covered": True, "scored_n": 1,
                                         "forwarded_n": 0,
                                         "continuation_count": 1,
                                         "returned_n": 1}}],
        },
        "speculative_stats": {
            "status": "pass", "expected_generations": 2,
            "expected_drafts": 8, "expected_accepted": 4,
            "speculative_generations_delta": 2,
            "speculative_drafts_delta": 8,
            "speculative_accepted_delta": 4,
        },
        "cli_tokens": [1, 2],
        "server_log": "log",
        "timeout": {
            "status": "pass",
            "cases": {name: {"status": "pass", "finish_reason": "cancelled",
                             "tokens": [], "prompt_n": 0, "cache_n": 0,
                             "reused_tokens": 0, "reuse_accounted": True}
                      for name in ("nonstream", "stream")} | {
                "not_expired": {"status": "pass", "finish_reason": "max_tokens",
                                "tokens": [1, 2], "prompt_n": 0, "cache_n": 64,
                                "reused_tokens": 64, "reuse_covered": True}},
            "stats": {"status": "pass", "cancelled_delta": 2,
                      "completed_delta": 1, "generations_delta": 3,
                      "expected_generations": 3},
        },
        "score_timeout": {
            "status": "pass",
            "cases": {
                "cancelled": {"status": "pass", "cancelled": True,
                              "logprobs": [], "scored_n": 0, "prompt_n": 0,
                              "cache_n": 0, "reused_tokens": 0,
                              "reuse_accounted": True},
                "not_expired": {"status": "pass", "cancelled": False,
                                "logprobs": [0.5, 0.25], "scored_n": 2,
                                "prompt_n": 0, "cache_n": 64,
                                "reused_tokens": 64, "reuse_covered": True},
            },
            "stats": {"status": "pass", "score_cancelled_delta": 1,
                      "score_completed_delta": 1, "scores_delta": 2},
        },
        "group_timeout": {
            "status": "pass",
            "cases": {
                "shape": {"status": "pass", "results": 2,
                          "expected_results": 2,
                          "finish_reasons": ["cancelled", "cancelled"],
                          "sample_tokens": [0, 0],
                          "short_of_budget": True},
                "timings": {"status": "pass", "prompt_n": 0, "cache_n": 0,
                            "reused_tokens": 0, "reuse_accounted": True,
                            "predicted_n": 0, "decode_steps": 0,
                            "sums_covered": True}},
            "stats": {"status": "pass", "cancelled_delta": 1,
                      "generations_delta": 1, "completed_delta": 0}},
        "group_termination": {
            "status": "pass", "target": 7, "stopped_samples": 1,
            "reference": "samples",
            "cases": [
                {"index": 0, "status": "pass", "tokens": [7],
                 "expected_tokens": [7], "finish_reason": "stop",
                 "expected_finish": "stop"},
                {"index": 1, "status": "pass", "tokens": [8, 9],
                 "expected_tokens": [8, 9], "finish_reason": "max_tokens",
                 "expected_finish": "max_tokens"}],
            "timings": {"status": "pass", "prompt_n": 0, "cache_n": 64,
                        "reused_tokens": 64, "reuse_covered": True,
                        "predicted_n": 3, "decode_steps": 1},
            "stats": {"status": "pass", "requests_delta": 1,
                      "generations_delta": 1, "completed_delta": 1}},
        "speculative_timeout": {
            "status": "pass",
            "cases": {name: {
                "status": "pass", "tokens": [], "finish_reason": "cancelled",
                "speculative_drafts": 0, "speculative_accepted": 0,
                "decode_steps": 0, "decode_steps_covered": True,
                "prompt_n": 0, "cache_n": 0, "reused_tokens": 0,
                "reuse_accounted": True}
                for name in ("nonstream", "stream")},
            "stats": {"status": "pass", "cancelled_delta": 2,
                      "generations_delta": 2, "completed_delta": 0,
                      "speculative_generations_delta": 2,
                      "speculative_drafts_delta": 0,
                      "speculative_accepted_delta": 0},
        },
        "disconnect": {
            "status": "pass", "saw_token": True, "finish_reason": "cancelled",
            "prompt_n": 0, "cache_n": 64, "reused_tokens": 64,
            "reuse_covered": True,
            "stats": {"status": "pass", "cancelled_delta": 1,
                      "completed_delta": 0, "generations_delta": 1,
                      "queue_abandoned_delta": 0},
        },
        "abandon": {
            "status": "pass", "blocker_finish": "max_tokens",
            "stats": {"status": "pass", "requests_delta": 2,
                      "queue_abandoned_delta": 1, "generations_delta": 1,
                      "completed_delta": 1, "cancelled_delta": 0},
        },
        "prefix_hit": {
            "status": "pass", "prompt_tokens": 96, "reused_tokens": 64,
            "tokens": [1], "expected_tokens": [1], "matched_prefix": 1,
            "prompt_n": 32, "cache_n": 64, "reuse_covered": True,
            "stats": prefix_stats,
        },
        "score_prefix_hit": {
            "status": "pass", "prompt_tokens": 96, "reused_tokens": 64,
            "scores": {"status": "pass", "matched_length": True,
                       "max_abs_diff": 0.0, "actual": [-0.5], "expected": [-0.5]},
            "counters": {"status": "pass", "prompt_n": 32, "cache_n": 64,
                         "reused_tokens": 64, "reuse_covered": True,
                         "scored_n": 1, "forwarded_n": 0,
                         "continuation_count": 1, "returned_n": 1},
            "stats": prefix_stats},
        "telemetry": {
            "status": "pass", "requests": 1, "accounted": 1, "queue_depth": 0,
            "active": 0,
            "metrics": {"status": "pass",
                        "content_type": "text/plain; version=0.0.4",
                        "samples": 31, "errors": []},
        },
        "shutdown": {
            "status": "pass", "requests": 3, "queued": 2, "refused": True,
            "replies": [reply] * 3, "exit_code": 0,
        },
        "connections": {"status": "pass", "max_connections": 128,
                        "http_status": 503, "body": "too many connections\n",
                        "stats": {"status": "pass",
                                  # The fixture pins the at-least-one claim,
                                  # not the count the server happens to make.
                                  "connections_rejected_delta": 2}},
        "server_identity": {"status": "pass", "commit": "e" * 40,
                            "dirty": False},
        "config_echo": {"status": "pass", "expected": {"backend": "cuda"},
                        "echo": {"backend": "cuda"}, "errors": []},
        "live_snapshot": {"status": "pass", "samples": 12, "in_flight": 9,
                          "deficit_samples": 0, "surplus_samples": 2,
                          "max_deficit": 0, "max_surplus": 1},
        "rejection": {"status": "pass", "max_queued": 16,
                      "max_concurrency": 1, "http_status": 503,
                      "body": "server busy\n", "fill_depth": 16,
                      "sampled_active": 1, "admitted": 16,
                      "head_completed": True,
                      "stats": {"status": "pass", "requests_delta": 18,
                                "queue_rejected_delta": 1}},
        "stream_frame": {"status": "pass", "frame_passed": True,
                         "http_status": 200,
                         "content_type": "text/event-stream",
                         "connection": "close", "content_length": None,
                         "closed": True, "finish_reason": "max_tokens",
                         "prompt_n": 0, "cache_n": 64, "reused_tokens": 64,
                         "reuse_covered": True},
        "keepalive": {"status": "pass", "content_length": True,
                      "statuses": [200, 200, 200],
                      "stats": {"status": "pass",
                                "requests_reused_delta": 2}},
        "http_version": {
            "status": "pass",
            "cases": {
                name: {"status": "pass",
                       "expected": "keep-alive" if stays_open else "close",
                       "http_status": 200,
                       "connection": "keep-alive" if stays_open else "close",
                       "reused_status": 200 if stays_open else None,
                       "closed": None if stays_open else True}
                for name, _, _, _, stays_open
                in server_parity.HTTP_VERSION_CASES},
        },
        "pipeline": {
            "status": "pass",
            "expected_order": ["generate", "health", "generate"],
            "window_reused_tokens": 128, "window_reuse_covered": True,
            "cases": {
                "generate0": {"status": "pass", "tokens": [1, 2],
                              "expected_tokens": [1, 2], "prompt_n": 0,
                              "cache_n": 64, "reuse_covered": True},
                "generate2": {"status": "pass", "tokens": [1, 2],
                              "expected_tokens": [1, 2], "prompt_n": 0,
                              "cache_n": 64, "reuse_covered": True}},
            "stats": {"status": "pass", "requests_delta": 2,
                      "requests_reused_delta": 1, "generations_delta": 2,
                      "completed_delta": 2, "cancelled_delta": 0,
                      "failed_delta": 0, "prefill_cache_hits_delta": 2,
                      "prefill_cache_misses_delta": 0}},
        "chat": {"status": "pass", "im_start_token": 10, "im_end_token": 11},
        "idle_reclaim": {"status": "pass", "idle_ms": 1000,
                         "silent_ms": 1010.0, "after_request_ms": 1005.0,
                         "http_status": 200},
        "pending_request": {"status": "pass", "reference_idle_ms": 1000,
                            "delay_ms": 1500, "http_status": 200},
        "mixed_traffic": {
            "status": "pass",
            "queued_kinds": {"plain": 4, "group": 2, "score": 2},
            "samples": 40, "deficit_samples": 0, "max_deficit": 0,
            "peak_active": 2, "peak_queue": 7, "long_tokens": 96,
            "long_finish": "max_tokens",
            "statuses": [200] * 8,
            "stats": {"status": "pass", "requests_delta": 9,
                      "generations_delta": 7, "completed_delta": 7,
                      "cancelled_delta": 0, "failed_delta": 0,
                      "scores_delta": 2, "score_completed_delta": 2},
        },
        "interleaving": {
            "status": "pass", "max_concurrency": 2,
            "peak_active": 2, "ttft_ms": 120.0, "long_ms": 900.0,
            "long_still_running": True,
            "long": {"status": "pass", "tokens": [1], "expected_tokens": [1]},
            "short": {"status": "pass", "tokens": [2],
                      "expected_tokens": [2]},
        },
        "expect_continue": {"status": "pass", "interim_status": 100,
                            "http_status": 200, "finish_reason": "max_tokens",
                            "unsupported": 417,
                            "unsupported_body": "unsupported Expect\n"},
    }
    artifact.update(overrides)
    return artifact


def make_parity():
    return {
        "schema": "readout-parity.v1",
        "created_at": "2026-10-30T00:00:00Z",
        "suite": {"id": "suite", "version": 1, "file_sha256": "a" * 64,
                  "parity_sha256": "b" * 64},
        "model_sha256": "c" * 64,
        "backend": "cuda",
        "code": make_code(),
        "build": make_build(),
        "bench_build": "build",
        "status": "ok",
        "entries": [{"id": "server-64", "kind": "server", "status": "pass",
                     "log": "log", "exit_code": 0,
                     "artifact": make_server_artifact()}],
    }


class ParitySchemaTest(unittest.TestCase):
    def test_valid_payload(self):
        bench.validate_parity(make_parity())

    def test_additive_fields_allowed(self):
        payload = make_parity()
        payload["extra"] = 1
        payload["entries"][0]["extra"] = 1
        bench.validate_parity(payload)

    def test_embedded_server_artifact_is_typed(self):
        payload = make_parity()
        payload["entries"][0]["artifact"]["prompt_tokens"] = "64"
        with self.assertRaises(bench.BenchError):
            bench.validate_parity(payload)

    def test_artifact_status_must_agree_with_the_entry(self):
        payload = make_parity()
        payload["entries"][0]["status"] = "fail"
        with self.assertRaises(bench.BenchError):
            bench.validate_parity(payload)

    def test_artifact_may_be_absent_on_a_failing_entry(self):
        payload = make_parity()
        payload["status"] = "failed"
        payload["entries"][0]["status"] = "fail"
        del payload["entries"][0]["artifact"]
        bench.validate_parity(payload)

    def test_status_must_match_the_entries(self):
        payload = make_parity()
        payload["status"] = "failed"
        with self.assertRaises(bench.BenchError):
            bench.validate_parity(payload)

    def test_wrong_type_fails(self):
        payload = make_parity()
        payload["suite"]["version"] = 0
        with self.assertRaises(bench.BenchError):
            bench.validate_parity(payload)

    def test_missing_required_fails(self):
        payload = make_parity()
        del payload["status"]
        with self.assertRaises(bench.BenchError):
            bench.validate_parity(payload)

    def test_embedded_compare_report_is_typed(self):
        payload = make_parity()
        payload["entries"].append({
            "id": "logits-4", "kind": "logits", "status": "pass", "log": "log",
            "compare": make_compare_report()})
        bench.validate_parity(payload)
        payload["entries"][-1]["compare"]["top1_match"] = "yes"
        with self.assertRaises(bench.BenchError):
            bench.validate_parity(payload)

    def test_embedded_token_report_uses_its_own_schema(self):
        payload = make_parity()
        report = make_token_compare_report()
        payload["entries"].append({"id": "gen-8", "kind": "generation",
                                   "status": "pass", "log": "log",
                                   "compare": report})
        bench.validate_parity(payload)
        payload["entries"][-1]["compare"] = make_compare_report()
        with self.assertRaises(bench.BenchError):
            bench.validate_parity(payload)
        # An unknown kind must not silently fall back to the logits contract.
        payload["entries"][-1]["kind"] = "server"
        payload["entries"][-1]["compare"] = report
        with self.assertRaises(bench.BenchError):
            bench.validate_parity(payload)

    def test_read_parity_validates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parity.json"
            bench.write_json(path, make_parity())
            self.assertEqual(bench.read_parity(path), make_parity())
            bench.write_json(path, {"schema": "readout-parity.v1"})
            with self.assertRaises(bench.BenchError):
                bench.read_parity(path)


class ParityArtifactTest(unittest.TestCase):
    def test_loads_matching_artifact(self):
        data = make_server_artifact()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            bench.write_json(path, data)
            artifact, error = bench.parity_artifact(path, "pass")
        self.assertEqual(artifact, data)
        self.assertIsNone(error)

    def test_schema_drift_is_an_error(self):
        data = make_server_artifact()
        data["transports"]["stream"]["matched_prefix"] = "8"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            bench.write_json(path, data)
            artifact, error = bench.parity_artifact(path, "pass")
        self.assertIsNone(artifact)
        self.assertIn("schema errors", error)

    def test_status_mismatch_is_an_error(self):
        data = make_server_artifact()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            bench.write_json(path, data)
            artifact, error = bench.parity_artifact(path, "fail")
        self.assertIsNone(artifact)
        self.assertIn("status differs", error)

    def test_non_object_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            bench.write_json(path, ["not", "an", "object"])
            artifact, error = bench.parity_artifact(path, "pass")
        self.assertIsNone(artifact)
        self.assertIn("not an object", error)

    def test_missing_artifact_fails_a_passing_entry(self):
        artifact, error = bench.parity_artifact(
            Path("/nonexistent/parity.json"), "pass")
        self.assertIsNone(artifact)
        self.assertIn("no parity artifact", error)

    def test_missing_artifact_keeps_a_failing_entry_cause(self):
        artifact, error = bench.parity_artifact(
            Path("/nonexistent/parity.json"), "fail")
        self.assertIsNone(artifact)
        self.assertIsNone(error)


def make_compare_report(**overrides):
    report = {
        "schema": "instinct-compare.v1",
        "ok": True,
        "mismatches": 0,
        "first_bad": None,
        "max_abs": 0.0,
        "max_rel": 0.0,
        "top1_actual": 7,
        "top1_expected": 7,
        "top1_match": True,
        "top1_gated": None,
        "margin_actual": 1.5,
        "margin_expected": 1.5,
        "kl_expected_actual": 0.0,
        "topk": 10,
        "topk_overlap": 10,
    }
    report.update(overrides)
    return report


def make_token_compare_report(**overrides):
    report = {"schema": "instinct-token-compare.v1", "ok": True,
              "tokens": 8, "expected_tokens": 8, "matched_prefix": 8}
    report.update(overrides)
    return report


class CompareReportTest(unittest.TestCase):
    def write_report(self, report):
        path = self.tmp / "compare.json"
        bench.write_json(path, report)
        return path

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_passing_report_is_recorded(self):
        report, error = bench.compare_report(self.write_report(make_compare_report()),
                                             "pass", "logits")
        self.assertEqual(report["schema"], "instinct-compare.v1")
        self.assertIsNone(error)

    def test_missing_report_fails_a_passing_entry(self):
        report, error = bench.compare_report(
            self.tmp / "absent.json", "pass", "logits")
        self.assertIsNone(report)
        self.assertIn("no compare report", error)

    def test_missing_report_keeps_a_failing_entry_cause(self):
        report, error = bench.compare_report(
            self.tmp / "absent.json", "fail", "generation")
        self.assertIsNone(report)
        self.assertIsNone(error)

    def test_generation_report_uses_the_token_schema(self):
        path = self.tmp / "tokens.json"
        bench.write_json(path, make_token_compare_report(tokens=16,
                                                         expected_tokens=16,
                                                         matched_prefix=16))
        report, error = bench.compare_report(path, "pass", "generation")
        self.assertEqual(report["matched_prefix"], 16)
        self.assertIsNone(error)
        # A logits-shaped report must not pass as a generation one.
        report, error = bench.compare_report(
            self.write_report(make_compare_report()), "pass", "generation")
        self.assertIsNone(report)
        self.assertIn("schema errors", error)

    def test_verdict_mismatch_is_an_error(self):
        path = self.write_report(make_compare_report(ok=False, mismatches=3))
        report, error = bench.compare_report(path, "pass", "logits")
        self.assertIsNone(report)
        self.assertIn("verdict differs", error)

    def test_schema_violation_is_an_error(self):
        path = self.write_report(make_compare_report(top1_match="yes"))
        report, error = bench.compare_report(path, "pass", "logits")
        self.assertIsNone(report)
        self.assertIn("schema errors", error)


def make_gate():
    return {"schema": "readout-gate.v1", "status": "pass",
            "checks": [{"case": "ctx-1024", "metric": "decode",
                        "status": "ok"}],
            "run_id": "run-1", "baseline_id": "baseline-1"}


def pass_gate(run_id, *, baseline_id="baseline-1"):
    gate = make_gate()
    gate.update(run_id=run_id, status="pass", promotable=True, parity="ok",
                baseline_id=baseline_id)
    return gate


def standard_readout_run():
    run = make_run(tier="standard")
    run["code"]["commit"] = "a" * 40
    cases = {}
    for case_id, prefill, decode in (
            ("ctx-128", 518.0, 71.8), ("ctx-1024", 496.6, 69.9),
            ("ctx-4096", 468.2, 67.5), ("ctx-32768", 329.2, 54.0)):
        cases[case_id] = make_case(case_id, prefill=prefill, decode=decode)
    run["cases"] = cases
    run["case_ids"] = list(cases)
    run["cases_expected"] = list(cases)
    return run


def llama_reference():
    return {
        "schema": "instinct-llama-reference.v1",
        "build": "fa3645fe",
        "measured_at": "2026-11-10",
        "source": "test",
        "prefill_tokens_per_s": {"ctx-128": 1973.2, "ctx-1024": 1892.6,
                                 "ctx-4096": 1855.8, "ctx-32768": 1709.4},
        "decode_tokens_per_s": {"ctx-128": 72.71, "ctx-1024": 72.60,
                                "ctx-4096": 71.91, "ctx-32768": 66.99},
    }


def serving_reference():
    return {
        "schema": "instinct-serving-readout.v1",
        "measured_at": "2026-11-10",
        "engine_commit": "5975179",
        "source": "test",
        "rows": [
            {"concurrency": 1, "llama_tokens_per_s": 56.6,
             "instinct_tokens_per_s": 60.5, "llama_requests_per_s": 1.77,
             "instinct_requests_per_s": 1.89, "llama_wall_s": 0.565,
             "instinct_wall_s": 0.529},
            {"concurrency": 8, "llama_tokens_per_s": 133.7,
             "instinct_tokens_per_s": 137.0, "llama_requests_per_s": 4.18,
             "instinct_requests_per_s": 4.28, "llama_wall_s": 1.893,
             "instinct_wall_s": 1.811},
        ],
    }


class RunGateSchemaTest(unittest.TestCase):
    def test_run_fixture_validates(self):
        bench.validate_run(make_run())

    def test_run_missing_status_fails(self):
        run = make_run()
        del run["status"]
        with self.assertRaises(bench.BenchError):
            bench.validate_run(run)

    def test_gate_fixture_validates(self):
        bench.validate_gate(make_gate())

    def test_gate_missing_checks_fails(self):
        gate = make_gate()
        del gate["checks"]
        with self.assertRaises(bench.BenchError):
            bench.validate_gate(gate)

    def test_read_run_validates(self):
        run = make_run()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            bench.write_json(path, run)
            self.assertEqual(bench.read_run(path), run)


class BaselineSchemaTest(unittest.TestCase):
    def test_fixture_validates(self):
        bench.validate_baseline(make_baseline())

    def test_missing_updated_at_fails(self):
        baseline = make_baseline()
        del baseline["updated_at"]
        with self.assertRaises(bench.BenchError):
            bench.validate_baseline(baseline)


class ServerStopTest(unittest.TestCase):
    def process(self):
        process = mock.Mock()
        process.poll.return_value = None
        process.wait.return_value = 0
        return process

    def test_running_server_is_signalled_once(self):
        process = self.process()
        self.assertEqual(bench.stop_server(process), 0)
        process.terminate.assert_called_once()

    def test_exited_server_is_not_signalled(self):
        # A second SIGTERM means "exit now" to the server, which would cut a
        # drain short; an already-exited process must not be signalled.
        process = self.process()
        process.returncode = 0
        process.poll.return_value = 0
        self.assertEqual(bench.stop_server(process), 0)
        process.terminate.assert_not_called()

    def test_wait_exit_kills_a_hung_server(self):
        process = mock.Mock()
        process.wait.side_effect = [subprocess.TimeoutExpired("x", 1), 0]
        self.assertIsNone(bench.wait_exit(process, 1))
        process.kill.assert_called_once()

    def test_wait_exit_reports_the_exit_code(self):
        process = mock.Mock()
        process.wait.return_value = 0
        self.assertEqual(bench.wait_exit(process, 1), 0)
        process.kill.assert_not_called()


class HttpFailureTest(unittest.TestCase):
    def test_json_transport_error_is_partial(self):
        with mock.patch.object(bench, "_open", side_effect=OSError("down")):
            with self.assertRaises(bench.BenchError) as caught:
                bench.http_json("http://x", 1.0, b"")
        self.assertEqual(caught.exception.code, bench.EXIT_PARTIAL)

    def test_sse_transport_error_is_partial(self):
        with mock.patch.object(bench, "_open", side_effect=OSError("down")):
            with self.assertRaises(bench.BenchError) as caught:
                list(bench.http_sse("http://x", 1.0, b""))
        self.assertEqual(caught.exception.code, bench.EXIT_PARTIAL)


class StatsTest(unittest.TestCase):
    def test_median_mad(self):
        result = bench.median_mad([1.0, 2.0, 3.0])
        self.assertEqual(result["median"], 2.0)
        self.assertEqual(result["n"], 3)
        # Stored MAD already includes the 1.4826 normal-consistency factor.
        self.assertAlmostEqual(result["mad"], 1.4826)

    def test_empty(self):
        self.assertIsNone(bench.median_mad([])["median"])

    def test_prompt_bytes_and_csv(self):
        self.assertEqual(bench.prompt_bytes([1, 2, 3]),
                         b"\x01\x00\x00\x00\x02\x00\x00\x00\x03\x00\x00\x00")
        self.assertEqual(bench.token_csv([1, 2, 3]), "1,2,3")

    def test_suite_catalog_and_tier_digest(self):
        suite = bench.load_suite(bench.DEFAULT_SUITE)
        smoke = bench.effective_cases(suite, "smoke")
        self.assertEqual([case["id"] for case in smoke], ["ctx-128", "ctx-1024"])
        self.assertNotEqual(bench.tier_digest(suite, "smoke"),
                            bench.tier_digest(suite, "standard"))
        # Editing an unrelated tier case must not stale this tier.
        before = bench.tier_digest(suite, "smoke")
        suite["cases"]["ctx-131072"]["decode_steps"] = 8
        self.assertEqual(before, bench.tier_digest(suite, "smoke"))
        self.assertNotEqual(before, bench.tier_digest(suite, "long"))


class GateTest(unittest.TestCase):
    def test_flat_pass(self):
        gate, code = bench.evaluate_gate(make_run(), make_baseline())
        self.assertEqual(code, bench.EXIT_OK)
        self.assertEqual(gate["status"], "pass")
        self.assertAlmostEqual(gate["score"], 1.0)
        self.assertFalse(gate["promotable"])

    def test_regression_needs_confirmation(self):
        run = make_run(make_case(decode=50.0))
        gate, code = bench.evaluate_gate(run, make_baseline())
        self.assertEqual(code, bench.EXIT_REGRESSION)
        self.assertEqual(gate["status"], "needs-confirm")
        self.assertIn("ctx-1024/decode_tokens_per_s", gate["regressions"])

    def test_confirmed_regression(self):
        run = make_run(make_case(decode=50.0))
        confirm = make_run(make_case(decode=50.0), purpose="confirm",
                           run_id="20261029T000001Z-abc123def456-aabbcd")
        gate, code = bench.evaluate_gate(run, make_baseline(), confirm=confirm)
        self.assertEqual(code, bench.EXIT_REGRESSION)
        self.assertEqual(gate["status"], "regressed")
        self.assertIn("ctx-1024/decode_tokens_per_s", gate["confirm_regressions"])

    def test_confirm_missing_metric_is_partial(self):
        run = make_run(make_case(decode=50.0))
        confirm = make_run(make_case(decode=50.0), purpose="confirm",
                           run_id="20261029T000001Z-abc123def456-aabbcd")
        confirm["cases"]["ctx-1024"]["stats"]["decode_tokens_per_s"] = {
            "median": None, "mad": None, "n": 0}
        gate, code = bench.evaluate_gate(run, make_baseline(), confirm=confirm)
        self.assertEqual(code, bench.EXIT_PARTIAL)
        self.assertEqual(gate["status"], "partial-confirm")

    def test_confirm_from_other_commit_is_stale(self):
        run = make_run(make_case(decode=50.0))
        confirm = make_run(make_case(decode=50.0), purpose="confirm",
                           run_id="20261029T000001Z-abc123def456-aabbcd")
        confirm["code"]["commit"] = "f" * 40
        gate, code = bench.evaluate_gate(run, make_baseline(), confirm=confirm)
        self.assertEqual(code, bench.EXIT_STALE)
        self.assertEqual(gate["status"], "stale-confirm")

    def test_unstable_confirmation_passes(self):
        run = make_run(make_case(decode=50.0))
        confirm = make_run(make_case(decode=60.0), purpose="confirm",
                           run_id="20261029T000002Z-abc123def456-aabbce")
        gate, code = bench.evaluate_gate(run, make_baseline(), confirm=confirm)
        self.assertEqual(code, bench.EXIT_OK)
        self.assertEqual(gate["status"], "unstable")

    def test_progress_and_promote_only_score(self):
        run = make_run()
        run["cases"]["ctx-1024"] = make_case(prefill=1100.0, decode=66.0,
                                             promote=True)
        run["cases"]["ctx-128"] = make_case("ctx-128", decode=30.0,
                                            promote=False)
        baseline = make_baseline()
        baseline["tiers"]["smoke"]["cases"]["ctx-128"] = {
            "prompt_tokens": 128, "prompt_sha256": "a" * 64,
            "decode_steps": 16, "promote": False,
            "metrics": {
                "prefill_tokens_per_s": stats(1000.0),
                "decode_tokens_per_s": stats(60.0),
                "peak_device_bytes": stats(1_000_000),
            }}
        gate, code = bench.evaluate_gate(run, baseline)
        # 30 vs 60 is a regression, but the non-promote case still gates.
        self.assertEqual(code, bench.EXIT_REGRESSION)
        self.assertAlmostEqual(gate["score"], 66.0 / 60.0)

    def test_promotable_requires_parity_and_score(self):
        run = make_run(make_case(prefill=1100.0, decode=66.0))
        baseline = make_baseline()
        baseline["tiers"]["smoke"]["promotion"] = True
        parity = {"schema": bench.PARITY_SCHEMA, "status": "ok",
                  "model_sha256": "d" * 64, "backend": "cuda",
                  "code": {"commit": "c" * 40, "dirty": False},
                  "build": make_build(),
                  "suite": {"parity_sha256": "a" * 64}}
        gate, code = bench.evaluate_gate(run, baseline, parity=parity)
        self.assertEqual(code, bench.EXIT_OK)
        self.assertTrue(gate["promotable"])
        gate, _ = bench.evaluate_gate(make_run(), baseline, parity=parity)
        self.assertFalse(gate["promotable"])
        smoke = make_baseline()
        gate, _ = bench.evaluate_gate(make_run(make_case(decode=66.0)), smoke,
                                      parity=parity)
        self.assertFalse(gate["promotable"])

    def test_wall_and_rss_are_trend_only(self):
        run = make_run()
        run["cases"]["ctx-1024"]["stats"]["wall_s"] = stats(100.0)
        run["cases"]["ctx-1024"]["stats"]["max_rss_kb"] = stats(10_000_000)
        gate, code = bench.evaluate_gate(run, make_baseline())
        self.assertEqual(code, bench.EXIT_OK)
        self.assertEqual(gate["status"], "pass")

    def test_missing_required_metric_blocks_promotion(self):
        run = make_run()
        run["cases"]["ctx-1024"]["stats"]["peak_device_bytes"] = {
            "median": None, "mad": None, "n": 0}
        baseline = make_baseline()
        baseline["tiers"]["smoke"]["promotion"] = True
        parity = {"schema": bench.PARITY_SCHEMA, "status": "ok",
                  "model_sha256": "d" * 64, "backend": "cuda",
                  "code": {"commit": "c" * 40, "dirty": False},
                  "build": make_build(),
                  "suite": {"parity_sha256": "a" * 64}}
        gate, code = bench.evaluate_gate(run, baseline, parity=parity)
        self.assertEqual(code, bench.EXIT_OK)
        self.assertIn("ctx-1024/peak_device_bytes", gate["missing_required"])
        self.assertFalse(gate["promotable"])

    def test_memory_regression(self):
        baseline = make_baseline(make_case(memory=1_000_000_000))
        run = make_run(make_case(memory=2_000_000_000))
        gate, code = bench.evaluate_gate(run, baseline)
        self.assertEqual(code, bench.EXIT_REGRESSION)
        self.assertIn("ctx-1024/peak_device_bytes", gate["regressions"])

    def test_dirty_and_stale(self):
        gate, code = bench.evaluate_gate(make_run(dirty=True), make_baseline())
        self.assertEqual(code, bench.EXIT_STALE)
        self.assertEqual(gate["status"], "dirty")
        run = make_run()
        run["suite"]["sha256"] = "f" * 64
        gate, code = bench.evaluate_gate(run, baseline=make_baseline())
        self.assertEqual(code, bench.EXIT_STALE)
        self.assertEqual(gate["status"], "stale")

    def test_prompt_hash_mismatch(self):
        run = make_run(make_case(prompt_sha="f" * 64))
        gate, code = bench.evaluate_gate(run, make_baseline())
        self.assertEqual(code, bench.EXIT_STALE)
        self.assertEqual(gate["status"], "stale")

    def test_gpu_preflight_not_clear(self):
        run = make_run()
        run["gpu_preflight"] = {"status": "bypassed", "processes": []}
        gate, code = bench.evaluate_gate(run, make_baseline())
        self.assertEqual(code, bench.EXIT_NOISY)
        self.assertEqual(gate["status"], "noisy")

    def test_partial_samples(self):
        run = make_run(make_case(samples=1))
        gate, code = bench.evaluate_gate(run, make_baseline())
        self.assertEqual(code, bench.EXIT_PARTIAL)
        self.assertEqual(gate["status"], "partial")

    def test_hot_gpu_is_noisy(self):
        run = make_run()
        for sample in run["cases"]["ctx-1024"]["samples"]:
            sample["gpu_temperature_c"] = 85.0
        gate, code = bench.evaluate_gate(run, make_baseline())
        self.assertEqual(code, bench.EXIT_NOISY)
        self.assertEqual(gate["status"], "noisy")

    def test_parity_failure(self):
        parity = {"schema": bench.PARITY_SCHEMA, "status": "failed",
                  "model_sha256": "d" * 64, "backend": "cuda",
                  "code": {"commit": "c" * 40, "dirty": False},
                  "build": make_build(),
                  "suite": {"parity_sha256": "a" * 64}}
        gate, code = bench.evaluate_gate(make_run(), make_baseline(),
                                         parity=parity)
        self.assertEqual(code, bench.EXIT_REGRESSION)
        self.assertEqual(gate["status"], "parity-failed")
        self.assertFalse(gate["promotable"])


class AttestationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def fake_binary(self, body: str) -> Path:
        binary = self.tmp / "fake-cli"
        binary.write_text(f"#!/usr/bin/env python3\n{body}", encoding="utf-8")
        binary.chmod(0o755)
        return binary

    def test_attested_build_matches(self):
        self.assertIsNone(bench.attestation_mismatch(make_build(), make_code()))
        self.assertIsNone(bench.attestation_mismatch(make_build(dirty=True),
                                                     make_code(dirty=True)))

    def test_unattested_builds(self):
        cases = [
            (make_build(commit=None), "does not report"),
            (make_build(commit="a" * 40), "built from aaaaaaaaaaaa, not ccc"),
            (make_build(dirty=True), "dirty tree"),
        ]
        for build, expected in cases:
            with self.subTest(expected=expected):
                self.assertIn(expected,
                              bench.attestation_mismatch(build, make_code()))

    def test_reads_refuse_stale_binaries(self):
        stale = make_build(commit="a" * 40)
        for name, payload, reader in (
                ("run", make_run(), bench.read_run),
                ("parity", make_parity(), bench.read_parity)):
            with self.subTest(name=name):
                payload["build"] = stale
                path = self.tmp / f"{name}.json"
                bench.write_json(path, payload)
                with self.assertRaises(bench.BenchError) as caught:
                    reader(path)
                self.assertEqual(caught.exception.code, bench.EXIT_STALE)
                self.assertIn("engine binary is built from", str(caught.exception))

    def test_reads_accept_attested_binaries(self):
        for name, payload, reader in (("run", make_run(), bench.read_run),
                                      ("parity", make_parity(), bench.read_parity)):
            with self.subTest(name=name):
                path = self.tmp / f"{name}.json"
                bench.write_json(path, payload)
                self.assertEqual(reader(path)["build"]["build_commit"],
                                 "c" * 40)

    def test_binary_reports_its_stamp(self):
        binary = self.fake_binary(
            "print('{\"schema\":\"instinct-build.v1\",\"commit\":\""
            + "a" * 40 + "\",\"dirty\":false}')\n")
        self.assertEqual(bench.binary_build_info(binary),
                         {"build_commit": "a" * 40, "build_dirty": False})

    def test_unknown_commit_is_unattested(self):
        binary = self.fake_binary(
            "print('{\"schema\":\"instinct-build.v1\",\"commit\":null,"
            "\"dirty\":true}')\n")
        self.assertEqual(bench.binary_build_info(binary),
                         {"build_commit": None, "build_dirty": True})

    def test_malformed_report_answers_nothing(self):
        binary = self.fake_binary(
            "print('{\"schema\":\"instinct-build.v1\",\"commit\":\"x\","
            "\"dirty\":false}')\n")
        self.assertEqual(bench.binary_build_info(binary),
                         {"build_commit": None, "build_dirty": None})

    def test_binary_without_stamp_answers_nothing(self):
        binary = self.fake_binary("import sys\nsys.exit(2)\n")
        self.assertEqual(bench.binary_build_info(binary),
                         {"build_commit": None, "build_dirty": None})


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.out = self.tmp / "handoff.json"

    def write(self, gate=None):
        run = make_run()
        run_path = self.tmp / "results" / run["run_id"] / "run.json"
        args = SimpleNamespace(handoff_out=self.out)
        with contextlib.redirect_stdout(io.StringIO()):
            bench._write_handoff(args, run, run_path, gate)
        return bench.read_json(self.out)

    def test_pointer_carries_what_a_caller_cannot_derive(self):
        payload = self.write({"status": "pass"})
        bench.validate_handoff(payload)
        self.assertEqual(payload["run_id"], make_run()["run_id"])
        self.assertTrue(payload["run_path"].endswith("/run.json"))
        self.assertTrue(payload["gate_path"].endswith("/gate.json"))
        self.assertEqual(payload["gate_status"], "pass")

    def test_gate_fields_are_null_without_a_gate(self):
        payload = self.write(None)
        self.assertIsNone(payload["gate_path"])
        self.assertIsNone(payload["gate_status"])

    def test_no_flag_writes_nothing(self):
        args = SimpleNamespace(handoff_out=None)
        bench._write_handoff(args, make_run(), self.tmp / "run.json", None)
        self.assertFalse(self.out.exists())


class AcceptTest(unittest.TestCase):
    def test_tier_baseline(self):
        first = make_run()
        second = make_run()
        tier = bench._merge_tier_baseline(first, second, 0.03)
        self.assertEqual(tier["reps_min"], 3)
        self.assertEqual(tier["accepted_runs"][0], first["run_id"])
        self.assertTrue(tier["cases"]["ctx-1024"].get("gate", True))
        self.assertIn("accepted_manifests", tier)
        self.assertAlmostEqual(
            tier["cases"]["ctx-1024"]["metrics"]["decode_tokens_per_s"]["median"],
            60.0)

    def test_tolerance(self):
        first = make_run()
        second = make_run(make_case(decode=70.0))
        with self.assertRaises(bench.BenchError):
            bench._merge_tier_baseline(first, second, 0.03)

    def test_identity_rejects_other_commit(self):
        first = make_run()
        second = make_run()
        second["code"]["commit"] = "e" * 40
        self.assertEqual(bench._accept_identity(first, second), "commit mismatch")


class ManifestTest(unittest.TestCase):
    def test_valid_manifest_passes_schema(self):
        schema = bench.read_json(bench.MANIFEST_SCHEMA_PATH)
        manifest = {
            "schema_version": bench.MANIFEST_SCHEMA,
            "run_id": "20261029T000000Z-abc123def456-aabbcc",
            "created_at": "2026-10-29T00:00:00Z",
            "producer": {"name": "bench.py", "version": "1"},
            "code": {"commit": "c" * 40, "dirty": False, "diff_sha256": None},
            "suite": {"id": "s", "version": 1, "tier": "smoke",
                      "sha256": "b" * 64, "file_sha256": "c" * 64,
                      "parity_sha256": "a" * 64},
            "model": {"path": "m", "sha256": "d" * 64, "bytes": 1},
            "backend": "cuda",
            "measurement": {"kind": "cold-process", "reps": 3, "warmup": 0,
                            "prefill_chunk": 128},
            "seed": None,
            "config_sha256": "e" * 64,
            "kernel_tier": "A",
            "adapter": None,
            "purpose": "measure",
            "case_ids": ["ctx-128"],
            "gpu_preflight": {"status": "clear"},
            "build": {"cli_path": "cli", "cli_sha256": "f" * 64,
                      "build_commit": "c" * 40, "build_dirty": False,
                      "cmake_build_type": "Release", "cuda_arch": "90",
                      "compiler": "clang"},
            "hardware": {"cpu": "cpu", "os": "linux",
                         "cuda_visible_devices": "1",
                         "gpus": [{
                "index": 1, "name": "H800", "uuid": "GPU-1", "driver": "590",
                "memory_total_mib": 81559}]},
            "artifacts": {"run_json": "run.json"},
        }
        errors = []
        bench._validate(manifest, schema, "manifest", errors)
        self.assertEqual(errors, [])
        manifest["suite"].pop("file_sha256")
        errors = []
        bench._validate(manifest, schema, "manifest", errors)
        self.assertTrue(any("file_sha256" in error for error in errors))


class PlanVariantsTest(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(server_bench.plan_variants(None, None, None, False),
                         [(server_bench.DEFAULT_CACHE_TOKENS, None)])

    def test_entries_sweep_keeps_default_budget(self):
        self.assertEqual(
            server_bench.plan_variants(None, None, [2, 4], False),
            [(server_bench.DEFAULT_CACHE_TOKENS, 2),
             (server_bench.DEFAULT_CACHE_TOKENS, 4)])

    def test_matrix_expands_both_axes(self):
        self.assertEqual(
            server_bench.plan_variants(None, [2048, 4096], [2, 4], False),
            [(2048, 2), (2048, 4), (4096, 2), (4096, 4)])

    def test_compare_cache_adds_one_disabled_variant(self):
        self.assertEqual(
            server_bench.plan_variants(None, [4096], [2, 4], True),
            [(0, 2), (4096, 2), (4096, 4)])

    def test_disabled_specs_collapse(self):
        self.assertEqual(
            server_bench.plan_variants(None, [0, 4096], [0, 4], False),
            [(0, 0), (4096, 4)])


class LaunchedShapeTest(unittest.TestCase):
    def test_unset_flags_are_not_compared(self):
        args = SimpleNamespace(backend="cuda", prefill_chunk=128,
                               max_concurrency=None, max_queued=None)
        self.assertEqual(server_bench.launched_shape(args),
                         {"backend": "cuda", "prefill_chunk": 128})

    def test_explicit_flags_are_compared(self):
        args = SimpleNamespace(backend="cuda", prefill_chunk=128,
                               max_concurrency=2, max_queued=8)
        self.assertEqual(server_bench.launched_shape(args),
                         {"backend": "cuda", "prefill_chunk": 128,
                          "max_concurrency": 2, "max_queued": 8})

    def test_echo_mismatch_names_the_field(self):
        error, = server_bench.echo_errors(
            {"backend": "cpu", "prefill_chunk": 128},
            {"backend": "cuda", "prefill_chunk": 128})
        self.assertIn("backend", error)
        self.assertIn("cpu", error)

    def test_a_matching_echo_has_no_errors(self):
        self.assertEqual(server_bench.echo_errors(
            {"backend": "cuda", "prefill_chunk": 128},
            {"backend": "cuda", "prefill_chunk": 128}), [])


class ConsistentModelTest(unittest.TestCase):
    def test_one_shape_is_returned(self):
        model = {"context_length": 8, "mtp": True}
        self.assertEqual(server_bench.consistent_model(
            [({}, model), ({}, dict(model))]), model)

    def test_a_different_variant_shape_fails(self):
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.consistent_model([({}, {"mtp": True}),
                                           ({}, {"mtp": False})])
        self.assertEqual(caught.exception.code, bench.EXIT_REGRESSION)
        self.assertIn("variant 1", str(caught.exception))


class PreflightTest(unittest.TestCase):
    MODEL = {"context_length": 16, "max_samples": 16,
             "max_body_bytes": 1 << 20, "vocab_size": 1000}

    @staticmethod
    def plan(mode="generate", prompt_len=8, body=b"1,2", samples=1,
             output=None, start=1):
        output = (8 if mode == "generate" else 15) if output is None else output
        return [server_bench.PlannedRequest(
            "/generate" if mode == "generate" else "/score", body,
            prompt_len, output, samples, mode, "", start)]

    def test_a_fitting_generate_workload_passes(self):
        server_bench.preflight(self.MODEL, self.plan())

    def test_generate_context_overflow_names_the_numbers(self):
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.preflight({**self.MODEL, "context_length": 15},
                                   self.plan())
        self.assertEqual(caught.exception.code, bench.EXIT_USAGE)
        self.assertIn("prompt 8 + output 8 = 16", str(caught.exception))

    def test_score_does_not_consume_the_last_continuation_token(self):
        plan = self.plan(mode="score")
        server_bench.preflight({**self.MODEL, "context_length": 23}, plan)
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.preflight({**self.MODEL, "context_length": 22}, plan)
        self.assertIn("output 15", str(caught.exception))

    def test_n_past_max_samples_is_refused(self):
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.preflight({**self.MODEL, "max_samples": 16},
                                   self.plan(samples=17))
        self.assertEqual(caught.exception.code, bench.EXIT_USAGE)
        self.assertIn("max_samples 16", str(caught.exception))

    def test_an_oversized_score_body_is_refused(self):
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.preflight(
                {**self.MODEL, "context_length": 64, "max_body_bytes": 16},
                self.plan(mode="score", body=b"x" * 32))
        self.assertEqual(caught.exception.code, bench.EXIT_USAGE)
        self.assertIn("max_body_bytes", str(caught.exception))

    def test_a_high_range_prompt_is_checked_against_vocab(self):
        plan = self.plan(start=995)
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.preflight({**self.MODEL, "vocab_size": 1000}, plan)
        self.assertEqual(caught.exception.code, bench.EXIT_USAGE)
        self.assertIn("vocab_size 1000", str(caught.exception))
        # A server that does not advertise the bound cannot be preflighted.
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.preflight(
                {k: v for k, v in self.MODEL.items() if k != "vocab_size"},
                plan)
        self.assertEqual(caught.exception.code, bench.EXIT_REGRESSION)

    def test_a_missing_advertised_bound_is_a_regression(self):
        model = {"max_samples": 16, "max_body_bytes": 1 << 20}
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.preflight(model, self.plan())
        self.assertEqual(caught.exception.code, bench.EXIT_REGRESSION)
        self.assertIn("context_length", str(caught.exception))

    def test_no_requests_means_nothing_to_check(self):
        server_bench.preflight({}, [])


class ServerBenchStreamTest(unittest.TestCase):
    STATS = {"prefill_cache_hits": 0, "prefill_cache_misses": 0,
             "prefill_cache_prefix_hits": 0, "prefill_cache_reused_tokens": 0,
             "prefill_cache_evictions": 0, "requests": 0,
             "prefill_cache_capacity_tokens": 32768,
             "prefill_cache_capacity_entries": 8}

    def args(self, speculative=False, stream=True, concurrency=0,
             prompt_tokens=4):
        return SimpleNamespace(
            server=Path("instinct-server"), model=Path("model.gguf"),
            backend="cuda", prefill_chunk=128, max_concurrency=None,
            max_queued=None, startup_timeout_s=180.0, request_timeout_s=600.0,
            mode="generate", stream=stream, max_new_tokens=4, n=1,
            requests=1, prompt_tokens=prompt_tokens, pattern="alternate",
            hot_prompts=4, suffix_tokens=None, continuations=None,
            continuation_tokens=None, concurrency=concurrency,
            burst_prompt_start=server_bench.BURST_PROMPT_START,
            speculative=speculative)

    def streamed(self, tokens=(1, 2, 3, 4), finish="max_tokens",
                 drafts=None, accepted=None, token_times=None):
        return bench.StreamResult(
            wall_s=0.5, ttft_s=0.1, tokens=list(tokens),
            finish_reason=finish,
            timings={"queue_ms": 0.0, "prompt_n": 0, "cache_n": 4,
                     "prompt_ms": 0.0, "predicted_n": len(tokens),
                     "predicted_ms": 0.2,
                     "decode_steps": (drafts if drafts is not None
                                      else len(tokens) - 1)},
            speculative_drafts=drafts, speculative_accepted=accepted,
            token_times=tuple(token_times or ()))

    def run_variant(self, streamed, speculative=False, mtp=True, stream=True):
        return self.run_variant_pair(streamed, speculative, mtp, stream)[0]

    def run_variant_pair(self, streamed, speculative=False, mtp=True,
                         stream=True, context=64, concurrency=0,
                         prompt_tokens=4, burst=False):
        after = dict(self.STATS, prefill_cache_hits=1,
                     prefill_cache_reused_tokens=4, requests=1)
        model = {server_bench.MAX_SCORE_LIMIT_KEY: 16, "mtp": mtp,
                 "backend": "cuda", "prefill_chunk": 128,
                 "context_length": context, "max_samples": 16,
                 "max_body_bytes": 1 << 20, "vocab_size": 300000,
                 "prefill_cache_capacity_tokens": 32768,
                 "prefill_cache_capacity_entries": 8}
        with mock.patch.multiple(
                server_bench.bench,
                start_server=mock.Mock(return_value=(mock.Mock(), "log")),
                stop_server=mock.Mock(), check_gpu_idle=mock.Mock(),
                http_json=mock.Mock(return_value=(0.1, model)),
                instinct_stream=mock.Mock(return_value=streamed)), \
                mock.patch.object(server_bench, "read_stats",
                                  side_effect=[self.STATS, after]):
            args = self.args(speculative, stream, concurrency, prompt_tokens)
            plan = server_bench.sequential_plan(args, [("1,2,3,4", 4)])
            burst = server_bench.burst_plan(args) if burst else []
            return server_bench.run_variant(
                args, 32768, None, plan, burst, 1, {"gpus": []})

    def test_the_advertised_model_is_returned_with_the_variant(self):
        variant, model = self.run_variant_pair(self.streamed())
        self.assertIs(model["mtp"], True)
        self.assertEqual(model[server_bench.MAX_SCORE_LIMIT_KEY], 16)
        # The variant block is the measurement; the advertised shape is the
        # run's, so it is not repeated inside every variant.
        self.assertNotIn("server_model", variant)

    def test_an_over_context_workload_is_a_usage_error(self):
        with self.assertRaises(bench.BenchError) as caught:
            self.run_variant_pair(self.streamed(), context=4)
        self.assertEqual(caught.exception.code, bench.EXIT_USAGE)
        self.assertIn("context_length", str(caught.exception))

    def test_an_over_context_burst_prompt_is_refused(self):
        # The sequential prompt (4) fits; the burst prompts use prompt_tokens
        # (8), so only including them in the preflight makes this fail.
        with self.assertRaises(bench.BenchError) as caught:
            self.run_variant_pair(self.streamed(), context=10, prompt_tokens=8,
                                  concurrency=2, burst=True)
        self.assertEqual(caught.exception.code, bench.EXIT_USAGE)
        self.assertIn("prompt 8", str(caught.exception))

    def test_the_stream_flag_rides_on_the_generate_body(self):
        body = server_bench.generate_request(self.args(), "1,2", stream=True)
        self.assertIn(b"stream=1", body)
        # EOS off is what makes the full-budget check below constructive.
        self.assertIn(b"eos=-1", body)
        # The default body is the JSON client's; stream is opt-in.
        self.assertNotIn(b"stream=1",
                         server_bench.generate_request(self.args(), "1,2"))

    def test_the_speculative_flag_rides_on_the_generate_body(self):
        self.assertIn(b"speculative=1", server_bench.generate_request(
            self.args(speculative=True), "1,2"))
        self.assertNotIn(b"speculative=1",
                         server_bench.generate_request(self.args(), "1,2"))

    def test_ttft_is_recorded_per_sample_and_tagged(self):
        variant = self.run_variant(self.streamed())
        self.assertEqual(variant["samples"][0]["ttft_s"], 0.1)
        self.assertEqual(variant["samples"][0]["cache"], "hit")
        self.assertEqual(variant["hit_ttft_ms"],
                         {"median": 100.0, "mad": 0.0, "n": 1})

    def test_inter_token_latency_rides_on_the_token_clock(self):
        variant = self.run_variant(self.streamed(
            token_times=(0.0, 0.1, 0.3, 0.6)))
        # Per-request median of the 100/200/300 ms gaps.
        self.assertAlmostEqual(variant["samples"][0]["itl_ms"], 200.0)
        # The variant pools one observation per request, like the other stats.
        self.assertEqual(variant["hit_itl_ms"]["n"], 1)
        self.assertAlmostEqual(variant["hit_itl_ms"]["median"], 200.0)

    def test_speculative_arrival_gaps_are_not_decode_latency(self):
        # A verified MTP pair is emitted back to back, so its arrival gap is
        # emission cadence; the readout leaves the step figure to
        # predicted_ms/decode_steps instead.
        variant = self.run_variant(
            self.streamed(drafts=2, accepted=1,
                          token_times=(0.0, 0.01, 0.3, 0.31)),
            speculative=True)
        self.assertIsNone(variant["samples"][0]["itl_ms"])
        self.assertEqual(variant["hit_itl_ms"]["n"], 0)

    def test_a_stream_that_does_not_spend_its_budget_fails(self):
        with self.assertRaises(bench.BenchError) as caught:
            self.run_variant(self.streamed(tokens=(1, 2), finish="eos"))
        self.assertEqual(caught.exception.code, bench.EXIT_PARTIAL)
        self.assertIn("max_tokens", str(caught.exception))

    def test_draft_counters_are_recorded_and_summarized(self):
        variant = self.run_variant(self.streamed(drafts=2, accepted=1),
                                   speculative=True)
        sample = variant["samples"][0]
        self.assertEqual(sample["speculative_drafts"], 2)
        self.assertEqual(sample["speculative_accepted"], 1)
        self.assertEqual(variant["speculative_drafts"], 2)
        self.assertEqual(variant["speculative_accepted"], 1)
        self.assertEqual(variant["speculative_accept_rate"], 0.5)

    def test_a_speculative_run_needs_an_mtp_model(self):
        with self.assertRaises(bench.BenchError) as caught:
            self.run_variant(self.streamed(), speculative=True, mtp=False)
        self.assertEqual(caught.exception.code, bench.EXIT_USAGE)
        self.assertIn("mtp", str(caught.exception))

    def test_a_missing_mtp_report_is_a_regression(self):
        with self.assertRaises(bench.BenchError) as caught:
            self.run_variant(self.streamed(), speculative=True, mtp=None)
        self.assertEqual(caught.exception.code, bench.EXIT_REGRESSION)

    def test_decode_steps_must_match_the_draft_attempts(self):
        streamed = self.streamed(drafts=2, accepted=1)
        streamed = streamed._replace(
            timings=dict(streamed.timings, decode_steps=3))
        with self.assertRaises(bench.BenchError) as caught:
            self.run_variant(streamed, speculative=True)
        self.assertEqual(caught.exception.code, bench.EXIT_PARTIAL)
        self.assertIn("decode_steps", str(caught.exception))

    def test_the_json_leg_records_the_same_counters(self):
        payload = {"tokens": [1, 2, 3, 4], "finish_reason": "max_tokens",
                   "speculative_drafts": 2, "speculative_accepted": 1,
                   "timings": {"queue_ms": 0.0, "prompt_n": 0, "cache_n": 4,
                               "prompt_ms": 0.0, "predicted_n": 4,
                               "predicted_ms": 0.2, "decode_steps": 2}}
        with mock.patch.object(server_bench.bench, "http_request",
                               return_value=(200,
                                             json.dumps(payload).encode())):
            variant = self.run_variant(self.streamed(), speculative=True,
                                       stream=False)
        sample = variant["samples"][0]
        self.assertEqual(sample["speculative_drafts"], 2)
        self.assertEqual(sample["speculative_accepted"], 1)
        self.assertEqual(variant["speculative_accept_rate"], 0.5)

    def test_a_speculative_request_without_attempts_fails(self):
        with self.assertRaises(bench.BenchError) as caught:
            self.run_variant(self.streamed(drafts=0, accepted=0),
                             speculative=True)
        self.assertEqual(caught.exception.code, bench.EXIT_PARTIAL)
        self.assertIn("draft counters", str(caught.exception))


class PromptCoveredTest(unittest.TestCase):
    def test_the_prompt_is_accounted_once(self):
        self.assertTrue(bench.prompt_covered(0, 64, 64))     # exact hit
        self.assertTrue(bench.prompt_covered(64, 0, 64))     # full prefill
        self.assertTrue(bench.prompt_covered(32, 32, 64))    # prefix hit
        for prompt_n, cache_n in ((0, 0),            # nothing reported
                                  (0, 63),           # a token lost
                                  (64, 64),          # prompt counted twice
                                  (None, 64),        # missing field
                                  (True, 63)):       # bool is not a count
            self.assertFalse(bench.prompt_covered(prompt_n, cache_n, 64),
                             (prompt_n, cache_n))

    def test_the_reused_share_must_match_the_cache(self):
        # A cover-valid response can still misdescribe the cache: 64 + 0 on an
        # exact hit covers the prompt and prices a prefill the cache skipped.
        self.assertTrue(bench.reuse_covered(0, 64, 64, 64))
        self.assertFalse(bench.reuse_covered(64, 0, 64, 64))
        # None means the caller could not observe the reuse (a cancelled
        # prompt leaves 0 + 0 legitimately); the sum rule still applies.
        self.assertTrue(bench.reuse_covered(0, 0, 0, None))

    def test_only_a_cancelled_prompt_may_report_nothing(self):
        # 0 + 0 is legal on a leg whose response may be cancelled mid-prefill,
        # and nowhere else; a partial count is legal on neither.
        self.assertTrue(bench.prompt_accounted(0, 0, 64))
        self.assertTrue(bench.prompt_accounted(0, 64, 64))
        self.assertTrue(bench.prompt_accounted(64, 0, 64))
        for prompt_n, cache_n in ((0, 63), (96, 32), (True, 0), (0, None)):
            self.assertFalse(bench.prompt_accounted(prompt_n, cache_n, 64),
                             (prompt_n, cache_n))

    def test_a_cancelled_hit_still_has_to_match_the_cache(self):
        # The account may be empty, but a hit it does report must be the reuse
        # the leg's window moved -- the same rule `reuse_covered` applies to a
        # request that completed.
        self.assertTrue(bench.reuse_accounted(0, 0, 64, 0))
        self.assertTrue(bench.reuse_accounted(0, 64, 64, 64))
        self.assertFalse(bench.reuse_accounted(0, 64, 64, 0))
        self.assertFalse(bench.reuse_accounted(64, 0, 64, 64))
        self.assertFalse(bench.reuse_accounted(32, 32, 64, 64))

    def test_an_emitting_cancel_cannot_report_nothing(self):
        # Output is produced only after the prompt completed, so a response
        # that already emitted a token cannot claim 0 + 0.
        self.assertFalse(bench.reuse_accounted(0, 0, 64, 0, emitted=True))
        self.assertTrue(bench.reuse_accounted(0, 64, 64, 64, emitted=True))


class DraftCountersCoveredTest(unittest.TestCase):
    def test_the_counters_belong_to_the_driver_that_was_asked_for(self):
        self.assertTrue(bench.draft_counters_covered(None, None, False))
        self.assertFalse(bench.draft_counters_covered(2, 1, False))
        self.assertTrue(bench.draft_counters_covered(2, 1, True))
        self.assertFalse(bench.draft_counters_covered(0, 0, True))
        self.assertFalse(bench.draft_counters_covered(2, 3, True))
        self.assertFalse(bench.draft_counters_covered(True, False, True))

    def test_a_pre_attempt_cancel_may_report_zero_attempts(self):
        self.assertTrue(bench.draft_counters_covered(
            0, 0, True, attempts_expected=False))
        self.assertFalse(bench.draft_counters_covered(
            1, 0, True, attempts_expected=False))


class StepsCoveredTest(unittest.TestCase):
    def test_the_decode_counter_agrees_with_the_work(self):
        self.assertTrue(bench.steps_covered(3, [1, 2, 3, 4]))
        self.assertFalse(bench.steps_covered(4, [1, 2, 3, 4]))
        self.assertFalse(bench.steps_covered(None, [1, 2, 3, 4]))
        self.assertTrue(bench.steps_covered(2, None, 2, speculative=True))
        self.assertFalse(bench.steps_covered(3, None, 2, speculative=True))


class MtpReportedTest(unittest.TestCase):
    def test_only_a_boolean_is_a_report(self):
        self.assertIs(bench.mtp_reported({"mtp": True}), True)
        self.assertIs(bench.mtp_reported({"mtp": False}), False)
        self.assertIsNone(bench.mtp_reported({}))
        self.assertIsNone(bench.mtp_reported({"mtp": 1}))


class VariantLimitsTest(unittest.TestCase):
    """The variant server's own `/model` bounds `--continuations`."""

    ARGS = SimpleNamespace(
        server=Path("instinct-server"), model=Path("model.gguf"),
        backend="cuda", prefill_chunk=128, max_concurrency=None,
        max_queued=None, startup_timeout_s=180.0, request_timeout_s=600.0,
        mode="score", continuations=2, speculative=False)

    def variant(self, model):
        """Run one variant far enough to reach the /model read.

        The read happens before any request, so a server that answers /model
        and then fails the loop still proves the bound was honoured.
        """
        model = {"backend": "cuda", "prefill_chunk": 128, **model}
        with mock.patch.multiple(
                bench,
                start_server=mock.Mock(return_value=(mock.Mock(), "log")),
                stop_server=mock.Mock(), check_gpu_idle=mock.Mock(),
                http_json=mock.Mock(return_value=(0.1, model))):
            server_bench.run_variant(self.ARGS, 0, None, [], [], 1, {})

    def test_reads_the_continuation_bound(self):
        # A bound that admits the request must not stop it before the loop:
        # the empty prompt list fails later, on its own bookkeeping.
        with self.assertRaises(KeyError):
            self.variant({server_bench.MAX_SCORE_LIMIT_KEY: 16,
                          "context_length": 64})

    def test_a_bound_it_cannot_read_is_a_regression(self):
        with self.assertRaises(bench.BenchError) as caught:
            self.variant({server_bench.MAX_SCORE_LIMIT_KEY: None,
                          "context_length": 64})
        self.assertEqual(caught.exception.code, bench.EXIT_REGRESSION)
        self.assertIn(server_bench.MAX_SCORE_LIMIT_KEY, str(caught.exception))

    def test_a_request_beyond_the_bound_is_refused(self):
        with self.assertRaises(bench.BenchError) as caught:
            self.variant({server_bench.MAX_SCORE_LIMIT_KEY: 1,
                          "context_length": 64})
        self.assertEqual(caught.exception.code, bench.EXIT_USAGE)
        self.assertIn("exceeds", str(caught.exception))


def make_server_compare(**overrides):
    """The smallest server-vs-llama readout the compare contract accepts."""
    stat = {"median": 1.0, "mad": 0.0, "n": 2}
    # The row comes from the producer, so the fixture cannot drift from it.
    sample = bench.server_compare_row(
        [1, 2], "max_tokens", 0.5, None,
        {"prompt_n": 64, "cache_n": 0, "prompt_ms": 1.0, "predicted_n": 2,
         "predicted_ms": 10.0}, 1)
    leg = {"samples": [sample], "streams_deterministic": True,
           "wall_s": stat, "ttft_s": dict(stat, median=None),
           "prefill_tokens_per_s": stat, "decode_tokens_per_s": stat}
    readout = {
        "schema": "instinct-server-compare.v1",
        "created_at": "2026-10-31T00:00:00Z",
        "code": make_code(),
        "model": {"path": "model.gguf", "sha256": "d" * 64},
        "instinct_build": make_build(),
        "llama_build": {"binary": "llama-server", "sha256": "e" * 64,
                        "version": "b1", "devices": []},
        "legs": {"instinct": {"command": ["instinct-server"], "log": "a"},
                 "llama": {"command": ["llama-server"], "log": "b"}},
        "prompt_tokens": [64],
        "max_new_tokens": 2,
        "prefill_chunk": 128,
        "llama_batch": 128,
        "reps": 2,
        "warmup": 1,
        "stream": False,
        "cases": [{"prompt_tokens": 64, "matched_prefix": 2,
                   "instinct": leg, "llama": leg}],
        "burst": None,
    }
    readout["match"] = bench.server_compare_match(readout["cases"], 2)
    readout.update(overrides)
    return readout


def burst_leg(*walls, peak_active=1, overlap_samples=0, stats_samples=40):
    """A leg summary built by the producers, so the fixture cannot drift."""
    result = bench.BurstResult(
        [{"wall_s": wall, "queue_ms": 0.0, "streams": [[1]]} for wall in walls],
        3.0,
        {"max_depth": 1, "max_active": peak_active,
         "overlap": overlap_samples, "samples": stats_samples,
         "source": "stats" if peak_active is not None else None})
    return server_compare.summarize_burst(result, 1, [1], walls[0])


class GaugeSnapshotTest(unittest.TestCase):
    def test_engine_stats_gauges(self):
        sock = mock.Mock()
        with mock.patch.object(bench, "json_get_reused",
                               return_value={"queue_depth": 3, "active": 1}):
            self.assertEqual(bench.gauge_snapshot(sock, "stats"), (3, 1))

    def test_stats_without_gauges_is_none(self):
        with mock.patch.object(bench, "json_get_reused",
                               return_value={"requests": 3}):
            self.assertIsNone(bench.gauge_snapshot(mock.Mock(), "stats"))

    @staticmethod
    def exposition(processing, deferred):
        return (f"# TYPE llamacpp:requests_processing gauge\n"
                f"llamacpp:requests_processing {processing}\n"
                f"# TYPE llamacpp:requests_deferred gauge\n"
                f"llamacpp:requests_deferred {deferred}\n").encode()

    def test_llama_metrics_map_to_the_same_pair(self):
        # deferred is the queue, processing is what runs: the same pair the
        # engine publishes, so both legs' overlap counts mean one thing.
        response = mock.Mock()
        response.read.return_value = self.exposition(3, 1)
        with mock.patch.object(bench.http.client, "HTTPResponse",
                               return_value=response):
            self.assertEqual(bench.gauge_snapshot(mock.Mock(), "metrics"),
                             (1, 3))

    def test_metrics_without_the_gauges_is_none(self):
        response = mock.Mock()
        response.read.return_value = b"llamacpp:prompt_tokens_seconds 12.0\n"
        with mock.patch.object(bench.http.client, "HTTPResponse",
                               return_value=response):
            self.assertIsNone(bench.gauge_snapshot(mock.Mock(), "metrics"))


class ServerCompareBurstContractTest(unittest.TestCase):
    @staticmethod
    def readout(**overrides):
        return make_server_compare(
            burst={"instinct": burst_leg(2.0, 3.0),
                   "llama": burst_leg(1.0, 2.0, peak_active=None)},
            **overrides)

    def test_burst_is_valid(self):
        bench.validate_server_compare(self.readout())

    def test_burst_is_required(self):
        readout = self.readout()
        del readout["burst"]
        with self.assertRaises(bench.BenchError):
            bench.validate_server_compare(readout)

    def test_gauge_less_leg_is_valid(self):
        # llama-server's /stats has no executor gauges, so those fields are
        # null -- not zero, which would claim a measurement that was not made.
        readout = self.readout()
        readout["burst"]["llama"] = burst_leg(1.0, peak_active=None)
        bench.validate_server_compare(readout)

    def test_unknown_burst_leg_field_rejected(self):
        readout = self.readout()
        readout["burst"]["llama"]["queue_ms"] = 1.0
        with self.assertRaises(bench.BenchError):
            bench.validate_server_compare(readout)


class ServerCompareMatchTest(unittest.TestCase):
    @staticmethod
    def case(prompt, prefix, deterministic=True):
        leg = {"streams_deterministic": deterministic}
        return {"prompt_tokens": prompt, "matched_prefix": prefix,
                "instinct": leg, "llama": leg}

    def test_full_match_lists_every_prompt(self):
        record = bench.server_compare_match(
            [self.case(64, 8), self.case(1024, 8)], 8)
        self.assertEqual(record["full_match_prompts"], [64, 1024])
        self.assertTrue(record["deterministic"])

    def test_short_prefix_is_not_reported(self):
        record = bench.server_compare_match(
            [self.case(64, 8), self.case(1024, 5)], 8)
        self.assertEqual(record["full_match_prompts"], [64])

    def test_any_non_deterministic_leg_is_reported(self):
        record = bench.server_compare_match(
            [self.case(64, 8, deterministic=False)], 8)
        self.assertFalse(record["deterministic"])


class ServerCompareContractTest(unittest.TestCase):
    def test_minimal_readout_is_valid(self):
        bench.validate_server_compare(make_server_compare())

    def test_missing_cases_rejected(self):
        readout = make_server_compare()
        del readout["cases"]
        with self.assertRaises(bench.BenchError):
            bench.validate_server_compare(readout)

    def test_unknown_case_field_rejected(self):
        readout = make_server_compare()
        readout["cases"][0]["extra"] = 1
        with self.assertRaises(bench.BenchError):
            bench.validate_server_compare(readout)

    def test_negative_matched_prefix_rejected(self):
        readout = make_server_compare()
        readout["cases"][0]["matched_prefix"] = -1
        with self.assertRaises(bench.BenchError):
            bench.validate_server_compare(readout)


class BurstTokensTest(unittest.TestCase):
    def test_burst_tokens_are_disjoint_from_sequential_ones(self):
        sequential = {server_bench.make_prompt(1, 64)[0],
                      server_bench.make_prompt(2, 64)[0]}
        burst = [tokens for tokens, _, _ in server_bench.burst_tokens(64, 2)]
        self.assertEqual(len(burst), 2)
        self.assertTrue(set(burst).isdisjoint(sequential))

    def test_a_named_range_moves_the_concurrent_prompts(self):
        # A tier deep enough that its prompts do not fit above the default
        # names its own start; it moves every leg and nothing else.
        starts = [start for _, _, start in server_bench.burst_tokens(8, 2, 180000)]
        self.assertEqual(starts, [180000, 180009])
        self.assertEqual([start for _, _, start in
                          server_bench.burst_tokens(8, 2)],
                         [server_bench.BURST_PROMPT_START,
                          server_bench.BURST_PROMPT_START + 9])


class SummarizeBurstTest(unittest.TestCase):
    NO_OVERLAP = {"max_depth": 2, "max_active": 1, "overlap": 0, "samples": 40,
                  "source": "stats"}

    @staticmethod
    def sample(queue_ms, wall_s, streams=None, itl_ms=None):
        return {"timings": {"queue_ms": queue_ms}, "wall_s": wall_s,
                "itl_ms": itl_ms,
                "streams": [[1]] if streams is None else streams}

    def test_counts_the_queueing_the_client_saw(self):
        summary = server_bench.summarize_burst(bench.BurstResult(
            [self.sample(0.0, 1.0), self.sample(3.0, 4.0),
             self.sample(9.0, 10.0)], 12.0, self.NO_OVERLAP), 1, 1)
        self.assertEqual(summary["queued"], 2)
        self.assertEqual(summary["max_queue_ms"], 9.0)
        self.assertEqual(summary["queue_ms"]["median"], 3.0)
        self.assertEqual(summary["wall_s"]["median"], 4.0)
        self.assertEqual(summary["burst_wall_s"], 12.0)
        self.assertEqual(summary["requests_per_s"], 0.25)
        self.assertEqual(summary["peak_queue_depth"], 2)
        # A JSON burst carries no arrival clock; the key stays with n=0.
        self.assertEqual(summary["itl_ms"], {"median": None, "mad": None,
                                             "n": 0})
        # A single executor never runs two tasks at once; overlap is what
        # continuous batching would introduce, so it must stay 0.
        self.assertEqual(summary["overlap_samples"], 0)

    def test_a_streamed_burst_pools_one_itl_per_request(self):
        summary = server_bench.summarize_burst(bench.BurstResult(
            [self.sample(0.0, 1.0, itl_ms=12.0),
             self.sample(0.0, 1.0, itl_ms=18.0)], 2.0, self.NO_OVERLAP), 1, 1)
        self.assertEqual(summary["itl_ms"]["median"], 15.0)
        self.assertEqual(summary["itl_ms"]["n"], 2)

    def test_reports_overlap_when_active_exceeds_one(self):
        peaks = dict(self.NO_OVERLAP, max_active=2, overlap=1)
        summary = server_bench.summarize_burst(bench.BurstResult(
            [self.sample(1.0, 2.0), self.sample(2.0, 3.0)], 3.0, peaks), 1, 1)
        self.assertEqual(summary["overlap_samples"], 1)
        self.assertEqual(summary["peak_active"], 2)

    def test_a_burst_reply_short_of_the_budget_fails(self):
        # A burst reply reports its tokens; one that ended early would silently
        # lower wall, TTFT and req/s.
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.summarize_burst(bench.BurstResult(
                [self.sample(0.0, 1.0)], 1.0, self.NO_OVERLAP), 4, 1)
        self.assertEqual(caught.exception.code, bench.EXIT_PARTIAL)
        self.assertIn("expected [4]", str(caught.exception))

    def test_a_group_burst_is_checked_per_sample(self):
        # One request, two samples of four tokens, is what the group contract
        # asks for.
        group = self.sample(0.0, 1.0, streams=[[1, 2, 3, 4], [5, 6, 7, 8]])
        summary = server_bench.summarize_burst(
            bench.BurstResult([group], 1.0, self.NO_OVERLAP), 4, 2)
        self.assertEqual(summary["requests"], 1)

    def test_a_score_burst_is_checked_per_row(self):
        rows = self.sample(0.0, 1.0, streams=[[0.1, 0.2], [0.3, 0.4]])
        summary = server_bench.summarize_burst(
            bench.BurstResult([rows], 1.0, self.NO_OVERLAP), 2, 2)
        self.assertEqual(summary["requests"], 1)
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.summarize_burst(
                bench.BurstResult([self.sample(0.0, 1.0, streams=[[0.1]])],
                                  1.0, self.NO_OVERLAP), 2, 2)
        self.assertIn("per-sample lengths [[1]], expected [2, 2]",
                      str(caught.exception))

    def test_a_group_burst_with_a_missing_sample_fails(self):
        # The total can be right while the shape is not: a reply that answers
        # one sample twice, or drops one, is a different workload.
        group = self.sample(0.0, 1.0, streams=[[1, 2, 3, 4]])
        with self.assertRaises(bench.BenchError) as caught:
            server_bench.summarize_burst(
                bench.BurstResult([group], 1.0, self.NO_OVERLAP), 4, 2)
        self.assertEqual(caught.exception.code, bench.EXIT_PARTIAL)
        self.assertIn("expected [4, 4]", str(caught.exception))


class BurstSummaryTest(unittest.TestCase):
    def test_gauge_less_server_reports_null_not_zero(self):
        summary = bench.burst_summary(bench.BurstResult(
            [{"wall_s": 1.0, "timings": {"queue_ms": None},
              "tokens": []}], 1.0,
            {"max_depth": 0, "max_active": 0, "overlap": 0, "samples": 0,
             "source": None}))
        self.assertEqual(summary["wall_s"]["median"], 1.0)
        self.assertIsNone(summary["peak_active"])
        self.assertIsNone(summary["stats_samples"])
        self.assertIsNone(summary["sample_interval_s"])
        # A JSON burst has no arrival clock: the stat stays present, with n=0,
        # rather than claiming a measurement that was never made.
        self.assertEqual(summary["ttft_s"], {"median": None, "mad": None,
                                             "n": 0})

    def test_a_streamed_burst_summarizes_its_ttfts(self):
        summary = bench.burst_summary(bench.BurstResult(
            [{"wall_s": 1.0, "ttft_s": 0.25,
              "timings": {"queue_ms": None}, "tokens": []},
             {"wall_s": 2.0, "ttft_s": 0.75,
              "timings": {"queue_ms": None}, "tokens": []}],
            2.0, {"max_depth": 0, "max_active": 0, "overlap": 0, "samples": 0,
                  "source": "stats"}))
        self.assertEqual(summary["ttft_s"]["median"], 0.5)
        self.assertEqual(summary["ttft_s"]["n"], 2)


class SummarizeMixedTest(unittest.TestCase):
    ARGS = SimpleNamespace(
        mix_generate_stream=True, max_new_tokens=4, continuations=2,
        continuation_tokens=16, concurrency=2, mix_sequence="weighted",
        prompt_tokens=4, n=1, speculative=False,
        mix_classes=(
            server_suite.GenerateClass("generate", 1, True, 220000),
            server_suite.ScoreClass("score", 1, 2, 16, 230000)))
    PEAKS = {"max_depth": 1, "max_active": 2, "overlap": 1, "samples": 3,
             "source": "stats"}

    @staticmethod
    def generate_sample():
        return {"label": "generate", "wall_s": 0.2,
                "ttft_s": 0.05, "itl_ms": 12.0,
                "finish_reason": "max_tokens", "streams": [[1, 2, 3, 4]],
                "timings": {"queue_ms": 0.0, "prompt_n": 64,
                            "prompt_ms": 10.0,
                            "predicted_n": 4, "predicted_ms": 40.0}}

    @staticmethod
    def score_sample(lengths=(16, 16)):
        return {"label": "score", "wall_s": 0.25,
                "streams": [[0.0] * length for length in lengths],
                "timings": {"queue_ms": 1.0, "prompt_n": 64,
                            "prompt_ms": 10.0,
                            "scored_n": 32, "forwarded_n": 30,
                            "scored_ms": 20.0}}

    def summary(self, score=None):
        plan = server_bench.mixed_plan(self.ARGS)
        result = bench.BurstResult(
            [self.generate_sample(), score or self.score_sample()], 0.2,
            self.PEAKS)
        return server_bench.summarize_mixed(plan, result)

    @staticmethod
    def classes(summary):
        return {entry["name"]: entry for entry in summary["classes"]}

    def test_each_class_is_priced_with_its_own_unit(self):
        summary = self.summary()
        classes = self.classes(summary)
        self.assertEqual(summary["dispatch"], ["generate", "score"])
        self.assertEqual(classes["generate"]["n"], 1)
        self.assertEqual(classes["generate"]["decode_tokens_per_s"]["median"],
                         100.0)
        self.assertEqual(classes["generate"]["predicted_n"], 4)
        self.assertEqual(classes["score"]["n"], 1)
        self.assertEqual(
            classes["score"]["scored_forward_tokens_per_s"]["median"], 1500.0)
        self.assertEqual(classes["score"]["continuations_per_s"], 10.0)
        self.assertEqual(summary["overall"]["requests"], 2)
        self.assertEqual(summary["overall"]["peak_active"], 2)

    def test_a_class_does_not_claim_counters_it_never_measured(self):
        classes = self.classes(self.summary())
        for key in ("scored_n", "forwarded_n", "scored_forward_tokens_per_s"):
            self.assertNotIn(key, classes["generate"])
        for key in ("predicted_n", "decode_tokens_per_s"):
            self.assertNotIn(key, classes["score"])

    def test_a_short_score_row_fails_the_class_contract(self):
        with self.assertRaises(bench.BenchError) as caught:
            self.summary(self.score_sample(lengths=(16,)))
        self.assertEqual(caught.exception.code, bench.EXIT_PARTIAL)


class BurstClientTest(unittest.TestCase):
    def test_the_json_client_reports_the_engine_decomposition(self):
        with mock.patch.object(bench, "http_json", return_value=(
                0.5, {"tokens": [1, 2],
                      "timings": {"queue_ms": 3.0}})):
            sample = bench.burst_json_sample("http://x/generate", 5.0, b"")
        self.assertEqual(sample, {"wall_s": 0.5,
                                  "timings": {"queue_ms": 3.0},
                                  "streams": [[1, 2]]})

    def test_the_json_client_keeps_one_list_per_result(self):
        # n>1 answers with one result per sample, and /score answers one result
        # per row; a flattened sum could hide a short or missing one.
        for field in ("tokens", "logprobs"):
            with self.subTest(field=field):
                with mock.patch.object(bench, "http_json", return_value=(
                        0.5, {"results": [{field: [1, 2]}, {field: [3, 4]}],
                              "timings": {"queue_ms": 3.0}})):
                    sample = bench.burst_json_sample(
                        "http://x/generate", 5.0, b"", field=field)
                self.assertEqual(sample["streams"], [[1, 2], [3, 4]])

    def test_the_stream_client_carries_its_arrival_clock(self):
        streamed = bench.StreamResult(
            0.5, 0.1, [1, 2], "max_tokens", {"queue_ms": 3.0},
            token_times=(0.1, 0.3))
        with mock.patch.object(bench, "instinct_stream", autospec=True,
                               return_value=streamed) as stream:
            sample = bench.burst_stream_sample("http://x/generate", 5.0, b"")
        # The call shape is part of the seam: a bare Mock would accept a
        # keyword instinct_stream no longer takes.
        stream.assert_called_once_with("http://x/generate", 5.0, b"")
        itl_ms = sample.pop("itl_ms")
        self.assertEqual(sample, {"wall_s": 0.5, "ttft_s": 0.1,
                                  "timings": {"queue_ms": 3.0},
                                  "finish_reason": "max_tokens",
                                  "streams": [[1, 2]]})
        self.assertAlmostEqual(itl_ms, 200.0)


class StreamClockTest(unittest.TestCase):
    def test_each_token_arrival_is_recorded_from_the_request_start(self):
        events = [(100.1, {"token": 1}),
                  (100.3, {"token": 2}),
                  (100.4, {"finish_reason": "max_tokens",
                           "timings": {"queue_ms": 0.0}})]
        with mock.patch.object(bench, "http_sse",
                               return_value=iter(events)), \
                mock.patch.object(bench.time, "monotonic", return_value=100.0):
            streamed = bench.instinct_stream("http://x/generate", 5.0, b"")
        self.assertEqual(streamed.tokens, [1, 2])
        self.assertAlmostEqual(streamed.ttft_s, 0.1)
        self.assertEqual(len(streamed.token_times), 2)
        self.assertAlmostEqual(streamed.token_times[0], 0.1)
        self.assertAlmostEqual(streamed.token_times[1], 0.3)


class ScoreBodyTest(unittest.TestCase):
    def test_score_body_lists_distinct_continuations(self):
        body = server_bench.score_body("1,2", 2, 3)
        parts = body.split("&")
        self.assertEqual(parts[0], "tokens=1,2")
        continuations = [part.split("=", 1)[1] for part in parts[1:]]
        self.assertEqual(len(continuations), 2)
        first = [int(token) for token in continuations[0].split(",")]
        second = [int(token) for token in continuations[1].split(",")]
        self.assertEqual(len(first), 3)
        self.assertEqual(len(second), 3)
        self.assertTrue(set(first).isdisjoint(second))

    def test_score_body_has_no_generation_knobs(self):
        body = server_bench.score_body("1", 1, 2)
        self.assertTrue(body.startswith("tokens=1&continuation="))
        self.assertNotIn("max_new_tokens", body)
        self.assertNotIn("temperature", body)


class ReportCsvTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.results = self.tmp / "results"
        self.results.mkdir()

    def write_run(self, name, run, gate=None):
        run_dir = self.results / name
        run_dir.mkdir()
        bench.write_json(run_dir / "run.json", run)
        if gate is not None:
            bench.write_json(run_dir / "gate.json", gate)

    def report(self):
        baseline_path = self.tmp / "baseline.json"
        bench.write_json(baseline_path, make_baseline())
        csv_path = self.tmp / "report.csv"
        args = SimpleNamespace(results=str(self.results),
                               baseline=str(baseline_path),
                               csv=str(csv_path), readme=None,
                               readme_run=None,
                               llama_reference=str(bench.DEFAULT_LLAMA_REFERENCE),
                               serving_reference=str(
                                   bench.DEFAULT_SERVING_REFERENCE))
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bench.command_report(args), bench.EXIT_OK)
        with csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            return reader.fieldnames, list(reader)

    def test_dirty_tuning_runs_stay_out_of_the_csv(self):
        dirty = make_run(tier="tuning", dirty=True,
                         run_id="20261029T000000Z-abc123def456-dirty")
        clean = make_run(tier="tuning", dirty=False,
                         run_id="20261029T000000Z-abc123def456-clean")
        self.write_run("dirty", dirty)
        self.write_run("clean", clean)
        _, rows = self.report()
        self.assertEqual([row["run_id"] for row in rows],
                         ["20261029T000000Z-abc123def456-clean"])

    def test_wide_row_joins_the_matching_gate(self):
        smoke = make_run(tier="smoke")
        gate = make_gate()
        gate.update(run_id=smoke["run_id"], status="pass", promotable=True,
                    parity="ok")
        self.write_run("smoke", smoke, gate)
        standard = make_run(
            case=make_case("ctx-4096", prefill=2000.0, decode=50.0,
                           memory=2_000_000),
            tier="standard", run_id="20261030T000000Z-abc123def456-aabbcc")
        standard["created_at"] = "2026-10-30T00:00:00Z"
        self.write_run("standard", standard)

        fields, rows = self.report()

        self.assertLess(fields.index("ctx-1024_prefill_tokens_per_s"),
                        fields.index("ctx-4096_prefill_tokens_per_s"))
        self.assertEqual(rows[0]["tier"], "smoke")
        self.assertEqual(rows[0]["commit"], "c" * 40)
        self.assertEqual(rows[0]["dirty"], "false")
        self.assertEqual(rows[0]["score"], "1.000000")
        self.assertEqual(rows[0]["gate_status"], "pass")
        self.assertEqual(rows[0]["gate_baseline_id"], "baseline-1")
        self.assertEqual(rows[0]["promotable"], "true")
        self.assertEqual(rows[0]["parity"], "ok")
        self.assertEqual(rows[0]["ctx-1024_prefill_tokens_per_s"], "1000")
        self.assertEqual(rows[1]["tier"], "standard")
        self.assertEqual(rows[1]["score"], "")
        self.assertEqual(rows[1]["gate_status"], "")
        self.assertEqual(rows[1]["ctx-4096_prefill_tokens_per_s"], "2000")

    def test_stale_gate_is_not_attributed_to_a_run(self):
        run = make_run(tier="smoke")
        gate = make_gate()
        gate.update(run_id="some-other-run", promotable=True, parity="ok")
        self.write_run("smoke", run, gate)

        _, rows = self.report()

        self.assertEqual(rows[0]["gate_status"], "")
        self.assertEqual(rows[0]["gate_baseline_id"], "")
        self.assertEqual(rows[0]["promotable"], "")
        self.assertEqual(rows[0]["parity"], "")


class ParityStatusTest(unittest.TestCase):
    def test_advisory_failure_stays_out_of_the_gate(self):
        entries = [{"status": "pass"}, {"status": "fail", "gate": False}]
        self.assertEqual(bench.parity_status(entries), "ok")

    def test_gate_failure_fails_the_gate(self):
        self.assertEqual(bench.parity_status([{"status": "fail"}]), "failed")

    def test_all_advisory_entries_fail_closed(self):
        self.assertEqual(
            bench.parity_status([{"status": "fail", "gate": False}]),
            "failed")


class ParityEntryGateTest(unittest.TestCase):
    def test_advisory_waives_a_comparator_failure(self):
        self.assertFalse(bench.parity_entry_gate({"gate": False}, "fail"))

    def test_advisory_does_not_waive_a_harness_error(self):
        self.assertTrue(bench.parity_entry_gate({"gate": False}, "error"))

    def test_absent_gate_blocks(self):
        self.assertTrue(bench.parity_entry_gate({}, "fail"))


class ReadoutMarkdownTest(unittest.TestCase):
    def test_rows_ratios_and_commit(self):
        block = bench.readout_markdown(standard_readout_run(), llama_reference())
        self.assertIn("from `aaaaaaa`", block)
        self.assertIn(
            "| 128 | 1973.2 t/s | 518.0 t/s | 0.26× | 72.7 t/s | 71.8 t/s | 0.99× |",
            block)
        self.assertIn(
            "| 32K | 1709.4 t/s | 329.2 t/s | 0.19× | 67.0 t/s | 54.0 t/s | 0.81× |",
            block)

    def test_committed_reference_validates(self):
        reference = bench.load_llama_reference(bench.DEFAULT_LLAMA_REFERENCE)
        self.assertTrue(reference["build"].startswith("fa3645fe"))


class ServingMarkdownTest(unittest.TestCase):
    def test_rows_and_ratios(self):
        block = bench.serving_markdown(serving_reference())
        self.assertIn(
            "| c=1 | 56.6 tok/s (1.77 req/s) | 60.5 tok/s (1.89 req/s) | "
            "1.07× | 0.565 / 0.529 s |", block)
        self.assertIn("from the `5975179` readout", block)

    def test_committed_reference_validates(self):
        reference = bench.load_serving_reference(
            bench.DEFAULT_SERVING_REFERENCE)
        self.assertEqual(reference["engine_commit"], "5975179")


class ReadmeBlockTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "README.md"

    def test_replaces_only_the_marked_block(self):
        self.path.write_text(
            "before\n<!-- perf-readout:begin -->\nold\n"
            "<!-- perf-readout:end -->\nafter\n", encoding="utf-8")
        bench.update_marked_block(self.path, bench.README_BEGIN,
                                  bench.README_END, "new\n")
        self.assertEqual(
            self.path.read_text(encoding="utf-8"),
            "before\n<!-- perf-readout:begin -->\nnew\n"
            "<!-- perf-readout:end -->\nafter\n")

    def test_missing_markers_fail(self):
        self.path.write_text("no markers\n", encoding="utf-8")
        with self.assertRaises(bench.BenchError):
            bench.update_marked_block(self.path, bench.README_BEGIN,
                                  bench.README_END, "new\n")

    def test_duplicate_markers_fail(self):
        self.path.write_text(
            "<!-- perf-readout:begin -->\n<!-- perf-readout:end -->\n"
            "<!-- perf-readout:begin -->\n<!-- perf-readout:end -->\n",
            encoding="utf-8")
        with self.assertRaises(bench.BenchError):
            bench.update_marked_block(self.path, bench.README_BEGIN,
                                  bench.README_END, "new\n")

    def test_misordered_markers_fail(self):
        self.path.write_text(
            "<!-- perf-readout:end -->\n<!-- perf-readout:begin -->\n",
            encoding="utf-8")
        with self.assertRaises(bench.BenchError):
            bench.update_marked_block(self.path, bench.README_BEGIN,
                                  bench.README_END, "new\n")


class ReadoutRowTest(unittest.TestCase):
    def row(self, run, created, gate=None):
        return (created, run, None, gate)

    def test_picks_the_latest_clean_gate_pass_run(self):
        older = standard_readout_run()
        older["run_id"] = "old"
        newer = standard_readout_run()
        newer["run_id"] = "new"
        rows = [self.row(older, "2026-11-16T00:00:00Z", pass_gate("old")),
                self.row(newer, "2026-11-17T00:00:00Z", pass_gate("new"))]
        self.assertEqual(bench.readout_row(rows)["run_id"], "new")

    def test_skips_dirty_and_non_pass_gates(self):
        good = standard_readout_run()
        good["run_id"] = "good"
        dirty = standard_readout_run()
        dirty["run_id"] = "dirty"
        dirty["code"]["dirty"] = True
        parity = standard_readout_run()
        parity["run_id"] = "parity"
        bad_gate = pass_gate("parity")
        bad_gate["parity"] = "failed"
        rows = [self.row(dirty, "2026-11-16T00:00:00Z", pass_gate("dirty")),
                self.row(parity, "2026-11-17T00:00:00Z", bad_gate),
                self.row(good, "2026-11-15T00:00:00Z", pass_gate("good"))]
        self.assertEqual(bench.readout_row(rows)["run_id"], "good")

    def test_explicit_run_id_must_be_eligible(self):
        good = standard_readout_run()
        good["run_id"] = "good"
        rows = [self.row(good, "2026-11-15T00:00:00Z", pass_gate("good"))]
        self.assertEqual(bench.readout_row(rows, run_id="good")["run_id"],
                         "good")
        with self.assertRaises(bench.BenchError):
            bench.readout_row(rows, run_id="missing")

    def test_baseline_identity_is_checked(self):
        run = standard_readout_run()
        run["run_id"] = "run"
        baseline = {"baseline_id": "baseline-1",
                    "tiers": {"standard": {"sha256": run["suite"]["sha256"]}}}
        rows = [self.row(run, "2026-11-17T00:00:00Z", pass_gate("run"))]
        self.assertEqual(bench.readout_row(rows, baseline)["run_id"], "run")
        other = {"baseline_id": "other",
                 "tiers": {"standard": {"sha256": run["suite"]["sha256"]}}}
        with self.assertRaises(bench.BenchError):
            bench.readout_row(rows, other)

    def test_no_candidates_fails(self):
        with self.assertRaises(bench.BenchError):
            bench.readout_row([])


class ReportReadmeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.results = self.tmp / "results"
        run_dir = self.results / "run"
        run_dir.mkdir(parents=True)
        run = standard_readout_run()
        bench.write_json(run_dir / "run.json", run)
        bench.write_json(run_dir / "gate.json", pass_gate(run["run_id"]))
        self.reference = self.tmp / "llama.json"
        bench.write_json(self.reference, llama_reference())
        self.serving = self.tmp / "serving.json"
        bench.write_json(self.serving, serving_reference())
        self.readme = self.tmp / "README.md"
        self.readme.write_text(
            "<!-- perf-readout:begin -->\nold\n<!-- perf-readout:end -->\n"
            "<!-- perf-serving:begin -->\nold serving\n"
            "<!-- perf-serving:end -->\n", encoding="utf-8")

    def test_generates_the_tables_from_the_gate_pass_run(self):
        args = SimpleNamespace(results=str(self.results), baseline=None,
                               csv=None, readme=str(self.readme),
                               readme_run=None,
                               llama_reference=str(self.reference),
                               serving_reference=str(self.serving))
        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(bench.command_report(args), bench.EXIT_OK)
        text = self.readme.read_text(encoding="utf-8")
        self.assertIn("| 128 | 1973.2 t/s | 518.0 t/s | 0.26× |", text)
        self.assertIn("| c=1 | 56.6 tok/s", text)
        self.assertNotIn("\nold\n", text)
        self.assertNotIn("old serving", text)


class ProcessMemorySamplerTest(unittest.TestCase):
    def test_samples_own_process_rss_without_nvml(self):
        sampler = bench.ProcessMemorySampler(os.getpid(), None)
        sampler.start()
        result = sampler.stop()
        self.assertIsNone(result["peak_device_bytes"])
        self.assertIsNotNone(result["max_rss_kb"])
        self.assertGreater(result["max_rss_kb"], 0)
        self.assertGreaterEqual(result["samples"], 2)
        self.assertIn(os.getpid(), bench.process_tree_pids(os.getpid()))


if __name__ == "__main__":
    unittest.main()
