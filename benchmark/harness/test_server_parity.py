#!/usr/bin/env python3
"""Unit tests for server_parity.py (no model or server required)."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import server_parity  # noqa: E402


def fake_cli(directory: str, flag: str, code: str, values: list) -> Path:
    path = Path(directory) / "fake-cli"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import struct, sys\n"
        f"out = sys.argv[sys.argv.index('{flag}') + 1]\n"
        f"open(out, 'wb').write(struct.pack('<{len(values)}{code}', "
        f"*{values!r}))\n")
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


class CliTokensTest(unittest.TestCase):
    def test_reads_tokens_out(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = fake_cli(directory, "--tokens-out", "i", [4, 5, 6])
            tokens = server_parity.cli_tokens(
                fake, Path("model.gguf"), "1,2", 3, "cpu", 128, 30.0)
        self.assertEqual(tokens, [4, 5, 6])


class CliScoresTest(unittest.TestCase):
    def test_reads_score_out(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = fake_cli(directory, "--score-out", "f",
                            [-1.5, -2.5, -3.5])
            scores = server_parity.cli_scores(
                fake, Path("model.gguf"), "1,2", "3,4", "cpu", 128, 30.0)
        self.assertEqual(scores, [-1.5, -2.5, -3.5])


class ServerTokensTest(unittest.TestCase):
    def test_reads_generate_response(self):
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, {"tokens": [7, 8]})):
            tokens = server_parity.server_tokens(18181, "1,2", 2, 5.0, False)
        self.assertEqual(tokens, [7, 8])

    def test_reads_stream_tokens(self):
        stream = bench.StreamResult(0.1, 0.05, [7, 8], "max_tokens", {})
        with mock.patch.object(bench, "instinct_stream",
                               return_value=stream):
            tokens = server_parity.server_tokens(18181, "1,2", 2, 5.0, True)
        self.assertEqual(tokens, [7, 8])


class ServerScoresTest(unittest.TestCase):
    def test_reads_score_response(self):
        payload = {"logprobs": [-1.0, -2.0], "cancelled": False}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)):
            scores = server_parity.server_scores(18181, "1,2", "3,4", 5.0)
        self.assertEqual(scores, [-1.0, -2.0])

    def test_cancelled_score_fails(self):
        payload = {"logprobs": [], "cancelled": True}
        with mock.patch.object(bench, "http_json",
                               return_value=(0.1, payload)):
            with self.assertRaises(bench.BenchError):
                server_parity.server_scores(18181, "1,2", "3,4", 5.0)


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


class EvaluateTransportsTest(unittest.TestCase):
    def test_both_transports_must_match(self):
        modes, passed = server_parity.evaluate_transports(
            {"nonstream": [1, 2, 3], "stream": [1, 2, 3]}, [1, 2, 3], 3)
        self.assertTrue(passed)
        self.assertEqual(modes["stream"]["status"], "pass")

    def test_one_mismatch_fails_the_gate(self):
        modes, passed = server_parity.evaluate_transports(
            {"nonstream": [1, 2, 3], "stream": [1, 9, 3]}, [1, 2, 3], 3)
        self.assertFalse(passed)
        self.assertEqual(modes["stream"]["matched_prefix"], 1)
        self.assertEqual(modes["stream"]["status"], "fail")


if __name__ == "__main__":
    unittest.main()
