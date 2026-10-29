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


class ParseI32Test(unittest.TestCase):
    def test_roundtrip(self):
        self.assertEqual(server_parity.parse_i32(struct.pack("<3i", 4, 5, 6)),
                         [4, 5, 6])

    def test_misaligned_fails(self):
        with self.assertRaises(bench.BenchError):
            server_parity.parse_i32(b"\x01\x02\x03")


class CliTokensTest(unittest.TestCase):
    def test_reads_tokens_out(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "fake-cli"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import struct, sys\n"
                "out = sys.argv[sys.argv.index('--tokens-out') + 1]\n"
                "open(out, 'wb').write(struct.pack('<3i', 4, 5, 6))\n")
            fake.chmod(0o755)
            tokens = server_parity.cli_tokens(
                fake, Path("model.gguf"), "1,2", 3, "cpu", 128, 30.0)
        self.assertEqual(tokens, [4, 5, 6])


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
