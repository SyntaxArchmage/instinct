"""Unit tests for the OpenAI-compatible baseline burst readout."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server_baseline  # noqa: E402


class BaselineHelpersTest(unittest.TestCase):
    def test_parse_concurrency_sorts_and_deduplicates(self):
        self.assertEqual(server_baseline.parse_concurrency("8,2,4,2"), [2, 4, 8])
        with self.assertRaises(Exception):
            server_baseline.parse_concurrency("0,2")

    def test_completion_body_is_greedy_and_ignores_eos(self):
        body = json.loads(server_baseline.completion_body("m", [1, 2], 4))
        self.assertEqual(body["model"], "m")
        self.assertEqual(body["prompt"], [1, 2])
        self.assertEqual(body["max_tokens"], 4)
        self.assertEqual(body["temperature"], 0.0)
        self.assertTrue(body["ignore_eos"])

    def test_server_command_branches_by_engine(self):
        args = SimpleNamespace(engine="vllm", server=Path("/vllm"),
                               model=Path("/m.gguf"), model_name="model",
                               server_arg=["--dtype", "float16"])
        command = server_baseline.server_command(args, 9000)
        self.assertEqual(command[:3], ["/vllm", "serve", "/m.gguf"])
        self.assertIn("--served-model-name", command)
        self.assertIn("--no-enable-prefix-caching", command)
        args.engine = "sglang"
        command = server_baseline.server_command(args, 9000)
        self.assertEqual(command[:4], ["/vllm", "-m", "sglang.launch_server",
                                       "--model-path"])
        self.assertIn("--disable-radix-cache", command)


if __name__ == "__main__":
    unittest.main()
