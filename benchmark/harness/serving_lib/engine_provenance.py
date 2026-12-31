"""What produced an engine measurement: binaries, sources, card, command line."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time


def run(*command: str) -> str:
    done = subprocess.run(command, capture_output=True, text=True)
    return (done.stdout + done.stderr).strip()


def provenance(args) -> dict:
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return {"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": sys.argv,
            "engine_commit": run("git", "-C", str(args.code), "rev-parse", "HEAD"),
            "server_sha256": hashlib.sha256(args.server.read_bytes()).hexdigest(),
            "llama_server_sha256": hashlib.sha256(args.llama_server.read_bytes()).hexdigest(),
            "gpu": run("nvidia-smi", "-i", card, "--query-gpu=name,driver_version,memory.total",
                       "--format=csv,noheader")}
