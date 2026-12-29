#!/usr/bin/env python3
"""Reproduce the paper fixture's sample, retaining inter-session chronology."""

import argparse
import collections
import hashlib
import json
import random
import subprocess
from pathlib import Path


def extract(directory, out, seed=1):
    files = sorted(directory.glob("release_*_traces_*.jsonl.zst"))
    if len(files) != 119:
        raise ValueError("expected the pinned release's 119 daily shards")
    groups = collections.defaultdict(dict)
    for path in files:
        week = path.name.split("_traces_")[0]
        with subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE) as process:
            for line in process.stdout:
                session = json.loads(line)
                if session["harness"].startswith("eval") or len(session["requests"]) < 30:
                    continue
                requests = sorted(session["requests"], key=lambda request: request["start_ms"])[:30]
                rows = []
                for request in requests:
                    blocks = request["block_ids"][3::4]
                    output = request["provider_tokens"].get("completion") or 0
                    if not 1 <= len(blocks) <= 2048 or output < 1 or len(blocks) * 64 + output > 131072:
                        break
                    rows.append((request["start_ms"], blocks, output))
                if len(rows) == 30:
                    groups[(week, session["user_id"])][session["session_id"]] = rows
            if process.wait():
                raise RuntimeError(f"decompression failed: {path.name}")
    eligible = [sessions for sessions in groups.values() if len(sessions) >= 24]
    rng = random.Random(seed)
    selected = rng.sample(list(rng.choice(eligible).values()), 24)
    start = min(request[0] for session in selected for request in session)
    names = {}
    records = []
    for index, session in enumerate(selected):
        requests = []
        for timestamp, blocks, output in session:
            ids = [names.setdefault(block, -len(names) - 1) for block in blocks]
            requests.append({"t": (timestamp - start) / 1000, "in": len(ids) * 64,
                             "out": output, "hash_ids": ids})
        records.append({"id": f"freeinference-{index}", "requests": requests})
    payload = "".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload)
    metadata = {"dataset": "harvardMadsys/freeinference_agentic_trace",
                "revision": "f65ece8f88f53e3d4e86766b565b8bc3f79344b1",
                "seed": seed, "daily_shards": len(files), "eligible_user_weeks": len(eligible),
                "sampled_user_weeks": 1, "sessions": len(records), "block_tokens": 64,
                "fixture_sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "chronology": "original request start_ms, shifted by one common origin",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    extract(args.directory, args.out)


if __name__ == "__main__":
    main()
