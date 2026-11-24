#!/usr/bin/env python3
"""Build and run the standalone CUDA resource-lifetime experiment in this repo."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "inference/src/kernel/cuda/experiments/resource_lifetime.cu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default="/usr/local/cuda/bin/nvcc")
    parser.add_argument("--arch", default="sm_90")
    parser.add_argument("--device", default="0")
    parser.add_argument("--stamp", default=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    args = parser.parse_args()
    if Path(args.stamp).name != args.stamp or args.stamp in (".", ".."):
        parser.error("stamp must be a single directory name")
    run = ROOT / "benchmark/results/megakernel" / args.stamp
    run.mkdir(parents=True, exist_ok=False)
    build = ROOT / "var/research/megakernel/build" / args.stamp
    build.mkdir(parents=True, exist_ok=False)
    binary = build / "resource-lifetime"
    command = [args.nvcc, "-O3", "-std=c++17", f"-arch={args.arch}",
               "-Xptxas=-v", "-lineinfo", str(SOURCE), "-o", str(binary)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device)
    manifest = {
        "experiment": "cta-local-shared-memory-lifetime",
        "scope": "synthetic resource experiment; not model throughput or serving",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "build_argv": command,
        "cuda_visible_devices": args.device,
        "nvcc": subprocess.check_output([args.nvcc, "--version"], text=True),
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total",
                                         "--format=csv"], text=True),
        "status": "started",
    }
    manifest_path = run / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    with (run / "build.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        manifest["status"] = "build_failed"
    else:
        with (run / "timings.csv").open("w") as output, (run / "run.log").open("w") as log:
            result = subprocess.run([str(binary)], cwd=ROOT, env=env, stdout=output, stderr=log)
        manifest["status"] = "passed" if result.returncode == 0 else "run_failed"
    manifest["returncode"] = result.returncode
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(manifest_path)
    if result.returncode:
        raise SystemExit(result.returncode)
    rows = list(csv.DictReader(io.StringIO((run / "timings.csv").read_text())))
    for row in rows:
        if row["work_units_per_sm"] == "64":
            print(row)


if __name__ == "__main__":
    main()
