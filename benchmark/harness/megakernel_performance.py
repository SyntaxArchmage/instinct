#!/usr/bin/env python3
"""Measure paired, steady-state decode API wall time on the fixed Qwen27B case."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import bench

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "baselines/megakernel-sotas/case-qwen27b-q4_0.json"
MODES = ("conventional", "megakernel", "megakernel-reuse")


digest = bench.sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-build", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batches", default="1,4,16")
    parser.add_argument("--contexts", default="128")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--extended-sizes", action="store_true",
                        help="probe B32/B64 and context8192/16384; preserve failed cells and unsupported conventional timings")
    args = parser.parse_args()
    batches = [int(value) for value in args.batches.split(",")]
    contexts = [int(value) for value in args.contexts.split(",")]
    allowed_batches = (1, 2, 4, 8, 16, 32, 64) if args.extended_sizes else (1, 2, 4, 8, 16)
    allowed_contexts = (128, 4096, 8192, 16384) if args.extended_sizes else (128, 4096)
    if not batches or len(set(batches)) != len(batches) or any(b not in allowed_batches for b in batches):
        parser.error(f"batches must be distinct values from {allowed_batches}")
    if not contexts or len(set(contexts)) != len(contexts) or any(c not in allowed_contexts for c in contexts):
        parser.error(f"contexts must be distinct values from {allowed_contexts}")
    if min(args.warmup, args.steps, args.repeats) < 1:
        parser.error("warmup, steps and repeats must be positive")
    if Path(args.stamp).name != args.stamp or args.stamp in (".", ".."):
        parser.error("stamp must be a directory name")
    case = json.loads(CASE.read_text())
    thresholds = case["performance_campaign"]
    enough_samples = (args.warmup >= thresholds["warmup_steps_min"]
        and args.steps >= thresholds["measured_steps_min"]
        and args.repeats >= thresholds["independent_repetitions_min"])
    if args.device != str(case["device"]["physical_index"]):
        parser.error("device differs from the fixed case")
    model = args.model.resolve()
    binary = args.engine_build.resolve() / "inference/test_cuda_megakernel"
    model_digest = digest(model)
    if model_digest != case["model"]["sha256"]:
        parser.error("model differs from the fixed case")
    run = ROOT / "benchmark/results/model-megakernel-perf" / args.stamp
    run.mkdir(parents=True, exist_ok=False)
    lock_path = ROOT / "var/research/model-megakernel/gpu-0.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "case_id": case["id"], "case_sha256": digest(CASE),
              "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "binary": str(binary), "binary_sha256": digest(binary), "model_sha256": model_digest,
              "runner_sha256": digest(Path(__file__)), "device": args.device,
              "measurement_variant": "extended-sizes-v1" if args.extended_sizes else "fixed-case-v1",
              "requested_cells": [{"batch": b, "context": c} for c in contexts for b in batches],
              "scope": "decode_batch API wall time, including host plan/uploads/synchronization/logits download; prefill/reset/oracle/checks outside timing",
              "history": "ragged context+row%3; teacher-forced token 1004+row%3+step; context grows identically in each mode",
              "warmup": args.warmup, "steps": args.steps, "repeats": args.repeats,
              "gate_eligible": False, "status": "running", "cells": []}
    changed = subprocess.check_output(["git", "ls-files", "--modified", "--others", "--exclude-standard"], cwd=ROOT, text=True)
    source_files = set(changed.splitlines()) | {"inference/tests/unit/test_cuda_megakernel.cpp"}
    report["source_sha256"] = {name: digest(ROOT / name) for name in sorted(source_files) if (ROOT / name).is_file()}
    output = run / "results.json"

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    try:
        with lock_path.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu = subprocess.check_output(["nvidia-smi", "-i", args.device,
                "--query-gpu=name,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
            name, uuid, memory, utilization = [part.strip() for part in gpu.split(",")]
            if name != case["device"]["name"] or int(memory) > 100 or int(utilization) > 0:
                raise RuntimeError(f"fixed GPU unavailable: {gpu}")
            report["gpu_uuid"] = uuid
            save()
            for context in contexts:
                for batch in batches:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device,
                        INSTINCT_TEST_MODEL=str(model), INSTINCT_CUDA_DECODE_DISPATCH="conventional",
                        INSTINCT_MEGAKERNEL_PERF="1", INSTINCT_MEGAKERNEL_PERF_BATCH=str(batch),
                        INSTINCT_MEGAKERNEL_PERF_CONTEXT=str(context),
                        INSTINCT_MEGAKERNEL_PERF_WARMUP=str(args.warmup),
                        INSTINCT_MEGAKERNEL_PERF_STEPS=str(args.steps),
                        INSTINCT_MEGAKERNEL_PERF_REPEATS=str(args.repeats))
                    log_path = run / f"b{batch}-ctx{context}.log"
                    with log_path.open("w") as log:
                        process = subprocess.run([str(binary)], cwd=ROOT, env=env, stdout=log,
                                                 stderr=subprocess.STDOUT, timeout=3600)
                    if process.returncode:
                        if args.extended_sizes:
                            report["cells"].append({"batch": batch, "context": context, "status": "failed",
                                "correctness_passed": False, "gate_eligible": False,
                                "process_exit_code": process.returncode, "log_sha256": digest(log_path),
                                "reason": "numeric, launch or allocation failure; inspect raw log; no accepted timing"})
                            save()
                            print(f"B{batch}/context{context}: failed, evidence retained", flush=True)
                            continue
                        raise RuntimeError(f"numeric/launch check failed: {log_path}")
                    rows = [line.split(",") for line in log_path.read_text().splitlines()
                            if line.startswith("perf,") and not line.startswith("perf,mode,")]
                    summaries = []
                    support = [line.split(",") for line in log_path.read_text().splitlines()
                               if line.startswith("perf_support,conventional,")]
                    if len(support) != 1 or len(support[0]) != 3 or not support[0][2].isdigit():
                        raise RuntimeError(f"missing explicit conventional support boundary: {log_path}")
                    conventional_limit = int(support[0][2])
                    if conventional_limit < 3:
                        raise RuntimeError(f"conventional B3 oracle unsupported: {log_path}")
                    supported_modes = MODES if batch <= conventional_limit else MODES[1:]
                    if batch > conventional_limit and f"perf_unsupported,conventional,{batch},{context},{conventional_limit}" not in log_path.read_text():
                        raise RuntimeError(f"missing explicit conventional unsupported record: {log_path}")
                    for mode in supported_modes:
                        repetitions = []
                        for rep in range(args.repeats):
                            selected = [row for row in rows if row[1] == mode and int(row[4]) == rep]
                            if len(selected) != args.steps or {int(row[5]) for row in selected} != set(range(args.steps)):
                                raise RuntimeError(f"incomplete samples: {mode}/{rep}; {log_path}")
                            if any(int(row[2]) != batch or int(row[3]) != context or int(row[8]) != batch for row in selected):
                                raise RuntimeError(f"case/top1 mismatch: {log_path}")
                            samples = [float(row[6]) for row in selected]
                            repetitions.append({"repeat": rep, "samples_ms": samples,
                                "median_ms": statistics.median(samples), "mean_ms": statistics.mean(samples),
                                "max_abs_logits": max(float(row[7]) for row in selected)})
                        median = statistics.median(rep["median_ms"] for rep in repetitions)
                        summaries.append({"mode": mode, "repetitions": repetitions,
                                          "median_ms": median, "tokens_per_second": batch * 1000 / median})
                    cell = {"batch": batch, "context": context, "correctness_passed": True,
                            "scratch_bitwise": True, "log_sha256": digest(log_path), "modes": summaries}
                    if args.extended_sizes:
                        cell.update(status="passed", gate_eligible=enough_samples, oracle_batch=3,
                            conventional={"status": "measured"} if batch <= conventional_limit else
                                {"status": "unsupported", "batch_limit": conventional_limit,
                                 "reason": "beyond emitted conventional limit; B3 oracle remains checked"})
                    report["cells"].append(cell)
                    save()
                    print(f"B{batch}/context{context}: numeric checks passed", flush=True)
        report["status"] = "partial" if any(c.get("status") == "failed" for c in report["cells"]) else "passed"
        report["gate_eligible"] = report["status"] == "passed" and enough_samples
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        report["status"] = "blocked"
        report["error"] = str(error)
    save()
    print(output)
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
