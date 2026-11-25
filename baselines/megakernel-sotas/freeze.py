#!/usr/bin/env python3
"""Publish verified one-off preparation records before starting optimization."""
import argparse
import json
from pathlib import Path
import subprocess
import sysconfig
import time

from baseline import HERE, ROOT, RUNTIME, SOURCES, digest, inspect


def evidence(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--performance", type=Path, required=True)
    parser.add_argument("--adapter-smoke", type=Path, help="current harness smoke when publication and measurement runner hashes differ")
    args = parser.parse_args()
    existing = HERE / "preparation-readout.json"
    if existing.exists() and json.loads(existing.read_text()).get("measurement_extension"):
        raise RuntimeError("initial-only publisher cannot overwrite measurement_extension; preserve the existing preparation record")
    raw_path = args.performance.resolve()
    raw = json.loads(raw_path.read_text())
    case = json.loads((HERE / "case-qwen27b-q4_0.json").read_text())
    gate = case["performance_campaign"]
    if raw["case_id"] != case["id"]:
        raise RuntimeError("measurement case id differs from frozen case")
    expected = {(c["batch"], c["context"]) for c in gate["initial_gate_cells"]}
    if {(c["batch"], c["context"]) for c in raw["cells"]} != expected:
        raise RuntimeError("passing performance cells differ from frozen case")
    for cell in raw["cells"]:
        if not cell["correctness_passed"] or not cell["scratch_bitwise"]:
            raise RuntimeError("performance cell numeric gate failed")
        for mode in cell["modes"]:
            if len(mode["repetitions"]) < gate["independent_repetitions_min"] or any(
                    len(r["samples_ms"]) < gate["measured_steps_min"] for r in mode["repetitions"]):
                raise RuntimeError("insufficient steady-state samples")
    if raw["warmup"] < gate["warmup_steps_min"] or raw["model_sha256"] != case["model"]["sha256"]:
        raise RuntimeError("performance workload/model mismatch")
    # The original sweep stopped at the explicitly recorded numerical failure.
    # Passed cells remain individually verified; the failed cell is not promoted.
    failure_evidence = []
    if raw["status"] == "blocked":
        if len(gate["known_failing_cells"]) != 1:
            raise RuntimeError("one recorded failed cell is required for this preparation sweep")
        failed_cell = gate["known_failing_cells"][0]
        failed = raw_path.parent / f"b{failed_cell['batch']}-ctx{failed_cell['context']}.log"
        if str(failed) not in raw.get("error", "") or "FAILED: model logits mismatch:" not in failed.read_text():
            raise RuntimeError("unrecognized failed sweep; do not publish readiness")
        failure_evidence.append(evidence(failed))
    elif raw["status"] != "passed":
        raise RuntimeError("unfinished performance sweep")
    for name, sha in raw["source_sha256"].items():
        if name.startswith("inference/") and digest(ROOT / name) != sha:
            raise RuntimeError(f"incumbent source changed after measurement: {name}")
    if digest(Path(raw["binary"])) != raw["binary_sha256"]:
        raise RuntimeError("incumbent binary changed after measurement")
    publication_runner_sha256 = digest(ROOT / "benchmark/harness/megakernel_performance.py")
    adapter_evidence = None
    if raw["runner_sha256"] != publication_runner_sha256 or args.adapter_smoke:
        if args.adapter_smoke is None:
            raise RuntimeError("publication runner changed; provide current --adapter-smoke evidence")
        smoke_path = args.adapter_smoke.resolve()
        smoke = json.loads(smoke_path.read_text())
        if smoke["status"] != "passed" or smoke["runner_sha256"] != publication_runner_sha256 or smoke["binary_sha256"] != raw["binary_sha256"]:
            raise RuntimeError("current adapter smoke identity/status mismatch")
        adapter_evidence = evidence(smoke_path)
    native_paths = {
        "hazy": RUNTIME / "hazy-native-final/result.json",
        "pdl": RUNTIME / "native-pdl-verified/result.json",
        "cohere": RUNTIME / "prepare-smoke-cohere.json",
        "mirage": RUNTIME / "prepare-smoke-mirage.json",
        "zoo": RUNTIME / "zoo-gguf-native.json",
    }
    native = {}
    extension = sysconfig.get_config_var("EXT_SUFFIX")
    artifacts = {
        "hazy": [RUNTIME / "hazy-build-source/demos/low-latency-llama" / ("mk_llama" + extension)],
        "pdl": [RUNTIME / "pdl-build-source/demos/low-latency-llama" / ("mk_llama" + extension)],
        "cohere": [RUNTIME / "cohere-build/libmk_release.so", RUNTIME / "cohere-build/mk_ext.abi3.so"],
        "mirage": [RUNTIME / "mirage-build-source/python/mirage" / ("core" + extension),
                   RUNTIME / "mirage-build-source/build/abstract_subexpr/release/libabstract_subexpr.so",
                   RUNTIME / "mirage-build-source/build/formal_verifier/release/libformal_verifier.so"],
        "zoo": [RUNTIME / "zoo-qwen27b-h800.so"],
    }
    for name, path in native_paths.items():
        result = json.loads(path.read_text())
        result = result["results"][0] if "results" in result else result
        if result["status"] != "executed":
            raise RuntimeError(f"native preparation incomplete: {name}")
        binary_evidence = [evidence(binary) for binary in artifacts[name]]
        if binary_evidence[0]["sha256"] != result["binary_sha256"]:
            raise RuntimeError(f"native binary changed after validation: {name}")
        log_evidence = evidence(Path(result.get("log", path.with_suffix(".log"))))
        if result.get("log_sha256") and log_evidence["sha256"] != result["log_sha256"]:
            raise RuntimeError(f"native log changed after validation: {name}")
        native[name] = {"status": "executed", "evidence": evidence(path), "log_evidence": log_evidence,
                        "artifacts": binary_evidence,
                        "classification": result.get("classification", "native-synthetic"),
                        "matched_case": False, "scope": result.get("scope", result.get("numeric_scope"))}
    sources = [inspect(source["id"]) for source in SOURCES]
    if any(s["git_status"] for s in sources):
        raise RuntimeError("downloaded pinned sources are dirty")
    performance = {"schema_version": 1, "status": "passed-for-covered-cells",
        "case_id": case["id"], "case_sha256": digest(HERE / "case-qwen27b-q4_0.json"),
        "incumbent_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "measurement_parent_commit": raw["commit"], "measurement_case_sha256": raw["case_sha256"],
        "measurement_runner_sha256": raw["runner_sha256"],
        "publication_runner_sha256": publication_runner_sha256, "current_adapter_smoke": adapter_evidence,
        "binary_sha256": raw["binary_sha256"], "source_sha256": {k:v for k,v in raw["source_sha256"].items() if k.startswith("inference/")},
        "model_sha256": raw["model_sha256"], "gpu_uuid": raw["gpu_uuid"], "scope": raw["scope"],
        "warmup": raw["warmup"], "steps": raw["steps"], "repeats": raw["repeats"], "cells": raw["cells"],
        "raw_sweep": evidence(raw_path), "raw_sweep_status": raw["status"],
        "failure_evidence": failure_evidence,
        "known_failing_cells": case["performance_campaign"]["known_failing_cells"],
        "not_measured_cells": case["performance_campaign"]["not_measured_cells"],
        "note": "Case metadata was refined after the sweep to record prepared/failed cells. The published Python harness subsequently reused bench.sha256_file and loaded eligibility thresholds from the case; its hash differs from the original measurement runner recorded above. The measured C++ fixture/binary, weights, numeric tolerances, timer and workload were unchanged; the old Python runner source is not archived. Current adapter CLI/parsing was rechecked by the separately recorded smoke."}
    (HERE / "performance-readout.json").write_text(json.dumps(performance, indent=2) + "\n")
    preparation = {"schema_version": 1, "optimization_ready": True,
        "prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "One-off environments/builds/native entry points and validated Instinct performance cells; external full Qwen Q4 equivalence is not asserted.",
        "source_lock_sha256": digest(HERE / "sources.lock.json"),
        "case_sha256": digest(HERE / "case-qwen27b-q4_0.json"),
        "performance_readout_sha256": digest(HERE / "performance-readout.json"),
        "native": native, "sources": sources,
        "prepared_files": {str(p.relative_to(ROOT)): digest(p) for p in
            [HERE / "baseline.py", HERE / "prepare.py", HERE / "zoo_gguf.py", HERE / "freeze.py",
             ROOT / "benchmark/harness/megakernel_performance.py"]},
        "external_matched_count": 0, "external_boundaries": "PORTING.md",
        "loop_scope": "autonomous core inference optimization; performance or validated size-coverage capability KEEP; no provisioning or external baseline ports"}
    (HERE / "preparation-readout.json").write_text(json.dumps(preparation, indent=2) + "\n")
    print(HERE / "preparation-readout.json")


if __name__ == "__main__":
    main()
