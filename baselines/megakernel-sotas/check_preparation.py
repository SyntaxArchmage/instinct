#!/usr/bin/env python3
"""Check prepared artifacts without starting agents or CUDA workloads."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from baseline import HERE, ROOT, digest, inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf")
    parser.add_argument("--engine-build", type=Path, default=ROOT / "var/research/model-megakernel/build")
    parser.add_argument("--croqtile-root", type=Path, default=Path("/home/albert/workspace/croqtile"))
    parser.add_argument("--piano-root", type=Path, default=Path("/home/albert/workspace/piano"))
    parser.add_argument("--require-idle", action="store_true")
    parser.add_argument("--require-prepared-binary", action="store_true", help="startup only; later candidates legitimately rebuild")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "workspace": str(ROOT), "checks": {}, "errors": [], "gpu_reserved": False,
              "pending": ["GPU validation of the extended B32/B64 steady-state fixture before first implementation edit"],
              "reference_policy": "zoo whole-model BF16 reference and conventional exact targeting-case baseline permit startup; other references may use native/operator cases or remain unmeasured"}

    def check(name, operation):
        try:
            report["checks"][name] = operation()
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
            report["errors"].append(f"{name}: {error}")

    def identities():
        preparation = json.loads((HERE / "preparation-readout.json").read_text())
        for name, sha in preparation["prepared_files"].items():
            if digest(ROOT / name) != sha:
                raise RuntimeError(f"prepared source changed: {name}")
        for name, sha in [("case-qwen27b-q4_0.json", preparation["case_sha256"]),
                          ("sources.lock.json", preparation["source_lock_sha256"]),
                          ("performance-readout.json", preparation["performance_readout_sha256"])]:
            if digest(HERE / name) != sha:
                raise RuntimeError(f"frozen identity changed: {name}")
        for name, native in preparation["native"].items():
            for evidence in [native["evidence"], native["log_evidence"], *native["artifacts"]]:
                if digest(ROOT / evidence["path"]) != evidence["sha256"]:
                    raise RuntimeError(f"native evidence/artifact changed: {name}/{evidence['path']}")
        extension = preparation["measurement_extension"]
        smoke_evidence = extension["startup_smoke"]
        smoke_path = ROOT / smoke_evidence["path"]
        if digest(smoke_path) != smoke_evidence["sha256"]:
            raise RuntimeError("startup smoke artifact changed")
        smoke = json.loads(smoke_path.read_text())
        if (smoke["status"] != "passed" or smoke["runner_sha256"] != extension["runner_sha256"]
                or smoke["binary_sha256"] != extension["binary_sha256"]
                or smoke["source_sha256"].get("inference/tests/unit/test_cuda_megakernel.cpp") != extension["fixture_sha256"]
                or not all(cell["correctness_passed"] and cell["scratch_bitwise"] for cell in smoke["cells"])
                or [cell["batch"] for cell in smoke["cells"]] != extension["tested_batches"]):
            raise RuntimeError("startup smoke identity/status/coverage mismatch")
        zoo = preparation["native"].get("zoo", {})
        if zoo.get("status") != "executed" or zoo.get("classification") != "same-model-different-math":
            raise RuntimeError("no prepared Qwen whole-model reference")
        native = json.loads((ROOT / zoo["evidence"]["path"]).read_text())
        if not native.get("cells") or not all(cell["finite"] and cell["reset_replay_bitwise"] for cell in native["cells"]):
            raise RuntimeError("Qwen whole-model reference evidence incomplete")
        return {"whole_model_reference": "zoo", "independent_model_oracle_passed": False,
                "native_entrypoints": len(preparation["native"]),
                "external_matched_count": preparation["external_matched_count"],
                "measurement_extension": preparation["measurement_extension"]}

    def sources():
        lock = json.loads((HERE / "sources.lock.json").read_text())
        found = [inspect(source["id"]) for source in lock["sources"]]
        if any(source["git_status"] for source in found):
            raise RuntimeError("reference sources are dirty")
        return [{"id": source["id"], "commit": source["commit"]} for source in found]

    def model():
        actual = digest(args.model)
        expected = json.loads((HERE / "case-qwen27b-q4_0.json").read_text())["model"]["sha256"]
        if actual != expected:
            raise RuntimeError("GGUF checkpoint identity differs")
        return {"sha256": actual, "bytes": args.model.stat().st_size}

    def tools():
        paths = {name: shutil.which(name) for name in ("python3", "cmake", "node", "claude", "nsys", "ncu")}
        paths.update(nvcc="/usr/local/cuda-13.0/bin/nvcc",
                     compute_sanitizer="/usr/local/cuda-13.0/bin/compute-sanitizer",
                     choreo=str(args.croqtile_root / "build-release/choreo"))
        for name, path in paths.items():
            if not path or not os.access(path, os.X_OK):
                raise RuntimeError(f"missing executable: {name}")
        return paths

    def build():
        binary = args.engine_build / "inference/test_cuda_megakernel"
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise RuntimeError("missing compiled measurement fixture")
        cache = (args.engine_build / "CMakeCache.txt").read_text()
        if "CMAKE_HOME_DIRECTORY:INTERNAL=" + str(ROOT) not in cache:
            raise RuntimeError("engine build belongs to a different workspace")
        actual = digest(binary)
        expected = json.loads((HERE / "preparation-readout.json").read_text())["measurement_extension"]["binary_sha256"]
        if args.require_prepared_binary and actual != expected:
            raise RuntimeError("startup binary differs from prepared smoke")
        return {"binary": str(binary), "sha256": actual, "matches_initial_prepared_binary": actual == expected}

    def piano():
        required = ["packages/cli/bin/piano.mjs", "node_modules/tsx/package.json", "recipes/workflows/instinct-megakernel-rsi.yml"]
        if any(not (args.piano_root / name).is_file() for name in required):
            raise RuntimeError("Piano CLI/dependencies/recipe missing")
        return {"root": str(args.piano_root), "provider_live_probe": "not run; no model request"}

    check("prepared_identities", identities)
    check("reference_sources", sources)
    check("model", model)
    check("tools", tools)
    check("build", build)
    check("piano", piano)
    def gpu():
        raw = subprocess.check_output(["nvidia-smi", "-i", "0",
            "--query-gpu=name,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip()
        name, uuid, memory, utilization = [part.strip() for part in raw.split(",")]
        case = json.loads((HERE / "case-qwen27b-q4_0.json").read_text())
        if name != case["device"]["name"] or case["device"]["physical_index"] != 0:
            raise RuntimeError("physical GPU0 differs from the fixed case")
        return {"name": name, "uuid": uuid, "memory_used_mib": int(memory), "utilization_percent": int(utilization),
                "idle_at_check": int(memory) <= 100 and int(utilization) == 0}

    check("gpu", gpu)
    report["gpu_idle_at_check"] = report["checks"].get("gpu", {}).get("idle_at_check", False)
    report["status"] = "blocked" if report["errors"] else "ready-for-gpu-validation"
    if not report["errors"] and args.require_idle and not report["gpu_idle_at_check"]:
        report["status"] = "waiting-for-gpu"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ready-for-gpu-validation" else 2


if __name__ == "__main__":
    raise SystemExit(main())
