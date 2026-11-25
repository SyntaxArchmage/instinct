#!/usr/bin/env python3
"""Fetch pinned Mega kernel sources and run explicitly scoped diagnostics.

External native diagnostics are never treated as the matched Qwen Q4_0 case.
This script uses subprocesses only; it does not link or import Instinct.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / "var/research/model-megakernel/baselines"
SOURCES = json.loads((HERE / "sources.lock.json").read_text())["sources"]
BY_ID = {source["id"]: source for source in SOURCES}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def capture(argv, cwd=None, env=None):
    return subprocess.check_output(argv, cwd=cwd, text=True, stderr=subprocess.STDOUT,
                                   timeout=60, env=env).strip()


def command(argv, log, cwd=None, env=None, timeout=1800):
    with log.open("a") as stream:
        stream.write(json.dumps({"argv": list(map(str, argv)), "cwd": str(cwd)}) + "\n")
        stream.flush()
        result = subprocess.run(list(map(str, argv)), cwd=cwd, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {argv[0]}; log: {log}")


def source_path(name):
    return HERE / "sources" / name


def check_pin(name):
    source = source_path(name)
    actual = capture(["git", "-C", str(source), "rev-parse", "HEAD"])
    if actual != BY_ID[name]["commit"]:
        raise RuntimeError(f"{name}: HEAD differs from sources.lock.json; preserve and inspect it")
    return source


def fetch(name, log):
    source = source_path(name)
    if (source / ".git").exists():
        try:
            return {"source": str(check_pin(name)), "status": "present"}
        except subprocess.CalledProcessError:
            # Resume a fetch that never produced HEAD, without resetting files.
            if any(p.name != ".git" for p in source.iterdir()):
                raise RuntimeError(f"incomplete nonempty source: {source}")
    else:
        if source.exists() and any(source.iterdir()):
            raise RuntimeError(f"refusing to replace existing directory: {source}")
        source.mkdir(parents=True, exist_ok=True)
        command(["git", "init", "--quiet", source], log)
        command(["git", "-C", source, "remote", "add", "origin",
                 BY_ID[name]["repository"] + ".git"], log)
    command(["git", "-C", source, "config", "remote.origin.promisor", "true"], log)
    command(["git", "-C", source, "config", "remote.origin.partialclonefilter", "blob:none"], log)
    command(["git", "-C", source, "fetch", "--filter=blob:none", "--depth", "1", "origin",
             BY_ID[name]["commit"]], log)
    if name == "zoo":
        # Upstream includes large historical run archives. All engine/eval code
        # is present; old run payloads can be materialized explicitly later.
        command(["git", "-C", source, "sparse-checkout", "init", "--cone"], log)
        command(["git", "-C", source, "sparse-checkout", "set", "engines", "eval",
                 "mkserve", "tests", "scripts"], log)
    command(["git", "-C", source, "checkout", "--detach", "FETCH_HEAD"], log)
    check_pin(name)
    return {"source": str(source), "status": "downloaded"}


def inspect(name):
    source = check_pin(name)
    licenses = [p for p in source.glob("*LICENSE*") if p.is_file()]
    licenses += [p for p in source.glob("*COPYING*") if p.is_file()]
    return {**BY_ID[name], "source": str(source), "downloaded": True,
            "git_status": capture(["git", "-C", str(source), "status", "--short"]),
            "license_files": [{"path": str(p.relative_to(source)), "sha256": digest(p)}
                              for p in licenses],
            "submodules": capture(["git", "-C", str(source), "submodule", "status"])}


def build_pdl(log, nvcc):
    # Keep fetched sources pristine and adaptations in a reproducible build copy.
    source = check_pin("pdl")
    tk = check_pin("thunderkittens")
    copy = RUNTIME / "pdl-build-source"
    if not copy.exists():
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    includes = capture([sys.executable, "-c",
                       "import pathlib,torch,sysconfig; print('-I'+sysconfig.get_path('include')"
                       "+' -I'+str(pathlib.Path(torch.__file__).parent/'include'))"])
    ext = sysconfig.get_config_var("EXT_SUFFIX")
    args = ["make", "-C", copy / "demos/low-latency-llama", "-j2", "GPU=H100",
            f"NVCC={nvcc}", "PERSISTENT_VM=1", f"PYTHON={sys.executable}",
            f"PYTHON_INCLUDES={includes}", f"THUNDERKITTENS_ROOT={tk}",
            f"MEGAKERNELS_ROOT={copy}"]
    # The ancillary graph helper has separate hard-coded 132-SM QKV assertions;
    # build it from upstream geometry. Only the persistent VM is retargeted.
    helper = copy / "demos/low-latency-llama" / ("mk_mlp_simt" + ext)
    if not helper.exists():
        header = copy / "demos/low-latency-llama/llama.cuh"
        if "#define H100_SM_COUNT 114" in header.read_text():
            raise RuntimeError("incomplete PDL build: recreate only its owned build copy")
        command(args + [helper.name], log)
    header = copy / "demos/low-latency-llama/llama.cuh"
    header.write_text(header.read_text().replace("#define H100_SM_COUNT 132",
                                                 "#define H100_SM_COUNT 114"))
    scheduler = copy / "megakernels/demos/latency/scheduler.py"
    scheduler.write_text(scheduler.read_text().replace(
        "max_attn_partitions = get_sm_count(device)",
        "max_attn_partitions = ((get_sm_count(device) + 15) // 16) * 16"))
    command(args + ["mk_llama" + ext], log)
    return {"status": "built", "scope": "native synthetic Llama1B persistent VM on 114-SM H800",
            "build_source": str(copy), "matched_case": False,
            "adaptations": ["H100_SM_COUNT=114 for VM", "attention partition storage padded to 16",
                            "ancillary graph helper built with original 132-SM geometry"],
            "binary": str(copy / "demos/low-latency-llama" / ("mk_llama" + ext))}


def build(name, log, nvcc):
    source = check_pin(name)
    if name == "hazy":
        copy = RUNTIME / "hazy-build-source"
        if not copy.exists():
            shutil.copytree(source, copy, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        header = copy / "demos/low-latency-llama/llama.cuh"
        header.write_text(header.read_text().replace("#define H100_SM_COUNT 132", "#define H100_SM_COUNT 114"))
        scheduler = copy / "megakernels/demos/latency/scheduler.py"
        scheduler.write_text(scheduler.read_text().replace("max_attn_partitions = get_sm_count(device)",
            "max_attn_partitions = ((get_sm_count(device) + 15) // 16) * 16"))
        includes = capture([sys.executable, "-c", "import pathlib,torch; print(pathlib.Path(torch.__file__).parent/'include')"])
        binary = copy / "demos/low-latency-llama" / ("mk_llama" + sysconfig.get_config_var("EXT_SUFFIX"))
        command([nvcc, copy / "demos/low-latency-llama/llama.cu", "-o", binary,
            "-DNDEBUG", "-DKITTENS_HOPPER", "-arch=sm_90a", "-std=c++20", "-O3", "--use_fast_math",
            "--expt-extended-lambda", "--expt-relaxed-constexpr", "-shared", "-Xcompiler=-fPIC",
            "-Xcompiler=-Wno-psabi", "-I" + str(check_pin("thunderkittens") / "include"),
            "-I" + str(copy / "include"), "-I" + includes, "-I" + sysconfig.get_path("include"),
            "-lcuda", "-lcudart", "-lcublas", "-lpthread", "-ldl", "-lrt"], log)
        return {"status": "built", "matched_case": False, "binary": str(binary),
                "sha256": digest(binary), "scope": "pinned Hazy persistent VM retargeted to 114 SMs"}
    if name == "pdl":
        return build_pdl(log, nvcc)
    if name in ("cohere", "mirage"):
        import prepare
        binary = prepare.build(name, log)
        return {"status": "built", "binary": str(binary), "sha256": digest(binary), "matched_case": False}
    if name == "zoo":
        binary = RUNTIME / "zoo-qwen27b-h800.so"
        command([nvcc, "-O3", "-std=c++17", "-arch=sm_90", "--shared", "-Xcompiler=-fPIC",
                 source / "engines/qwen3.8-27b_b200/offline-a/engine/mk.cu", "-o", binary], log)
        return {"status": "built", "scope": "Track A compilation only, no model execution",
                "binary": str(binary), "sha256": digest(binary), "matched_case": False}
    raise RuntimeError(f"{name}: native build prerequisites and matched adapter gaps are in PORTING.md; "
                       "no automatic global dependency installation")


def native_smoke(name, log, device, model):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
    if name in ("cohere", "mirage"):
        import prepare
        return prepare.smoke(name, log, device)
    if name in ("pdl", "hazy"):
        source = RUNTIME / (name + "-build-source")
        fixture = RUNTIME / "pdl-build-source"
        env["PYTHONPATH"] = str(fixture)
        probe = capture([sys.executable, "-c",
                         "import torch; p=torch.cuda.get_device_properties(0); "
                         "print(p.multi_processor_count)"], cwd=ROOT, env=env)
        if probe != "114":
            raise RuntimeError("this native PDL adaptation requires a 114-SM GPU")
        out = log.with_suffix(".jsonl")
        if name == "pdl":
            command([sys.executable, fixture / "experiments/pdl-reconstruction/validate_bindings.py",
                     "--mk-dir", source / "demos/low-latency-llama", "--require-persistent"], log, env=env)
        command([sys.executable, fixture / "experiments/pdl-reconstruction/harness/bench_hazy.py",
                 "--repo", source, "--modes", "torch_graph,mk_kernel,mk_graph",
                 "--contexts", "32,128", "--layers", "16", "--schedulers", "wave",
                 "--warmup", "2", "--iterations", "5", "--trials", "1", "--seed", "1234",
                 "--device", "cuda:0", "--output", out], log, env=env)
        rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        checked = []
        for context in (32, 128):
            for variant in ("torch_graph", "mk_kernel", "mk_graph", "mk_sched_wave"):
                samples = [row for row in rows
                           if row.get("context") == context and row.get("variant") == variant]
                if len(samples) != 1 or samples[0].get("correct") is not True:
                    raise RuntimeError(f"native correctness missing/failed: {context}/{variant}; {out}")
                checked.append({"context": context, "variant": variant, "correct": True})
        binary = source / "demos/low-latency-llama" / (
            "mk_llama" + sysconfig.get_config_var("EXT_SUFFIX"))
        return {"status": "executed", "scope": "synthetic BF16 Llama1B/B1; native smoke only",
                "matched_case": False, "raw_path": str(out), "raw_sha256": digest(out),
                "checked_variants": checked, "source_commit": BY_ID[name]["commit"],
                "fixture_commit": BY_ID["pdl"]["commit"],
                "binary_sha256": digest(binary),
                "provenance_note": "Raw harness repo_commit resolves the enclosing Instinct tree "
                                   "because the build copy has no .git; use source_commit and "
                                   "sources.lock.json for donor identity. mk_layers_16 rows have "
                                   "no independent correctness flag and are not accepted checks."}
    if name == "zoo":
        case = json.loads((HERE / "case-qwen27b-q4_0.json").read_text())
        if digest(model) != case["model"]["sha256"]:
            raise RuntimeError("zoo adapter requires the fixed GGUF checkpoint")
        out = log.with_suffix(".json")
        command([sys.executable, HERE / "zoo_gguf.py", "--model", model,
                 "--binary", RUNTIME / "zoo-qwen27b-h800.so", "--output", out], log, env=env)
        result = json.loads(out.read_text())
        if result["status"] != "executed":
            raise RuntimeError("zoo full-model execution did not complete")
        return {"status": "executed", "scope": "full Qwen27B from GGUF-dequantized BF16 weights, B1/4/8",
                "classification": "same-model-different-math", "matched_case": False,
                "independent_model_oracle_passed": False, "raw_path": str(out), "raw_sha256": digest(out)}
    raise RuntimeError(f"{name}: no installed native model runner; see PORTING.md")


def matched(name, args, log):
    case = json.loads((HERE / "case-qwen27b-q4_0.json").read_text())
    if name != "instinct":
        return {"status": "unsupported", "matched_case": False,
                "case_id": case["id"], "reasons": BY_ID[name]["matched_case_blockers"]}
    if args.device != str(case["device"]["physical_index"]):
        raise RuntimeError("device differs from the fixed case; define a separate case identity")
    gpu_name = capture(["nvidia-smi", "-i", args.device, "--query-gpu=name",
                        "--format=csv,noheader"])
    if gpu_name != case["device"]["name"]:
        raise RuntimeError(f"GPU model differs from the fixed case: {gpu_name}")
    model = args.model.resolve()
    if digest(model) != case["model"]["sha256"]:
        raise RuntimeError("model digest differs from the fixed case")
    if args.max_batch not in case["correctness"]["batches"]:
        raise RuntimeError("max-batch must be one of the case batch sizes")
    command([sys.executable, ROOT / "benchmark/harness/model_megakernel.py",
             "--engine-build", args.engine_build.resolve(), "--model", model,
             "--device", args.device, "--max-batch", str(args.max_batch),
             "--steps", "3", "--stamp", args.stamp], log, cwd=ROOT)
    result = ROOT / "benchmark/results/model-megakernel" / args.stamp / "results.json"
    if json.loads(result.read_text())["status"] != "passed":
        raise RuntimeError(f"model check did not pass: {result}")
    return {"status": "passed", "matched_case": True, "case_id": case["id"],
            "max_batch_tested": args.max_batch, "scope": "correctness smoke, not steady-state performance",
            "raw_path": str(result)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "inspect", "build", "native-smoke", "matched"])
    parser.add_argument("baseline", choices=[*BY_ID, "all", "instinct"])
    parser.add_argument("--device", default="0")
    parser.add_argument("--nvcc", default="/usr/local/cuda-12.8/bin/nvcc")
    parser.add_argument("--model", type=Path, default=ROOT / "var/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_0.gguf")
    parser.add_argument("--engine-build", type=Path, default=ROOT / "var/research/model-megakernel/build")
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--stamp", default=time.strftime("baselines-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if Path(args.stamp).name != args.stamp or args.stamp in (".", ".."):
        parser.error("stamp must be a directory name")
    if args.baseline == "instinct" and args.action != "matched":
        parser.error("instinct supports the matched action")
    RUNTIME.mkdir(parents=True, exist_ok=True)
    run = RUNTIME / args.stamp
    run.mkdir(exist_ok=False)
    names = list(BY_ID) if args.baseline == "all" else [args.baseline]
    report = {"action": args.action, "device": args.device,
              "source_lock_sha256": digest(HERE / "sources.lock.json"),
              "case_sha256": digest(HERE / "case-qwen27b-q4_0.json"),
              "runner_sha256": digest(Path(__file__)), "results": []}
    failed = False
    for name in names:
        log = run / (name + ".log")
        try:
            if args.action == "fetch": result = fetch(name, log)
            elif args.action == "inspect": result = inspect(name)
            elif args.action == "build": result = build(name, log, args.nvcc)
            elif args.action == "native-smoke": result = native_smoke(name, log, args.device, args.model)
            else: result = matched(name, args, log)
            failed |= result.get("status") == "unsupported"
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            result = {"status": "blocked", "reason": str(error)}
            failed = True
        report["results"].append({"baseline": name, **result, "log": str(log)})
        (run / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
