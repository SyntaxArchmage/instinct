#!/usr/bin/env python3
"""Record the real-model persistent decode test through an external binary.

The short teacher-forced sweep checks correctness and initial capability. Wall
times include plan construction, uploads, allocation and logits downloads; they
are not GPU-only latency, a steady-state serving benchmark, or a quality score.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import bench

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def server_smoke(binary, model, device, run):
    """Exercise the existing HTTP frontend with each explicit decode dispatch."""
    reference = None
    result = []
    tokens = ",".join(str(i) for i in range(1000, 1009))
    body = bench.parity_generate_body(tokens, 8)
    for mode in ("conventional", "megakernel", "megakernel-reuse"):
        port = bench.free_port()
        command = [str(binary), "--model", str(model), "--backend", "cuda",
                   "--host", "127.0.0.1", "--port", str(port),
                   "--max-concurrency", "4", "--prefill-cache-tokens", "0"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, INSTINCT_CUDA_DECODE_DISPATCH=mode)
        log_path = run / f"server-{mode}.log"
        entry = {"dispatch": mode, "argv": command, "bursts": []}
        with log_path.open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            bench.wait_health(port, 240, process, str(log_path))
            for concurrency in (1, 4):
                burst = bench.run_burst(port, [bench.BurstRequest("/generate", body)] * concurrency,
                                        180, gauge="stats")
                streams = [sample["streams"][0] for sample in burst.samples]
                if any(len(stream) != 8 for stream in streams):
                    raise RuntimeError(f"short HTTP generation from {mode}")
                if reference is None:
                    reference = streams[0]
                entry["bursts"].append({"concurrency": concurrency, "streams": streams,
                    "all_match_conventional": all(stream == reference for stream in streams),
                    "matched_prefixes": [bench.matched_prefix(stream, reference) for stream in streams],
                    "peak_active": bench.burst_summary(burst)["peak_active"],
                    "burst_wall_s": burst.burst_wall_s})
        finally:
            bench.stop_server(process)
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-build", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--stamp", required=True)
    parser.add_argument("--server-smoke", action="store_true",
                        help="also exercise HTTP generation at concurrency 1 and 4")
    args = parser.parse_args()
    if not 1 <= args.max_batch <= 64 or not 1 <= args.steps <= 32:
        parser.error("max-batch must be 1..64 and steps 1..32")
    if Path(args.stamp).name != args.stamp or args.stamp in (".", ".."):
        parser.error("stamp must be a directory name")
    run = ROOT / "benchmark/results/model-megakernel" / args.stamp
    run.mkdir(parents=True, exist_ok=False)
    binary = args.engine_build.resolve() / "inference/test_cuda_megakernel"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device,
               INSTINCT_TEST_MODEL=str(args.model.resolve()),
               INSTINCT_CUDA_DECODE_DISPATCH="conventional",
               INSTINCT_MEGAKERNEL_MAX_BATCH=str(args.max_batch),
               INSTINCT_MEGAKERNEL_STEPS=str(args.steps))
    changed = subprocess.check_output(
        ["git", "ls-files", "--modified", "--others", "--exclude-standard"], cwd=ROOT, text=True)
    sources = sorted(set(changed.splitlines()) | {str(Path(__file__).relative_to(ROOT))})
    result = {
        "scope": __doc__, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        "source_sha256": {p: digest(ROOT / p) for p in sources if (ROOT / p).is_file()},
        "binary": str(binary), "binary_sha256": digest(binary),
        "model": str(args.model.resolve()), "model_sha256": digest(args.model),
        "argv": [str(binary)], "device": args.device, "max_batch": args.max_batch,
        "steps": args.steps, "status": "running",
        "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version",
                                         "--format=csv"], text=True),
    }
    output = run / "results.json"

    def save():
        output.write_text(json.dumps(result, indent=2) + "\n")

    save()
    try:
        with (run / "test.log").open("w") as log:
            process = subprocess.run([str(binary)], cwd=ROOT, env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
        result["returncode"] = process.returncode
        lines = (run / "test.log").read_text().splitlines()
        header = next((line for line in lines if line.startswith("mode,batch,step,")), None)
        if process.returncode or header is None or "CUDA megakernel tests passed" not in lines:
            raise RuntimeError(f"real-model test did not pass; see {run / 'test.log'}")
        table = [header] + [line for line in lines if line.startswith(("conventional,", "separate,", "reuse,"))]
        (run / "timings.csv").write_text("\n".join(table) + "\n")
        rows = list(csv.DictReader(io.StringIO("\n".join(table))))
        result["summary"] = []
        for batch in sorted({int(row["batch"]) for row in rows}):
            for mode in ("conventional", "separate", "reuse"):
                selected = [r for r in rows if int(r["batch"]) == batch and r["mode"] == mode]
                if not selected:
                    continue
                assert len(selected) == args.steps
                # Exclude first-step allocation from the diagnostic median.
                warm = selected[1:] or selected
                result["summary"].append({
                    "batch": batch, "mode": mode, "samples": len(warm),
                    "wall_ms_median": statistics.median(float(r["wall_ms"]) for r in warm),
                    "max_abs_logits_vs_conventional": max(float(r["max_abs"]) for r in selected),
                    "all_top1_match": all(int(r["top1_matches"]) == batch for r in selected),
                    **{key: int(selected[-1][key]) for key in
                       ("instructions", "launches", "blocks", "registers", "shared_bytes", "resident_ctas")},
                })
        result["separate_reuse_bitwise"] = True  # asserted for every full logits row by the binary
        if args.server_smoke:
            server = args.engine_build.resolve() / "inference/instinct-server"
            result["server_binary_sha256"] = digest(server)
            result["server_smoke"] = server_smoke(server, args.model.resolve(), args.device, run)
        result["status"] = "passed"
        result["log_sha256"] = digest(run / "test.log")
        result["limitations"] = [
            "Only three synthetic ragged prompt histories; not task-quality validation.",
            "Q8 activation rounding is retained, but generic f32 dot/reduction arithmetic differs from optimized dp4a.",
            "Separate/reuse use the same executor and arithmetic; scratch allocation alone is varied.",
            "Conventional fixed-batch measurements stop at 16; no unsupported baseline numbers are synthesized.",
            "Larger batch execution does not demonstrate that resource reuse enabled it.",
        ]
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = repr(error)
        raise
    finally:
        save()
    print(output)
    for row in result["summary"]:
        print(row["mode"], row["batch"], round(row["wall_ms_median"], 3), "ms")


if __name__ == "__main__":
    main()
