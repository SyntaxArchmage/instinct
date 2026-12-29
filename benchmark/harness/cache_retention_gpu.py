#!/usr/bin/env python3
"""Idle-GPU calibration for cache_retention.py, with contamination rejection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import cache_retention as replay


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot():
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,name",
        "--format=csv,noheader,nounits"], text=True).splitlines()
    devices = {}
    for row in rows:
        index, uuid, util, memory, name = [item.strip() for item in row.split(",")]
        devices[index] = {"uuid": uuid, "util": int(util), "memory_mib": int(memory), "name": name}
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    for device in devices.values():
        device["pids"] = [int(row.split(",")[1]) for row in apps.splitlines()
                          if row.split(",")[0].strip() == device["uuid"]]
    return devices


def wait_idle(gpu, idle_s, timeout_s):
    deadline = time.monotonic() + timeout_s
    since = {}
    announced = None
    while time.monotonic() < deadline:
        devices = snapshot()
        candidates = [gpu] if gpu != "auto" else sorted(devices, reverse=True)
        idle_devices = []
        for candidate in candidates:
            device = devices[candidate]
            idle = not device["pids"] and device["util"] == 0
            since[candidate] = (since.get(candidate) or time.monotonic()) if idle else None
            if idle:
                idle_devices.append(candidate)
            if since[candidate] and time.monotonic() - since[candidate] >= idle_s:
                return candidate, device
        state = "idle " + ",".join(idle_devices) if idle_devices else "occupied"
        if state != announced:
            print(f"GPU {gpu}: {state}", flush=True)
            announced = state
        time.sleep(2)
    raise RuntimeError(f"GPU {gpu} did not reach the idle window")


class Guard:
    def __init__(self, command, gpu, log, allowed_pids=()):
        self.allowed_pids = set(allowed_pids)
        device = snapshot()[gpu]
        if set(device["pids"]) - self.allowed_pids:
            raise RuntimeError("GPU occupied before launch")
        self.log = log.open("w")
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": device["uuid"],
                                             "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
        self.gpu = gpu
        self.contaminated = False
        self.done = threading.Event()
        self.monitor = threading.Thread(target=self.watch, daemon=True)
        self.monitor.start()

    def watch(self):
        try:
            while not self.done.wait(1):
                if self.process.poll() is not None:
                    return
                foreign = set(snapshot()[self.gpu]["pids"]) - self.allowed_pids - {self.process.pid}
                if foreign:
                    self.contaminated = True
                    self.process.terminate()
                    return
        except Exception:
            self.contaminated = True
            self.process.terminate()

    def finish(self, stop=False):
        if stop and self.process.poll() is None:
            self.process.terminate()
        try:
            code = self.process.wait(timeout=20 if stop else None)
        except subprocess.TimeoutExpired:
            self.process.kill()
            code = self.process.wait()
        self.done.set()
        self.monitor.join()
        self.log.close()
        if self.contaminated:
            raise RuntimeError("external compute process entered GPU; calibration rejected")
        if not stop and code:
            raise RuntimeError(f"measurement failed with exit {code}")


def prefill(server, model, gpu, out, reps, long_reps=1,
            lengths=(1024, 4096, 16384, 32768, 65536, 120064)):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = out / "kv-config.json"
    config.write_text(json.dumps({"schema": "kv-cache-config.v1", "backend": "paged_radix",
                                  "paged_reserve_mib": 49152, "prefill_chunk": 128}))
    command = [str(server), "--model", str(model), "--backend", "cuda", "--port", str(port),
               "--kv-cache-config", str(config), "--prefill-cache-tokens", "0"]
    guard = Guard(command, gpu, out / "prefill-server.log")
    base = f"http://127.0.0.1:{port}"
    results = []
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if guard.process.poll() is not None:
                raise RuntimeError("server exited before readiness")
            try:
                urllib.request.urlopen(base + "/health", timeout=1).close()
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("server readiness timeout")
        for tokens in lengths:
            samples = []
            for rep in range(reps if tokens <= 32768 else long_reps):
                body = ("tokens=" + ",".join(map(str, range(1, tokens + 1)))
                        + "&max_new_tokens=1&eos=-1&temperature=0")
                start = time.monotonic()
                request = urllib.request.Request(base + "/generate", data=body.encode())
                with urllib.request.urlopen(request, timeout=900) as response:
                    result = json.load(response)
                wall_s = time.monotonic() - start
                timings = result["timings"]
                if timings["cache_n"] != 0 or timings["prompt_n"] != tokens:
                    raise RuntimeError("unexpected cache reuse in cold prefill calibration")
                samples.append({"prompt_s": timings["prompt_ms"] / 1000, "wall_s": wall_s,
                                "timings": timings})
                (out / f"prefill-{tokens}-{rep}.json").write_text(json.dumps(result, indent=2) + "\n")
                print(f"GPU {gpu}: prefill {tokens} rep {rep}: {samples[-1]['prompt_s']:.3f}s", flush=True)
            results.append({"tokens": tokens, "samples": samples,
                            "median_s": statistics.median(sample["prompt_s"] for sample in samples)})
    finally:
        guard.finish(stop=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--cpu-report", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--long-reps", type=int, default=1)
    parser.add_argument("--max-prefill-tokens", type=int, default=120064)
    parser.add_argument("--idle-s", type=float, default=120)
    parser.add_argument("--wait-s", type=float, default=900)
    args = parser.parse_args()
    if not 1 <= args.reps <= 100 or args.long_reps < 1 or args.max_prefill_tokens < 1024:
        parser.error("invalid repetition count or maximum prefill depth")
    lengths = [tokens for tokens in (1024, 4096, 16384, 32768, 65536, 120064)
               if tokens <= args.max_prefill_tokens]
    cpu_report = None
    if args.cpu_report:
        if not args.model:
            parser.error("--cpu-report requires --model for prefill calibration")
        cpu_report = json.loads(args.cpu_report.read_text())
        depth = max(request["depth_blocks"] * result.get("block_tokens", 64)
                    for result in cpu_report["results"] for request in result["request_metrics"])
        if depth > max(lengths):
            parser.error(f"replay depth {depth} exceeds calibration coverage {max(lengths)}; "
                         "omit --cpu-report to measure calibration alone")
    args.out.mkdir(parents=True, exist_ok=True)
    args.gpu, device = wait_idle(args.gpu, args.idle_s, args.wait_s)
    probe = args.build.resolve() / "inference/probe_cuda_retention"
    server = args.build.resolve() / "inference/instinct-server"
    guard = Guard([str(probe), str(args.reps)], args.gpu, args.out / "transfer.jsonl")
    guard.finish()
    transfers = [json.loads(line) for line in (args.out / "transfer.jsonl").read_text().splitlines()]
    if len(transfers) != 20 or not all(row["verified"] for row in transfers):
        raise RuntimeError("incomplete transfer calibration")
    transfer_us = statistics.median(row["wall_ms_median"] * 1000 / row["tokens"]
                                    for row in transfers if row["extent_blocks"] == 512 and row["tokens"] >= 16384)
    report = {"provenance": replay.source_identity(), "gpu": args.gpu, "device": device,
              "reps": args.reps, "kv_bytes_per_token": 65536, "slabs": 32,
              "block_tokens": 128, "transfer_us_per_token": transfer_us,
              "transfers": transfers,
              "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest()}
    (args.out / "transfer-calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"GPU {args.gpu}: transfer calibration complete, {transfer_us:.3f} us/token", flush=True)
    if args.model:
        samples = prefill(server, args.model.resolve(), args.gpu, args.out, args.reps,
                          args.long_reps, lengths)
        report.update({"prefill_samples": samples,
                       "prefill_long_reps": args.long_reps,
                       "prefill_curve": [(sample["tokens"], sample["median_s"]) for sample in samples],
                       "model": str(args.model.resolve()),
                       "model_sha256": file_sha256(args.model.resolve()),
                       "server_sha256": hashlib.sha256(server.read_bytes()).hexdigest()})
        (args.out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
        if cpu_report is not None:
            for result in cpu_report["results"]:
                result.update(replay.calibrated_predictions(result, report["prefill_curve"], transfer_us))
            cpu_report["calibration"] = report
            (args.out / "calibrated-replay.json").write_text(json.dumps(cpu_report, indent=2) + "\n")
    (args.out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
